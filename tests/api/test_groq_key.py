"""A visitor's own Groq key: validated, held per session, never echoed, used for inference."""
from types import SimpleNamespace

import pytest

import api.llm as llm
import api.routes.sessions as sessions_routes
from api.llm import request_llm_factory

GOOD = "gsk_" + "a" * 40


@pytest.fixture
def groq_accepts(monkeypatch):
    seen = []
    monkeypatch.setattr(sessions_routes, "verify_groq_key", lambda k: seen.append(k) or k == GOOD)
    return seen


def test_set_key_reports_flag_but_never_the_key(client, sid, groq_accepts):
    r = client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": f"  {GOOD} "})
    assert r.status_code == 200
    assert r.json()["custom_groq_key"] is True
    assert GOOD not in r.text
    assert client.get(f"/api/sessions/{sid}/settings").json()["custom_groq_key"] is True
    assert groq_accepts == [GOOD]  # stripped before checking


def test_malformed_key_is_rejected_without_calling_groq(client, sid, groq_accepts):
    r = client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": "sk-not-groq"})
    assert r.status_code == 422 and "gsk_" in r.json()["error"]
    assert groq_accepts == []


def test_key_groq_rejects_is_422_and_not_echoed(client, sid, groq_accepts):
    bad = "gsk_" + "b" * 40
    r = client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": bad})
    assert r.status_code == 422 and bad not in r.text
    assert client.get(f"/api/sessions/{sid}/settings").json()["custom_groq_key"] is False


def test_groq_unreachable_is_502(client, sid, monkeypatch):
    def boom(_):
        raise ConnectionError(GOOD)
    monkeypatch.setattr(sessions_routes, "verify_groq_key", boom)
    r = client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": GOOD})
    assert r.status_code == 502 and GOOD not in r.text


def test_clear_key(client, sid, groq_accepts):
    client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": GOOD})
    r = client.delete(f"/api/sessions/{sid}/groq-key")
    assert r.status_code == 200 and r.json()["custom_groq_key"] is False


def test_key_change_while_streaming_is_409(client, sid, groq_accepts):
    session = client.app.state.store.get(sid)
    session.chat_lock.acquire()
    try:
        assert client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": GOOD}).status_code == 409
    finally:
        session.chat_lock.release()


def test_key_stays_out_of_session_repr(client, sid, groq_accepts):
    client.put(f"/api/sessions/{sid}/groq-key", json={"api_key": GOOD})
    assert GOOD not in repr(client.app.state.store.get(sid))


def _request(explicit=None):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(llm_factory=explicit)))


def test_factory_uses_session_key_else_server_key(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "default_llm_factory", lambda task, **kw: calls.append((task, kw)))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_server")
    monkeypatch.delenv("EDA_FAKE_LLM", raising=False)

    request_llm_factory(_request(), SimpleNamespace(groq_api_key=GOOD))("reasoning")
    request_llm_factory(_request(), SimpleNamespace(groq_api_key=None))("fast")
    assert calls == [("reasoning", {"api_key": GOOD}), ("fast", {})]


def test_visitor_key_works_without_a_server_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDA_FAKE_LLM", raising=False)
    assert request_llm_factory(_request(), SimpleNamespace(groq_api_key=None)) is None
    assert request_llm_factory(_request(), SimpleNamespace(groq_api_key=GOOD)) is not None
