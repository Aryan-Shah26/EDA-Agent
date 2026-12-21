"""Tests for the session store, settings endpoint and app-level error handling."""
import uuid

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api.llm import get_session_graph
from api.main import create_app
from api.sessions import SessionNotFound, SessionStore
from tests.api.test_dataset import upload


def test_create_session_returns_uuid(client):
    r = client.post("/api/sessions")
    assert r.status_code == 200
    assert str(uuid.UUID(r.json()["session_id"])) == r.json()["session_id"]


def test_settings_round_trip_and_partial_patch(client, sid):
    r = client.patch(f"/api/sessions/{sid}/settings", json={"enable_sandbox": True})
    assert r.json() == {"enable_sandbox": True, "enable_hitl": False, "custom_groq_key": False}
    r = client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True})
    assert r.json() == {"enable_sandbox": True, "enable_hitl": True, "custom_groq_key": False}
    r = client.patch(f"/api/sessions/{sid}/settings", json={})
    assert r.json() == {"enable_sandbox": True, "enable_hitl": True, "custom_groq_key": False}


def test_get_settings_returns_current_values(client, sid):
    assert client.get(f"/api/sessions/{sid}/settings").json() == {"enable_sandbox": False, "enable_hitl": False, "custom_groq_key": False}
    client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True})
    assert client.get(f"/api/sessions/{sid}/settings").json() == {"enable_sandbox": False, "enable_hitl": True, "custom_groq_key": False}


def test_get_settings_unknown_session_is_404(client):
    r = client.get("/api/sessions/nope/settings")
    assert r.status_code == 404
    assert r.json() == {"error": "Session not found"}


def test_settings_change_invalidates_graph(client, sid, sample_csv):
    """The next chat builds a graph with the new settings (the cache key covers them)."""
    upload(client, sid, sample_csv)
    session = client.app.state.store.get(sid)
    app = client.app
    first = get_session_graph(session, app.state.llm_factory, app.state.checkpointer)
    r = client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True})
    assert r.status_code == 200
    rebuilt = get_session_graph(session, app.state.llm_factory, app.state.checkpointer)
    assert rebuilt is not first and "human_approval" in rebuilt.nodes
    assert session.graph_key == (session.generation, False, True, session.key_generation)


def test_settings_patch_while_streaming_is_409(client, sid):
    session = client.app.state.store.get(sid)
    session.chat_lock.acquire()
    try:
        r = client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True})
        assert r.status_code == 409 and r.json() == {"error": "A reply is already streaming"}
        assert session.settings.enable_hitl is False
    finally:
        session.chat_lock.release()
    assert client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True}).status_code == 200


def test_unknown_session_is_404(client):
    r = client.patch("/api/sessions/nope/settings", json={"enable_sandbox": True})
    assert r.status_code == 404
    assert r.json() == {"error": "Session not found"}


def test_validation_error_is_422_with_first_message(client, sid):
    r = client.patch(f"/api/sessions/{sid}/settings", json={"enable_sandbox": "maybe"})
    assert r.status_code == 422
    assert isinstance(r.json()["error"], str) and r.json()["error"]


def test_unhandled_exception_is_500_generic(tmp_path, monkeypatch):
    # A built web/dist would mount static files at "/" inside create_app and shadow the
    # route added below, so point the mount at a directory that never exists.
    monkeypatch.setattr("api.main.WEB_DIST", tmp_path / "no-dist")
    app = create_app(SessionStore(str(tmp_path)), checkpointer=InMemorySaver())

    @app.get("/api/boom")
    def boom():
        raise RuntimeError("secret internals")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/boom")
    assert r.status_code == 500
    assert r.json() == {"error": "Something went wrong on the server"}


def test_store_get_unknown_raises(tmp_path):
    with pytest.raises(SessionNotFound):
        SessionStore(str(tmp_path)).get("missing")


def test_reset_dataset_clears_state(tmp_path):
    store = SessionStore(str(tmp_path))
    s = store.create()
    old_thread = s.thread_id
    s.feed["c1"] = {"call_id": "c1"}
    s.messages.append({"role": "user", "content": "hi"})
    s.results["r"] = {"type": "x"}
    s.dataset_path = str(s.dir / "data.csv")
    s.graph, s.graph_key = object(), ("k",)
    (s.dir / "data.csv").write_text("a,b\n1,2\n")
    s.settings.enable_hitl = True

    store.reset_dataset(s)

    assert s.generation == 1
    assert s.thread_id != old_thread
    assert s.feed == {} and s.messages == [] and s.results == {}
    assert s.dco is None and s.dataset_path is None
    assert s.graph is None and s.graph_key is None
    assert s.dir.is_dir() and not any(s.dir.iterdir())
    assert s.settings.enable_hitl is True  # settings survive a dataset reset


def test_reset_dataset_tolerates_open_file(tmp_path):
    """Windows cannot delete an open file; reset must not raise."""
    store = SessionStore(str(tmp_path))
    s = store.create()
    path = s.dir / "data.csv"
    path.write_text("a\n1\n")
    with open(path) as held:
        store.reset_dataset(s)
        assert held.readable()
    assert s.generation == 1
    assert s.dir.is_dir()


def test_create_app_initializes_tracing_first(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("api.main.init_tracing", lambda: calls.append("init"))
    create_app(SessionStore(str(tmp_path)), checkpointer=InMemorySaver())
    assert calls == ["init"]


def test_tracing_stays_disabled_under_pytest(client):
    """The autouse `_no_tracing` fixture removes the key, so `create_app` never enables it."""
    import src.observability as observability
    assert observability._enabled is False
    assert observability.tracing_callbacks() == []
