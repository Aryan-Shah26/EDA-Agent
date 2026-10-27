"""Chat with HITL on: approval_required, approve/reject resumes, and history restore."""
import pytest
from langchain_core.messages import AIMessage

from src.agent.fake_llm import ScriptedChatModel
from tests.api.conftest import parse_sse
from tests.api.test_dataset import upload


@pytest.fixture
def scripted_llm(request):
    """A missingness_report call, then a text answer (default "Approved answer";
    override with `@pytest.mark.parametrize("scripted_llm", [...], indirect=True)`)."""
    answer = getattr(request, "param", "Approved answer")
    script = iter([
        AIMessage(content="", tool_calls=[{"name": "missingness_report", "args": {}, "id": "call_1"}]),
        AIMessage(content=answer),
    ])
    return lambda task: ScriptedChatModel(messages=script)


@pytest.fixture
def hitl_sid(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    assert client.patch(f"/api/sessions/{sid}/settings", json={"enable_hitl": True}).status_code == 200
    return sid


def stream(client, url, body):
    with client.stream("POST", url, json=body) as r:
        assert r.status_code == 200
        return [(ev, d) for ev, d in parse_sse(r) if ev != "token"]


def chat(client, sid):
    return stream(client, f"/api/sessions/{sid}/chat", {"message": "Which column has the most nulls?"})


def approve(client, sid, approved):
    return stream(client, f"/api/sessions/{sid}/chat/approval", {"approved": approved})


PENDING = [{"call_id": "call_1", "name": "missingness_report", "args": {}}]


def test_hitl_turn_pauses_for_approval(client, hitl_sid):
    events = chat(client, hitl_sid)
    assert events == [("approval_required", {"calls": PENDING}), ("done", {})]

    history = client.get(f"/api/sessions/{hitl_sid}/chat").json()
    assert history["pending_approval"] == PENDING
    assert history["feed"] == []
    assert history["messages"] == [{"role": "user", "content": "Which column has the most nulls?"}]


def test_approve_runs_the_tool_and_answers(client, hitl_sid):
    chat(client, hitl_sid)
    events = approve(client, hitl_sid, True)
    assert [ev for ev, _ in events] == ["tool_start", "tool_end", "message_done", "done"]
    assert events[0][1] == PENDING[0]
    end = events[1][1]
    assert end["call_id"] == "call_1" and end["status"] == "done"
    assert end["artifact"]["type"] == "table"
    assert events[2][1] == {"content": "Approved answer"}

    history = client.get(f"/api/sessions/{hitl_sid}/chat").json()
    assert history["pending_approval"] is None
    assert len(history["feed"]) == 1
    card = history["feed"][0]
    assert card["call_id"] == "call_1" and card["status"] == "done"
    assert card["artifact"]["type"] == "table" and isinstance(card["duration_ms"], int)
    assert history["messages"][-1] == {"role": "assistant", "content": "Approved answer"}
    assert not client.app.state.store.get(hitl_sid).chat_lock.locked()


@pytest.mark.parametrize("scripted_llm", ["Skipped it"], indirect=True)
def test_reject_closes_the_call_as_rejected(client, hitl_sid):
    chat(client, hitl_sid)
    events = approve(client, hitl_sid, False)
    assert [ev for ev, _ in events] == ["tool_start", "tool_end", "message_done", "done"]
    end = events[1][1]
    assert end["call_id"] == "call_1" and end["name"] == "missingness_report"
    assert end["status"] == "rejected" and end["artifact"] is None
    assert "REJECTED" in end["summary"]
    assert events[2][1] == {"content": "Skipped it"}

    history = client.get(f"/api/sessions/{hitl_sid}/chat").json()
    assert history["pending_approval"] is None
    assert [c["status"] for c in history["feed"]] == ["rejected"]


def test_approval_with_nothing_pending_is_409(client, hitl_sid):
    r = client.post(f"/api/sessions/{hitl_sid}/chat/approval", json={"approved": True})
    assert r.status_code == 409 and r.json() == {"error": "No tool call is waiting for approval"}
    assert not client.app.state.store.get(hitl_sid).chat_lock.locked()


def test_history_lists_feed_newest_first(client, sid):
    session = client.app.state.store.get(sid)
    session.feed = {"a": {"call_id": "a"}, "b": {"call_id": "b"}}
    history = client.get(f"/api/sessions/{sid}/chat").json()
    assert [c["call_id"] for c in history["feed"]] == ["b", "a"]
    assert history == {"messages": [], "feed": history["feed"], "pending_approval": None}


def test_new_message_while_approval_pending_is_409(client, hitl_sid):
    chat(client, hitl_sid)
    r = client.post(f"/api/sessions/{hitl_sid}/chat", json={"message": "Something else"})
    assert r.status_code == 409
    assert r.json() == {"error": "Approve or reject the pending tool call first"}
    session = client.app.state.store.get(hitl_sid)
    assert not session.chat_lock.locked()
    history = client.get(f"/api/sessions/{hitl_sid}/chat").json()
    assert history["pending_approval"] == PENDING
    assert [m["content"] for m in history["messages"]] == ["Which column has the most nulls?"]


def test_settings_change_while_approval_pending_is_409(client, hitl_sid):
    chat(client, hitl_sid)
    r = client.patch(f"/api/sessions/{hitl_sid}/settings", json={"enable_hitl": False})
    assert r.status_code == 409
    assert r.json() == {"error": "Approve or reject the pending tool call first"}
    assert client.app.state.store.get(hitl_sid).settings.enable_hitl is True
    assert client.get(f"/api/sessions/{hitl_sid}/chat").json()["pending_approval"] == PENDING

