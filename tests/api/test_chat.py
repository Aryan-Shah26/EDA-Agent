"""Chat streaming (normal turns): SSE event order, feed cards, transcript, guards."""
import gc

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.llm import get_session_graph, strip_code_fences
from api.main import create_app
from api.routes.chat import _start_turn
from api.sessions import SessionStore
from api.streaming import stream_chat
from src.agent.fake_llm import ScriptedChatModel
from tests.api.conftest import parse_sse
from src.tools.registry import REGISTRY
from tests.api.test_dataset import upload


@pytest.fixture
def scripted_llm():
    """Turn 1: a missingness_report call, then "Answer one". Turn 2: text only.

    One iterator shared by every model the factory builds, so the script spans turns
    whichever model instance the (cached) graph ends up holding.
    """
    script = iter([
        AIMessage(content="", tool_calls=[{"name": "missingness_report", "args": {}, "id": "call_1"}]),
        AIMessage(content="Answer one"),
        AIMessage(content="Answer two"),
    ])
    return lambda task: ScriptedChatModel(messages=script)


def chat(client, sid, message="Which column has the most nulls?"):
    with client.stream("POST", f"/api/sessions/{sid}/chat", json={"message": message}) as r:
        assert r.status_code == 200
        return parse_sse(r)


def test_tool_turn_streams_tool_events_then_answer(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    events = chat(client, sid)
    names = [ev for ev, _ in events if ev != "token"]
    assert names == ["tool_start", "tool_end", "message_done", "done"]

    data = {ev: d for ev, d in events}
    assert data["tool_start"] == {"call_id": "call_1", "name": "missingness_report", "args": {}}
    end = data["tool_end"]
    assert end["call_id"] == "call_1" and end["name"] == "missingness_report"
    assert end["status"] == "done"
    assert end["artifact"]["type"] == "table"
    assert end["summary"]
    assert isinstance(end["duration_ms"], int)
    assert data["message_done"] == {"content": "Answer one"}
    assert data["done"] == {}


def test_tool_turn_records_feed_card_and_transcript(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    chat(client, sid, "hi")
    session = client.app.state.store.get(sid)
    assert list(session.feed) == ["call_1"]
    card = session.feed["call_1"]
    assert card["status"] == "done" and card["name"] == "missingness_report"
    assert card["artifact"]["type"] == "table"
    assert session.messages == [{"role": "user", "content": "hi"},
                                {"role": "assistant", "content": "Answer one"}]


def test_second_turn_reports_its_own_answer(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    chat(client, sid)
    events = chat(client, sid, "And now?")
    assert [ev for ev, _ in events if ev != "token"] == ["message_done", "done"]
    assert ("message_done", {"content": "Answer two"}) in events
    assert ("token", {"text": "Answer two"}) in events


def test_chat_without_key_streams_error(tmp_path, sample_csv, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDA_FAKE_LLM", raising=False)
    app = create_app(SessionStore(str(tmp_path)), llm_factory=None, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        new_sid = c.post("/api/sessions").json()["session_id"]
        upload(c, new_sid, sample_csv)
        events = chat(c, new_sid)
        assert [ev for ev, _ in events] == ["error", "done"]
        assert "Groq API key" in events[0][1]["message"]
        # The lock is released once the stream ends.
        assert not app.state.store.get(new_sid).chat_lock.locked()


def test_concurrent_chat_is_409(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    lock = client.app.state.store.get(sid).chat_lock
    lock.acquire()
    try:
        r = client.post(f"/api/sessions/{sid}/chat", json={"message": "hi"})
        assert r.status_code == 409 and r.json() == {"error": "A reply is already streaming"}
    finally:
        lock.release()


def test_chat_without_dataset_is_404(client, sid):
    r = client.post(f"/api/sessions/{sid}/chat", json={"message": "hi"})
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}


def test_empty_message_is_422(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    assert client.post(f"/api/sessions/{sid}/chat", json={"message": ""}).status_code == 422


def test_model_error_streams_error_then_done(tmp_path, sample_csv):
    def rate_limited():
        raise RuntimeError("Error code: 429 - rate_limit_exceeded")
        yield  # makes this a generator: the error surfaces when the model is called

    factory = lambda task: ScriptedChatModel(messages=rate_limited())
    app = create_app(SessionStore(str(tmp_path)), llm_factory=factory, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        new_sid = c.post("/api/sessions").json()["session_id"]
        upload(c, new_sid, sample_csv)
        events = chat(c, new_sid)
        assert events == [
            ("error", {"message": "Rate limited by the model provider. Try again in a moment."}),
            ("done", {}),
        ]
        assert not app.state.store.get(new_sid).chat_lock.locked()


@pytest.mark.parametrize("reply, code", [
    ("```python\nresult = 1\n```", "result = 1"),
    ("```\nresult = 1\n```", "result = 1"),
    ("result = 1", "result = 1"),
])
def test_strip_code_fences(reply, code):
    assert strip_code_fences(reply) == code


def test_stream_stops_when_dataset_is_replaced(tmp_path):
    """A new upload mid-turn (generation bump) ends the stream with only `done`."""
    store = SessionStore(str(tmp_path))
    session = store.create()
    call = {"name": "missingness_report", "args": {}, "id": "call_1"}

    class ReplacedMidStream:
        def stream(self, graph_input, config, stream_mode):
            yield "updates", {"agent": {"messages": [AIMessage(content="", tool_calls=[call])]}}
            store.reset_dataset(session)
            yield "updates", {"tools": {"messages": [
                ToolMessage(content="s", tool_call_id="call_1", name="missingness_report")]}}

    events = list(stream_chat(session, ReplacedMidStream(), {}, {}))
    assert [e["event"] for e in events] == ["tool_start", "done"]
    assert session.feed == {} and session.messages == []


def test_raising_tool_closes_its_card_as_error(client, sid, sample_csv, monkeypatch):
    """A tool exception becomes an error ToolMessage: the card closes and the turn goes on."""
    upload(client, sid, sample_csv)

    def boom(**_):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(REGISTRY.get("missingness_report"), "fn", boom)
    events = chat(client, sid)
    assert [ev for ev, _ in events if ev != "token"] == ["tool_start", "tool_end", "message_done", "done"]
    end = events[1][1]
    assert end["call_id"] == "call_1" and end["name"] == "missingness_report"
    assert end["status"] == "error" and "kaboom" in end["summary"] and end["artifact"] is None
    assert isinstance(end["duration_ms"], int)
    assert ("message_done", {"content": "Answer one"}) in events
    assert client.app.state.store.get(sid).feed["call_1"]["status"] == "error"


def _unanswered_calls(client, sid) -> list[str]:
    """Tool-call ids in the checkpointed history that have no ToolMessage."""
    session = client.app.state.store.get(sid)
    state = session.graph.get_state({"configurable": {"thread_id": session.thread_id}})
    messages = state.values["messages"]
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [tc["id"] for m in messages if isinstance(m, AIMessage)
            for tc in m.tool_calls if tc["id"] not in answered]


def test_turn_after_raising_tool_succeeds(client, sid, sample_csv, monkeypatch):
    upload(client, sid, sample_csv)

    def boom(**_):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(REGISTRY.get("missingness_report"), "fn", boom)
    chat(client, sid)
    events = chat(client, sid, "And now?")
    assert [ev for ev, _ in events if ev != "token"] == ["message_done", "done"]
    assert ("message_done", {"content": "Answer two"}) in events
    assert _unanswered_calls(client, sid) == []


def test_interrupted_tool_calls_are_closed_before_next_turn(client, sid, sample_csv):
    """A checkpoint left paused before `tools` gets its calls answered as cancelled."""
    upload(client, sid, sample_csv)
    session = client.app.state.store.get(sid)
    graph = get_session_graph(session, client.app.state.llm_factory, client.app.state.checkpointer)
    config = {"configurable": {"thread_id": session.thread_id}}
    stale = {"name": "missingness_report", "args": {}, "id": "stale_call"}
    graph.update_state(config, {"messages": [HumanMessage("first"), AIMessage(content="", tool_calls=[stale])],
                                "dco": session.dco}, as_node="agent")
    session.feed["stale_call"] = {"call_id": "stale_call", "name": "missingness_report",
                                  "args": {}, "status": "running"}
    assert graph.get_state(config).next == ("tools",)

    events = chat(client, sid)
    assert ("message_done", {"content": "Answer one"}) in events
    assert _unanswered_calls(client, sid) == []
    closed = [m for m in graph.get_state(config).values["messages"]
              if isinstance(m, ToolMessage) and m.tool_call_id == "stale_call"]
    assert len(closed) == 1 and closed[0].status == "error"
    assert closed[0].content == "Cancelled: the previous turn was interrupted"
    assert session.feed["stale_call"]["status"] == "error"


def test_dropped_stream_releases_lock(client, sid, sample_csv):
    """A stream discarded before its first event (client gone) must not keep the lock."""
    upload(client, sid, sample_csv)
    session = client.app.state.store.get(sid)
    session.chat_lock.acquire()
    events = _start_turn(session, "hi", factory=None, checkpointer=InMemorySaver())
    assert session.chat_lock.locked()
    del events
    gc.collect()
    assert not session.chat_lock.locked()
