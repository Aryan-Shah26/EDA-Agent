"""
Chat routes: one agent turn streamed as SSE, approvals, and history (spec §3.3, §4.1, §4.3).

One reply streams per session at a time: `POST /chat` and `POST /chat/approval`
take `chat_lock` without blocking (409 if held) before the response starts, and
the stream generator releases it in `finally`, so it is freed when the turn ends
or the client disconnects. The route primes the generator (runs it to a first, unsent `yield`
inside its `try`) before handing it over: a generator that never started ignores
`close()`/GC, so an unprimed one dropped before its first `next()` would hold
the lock forever. Everything that can fail after that point (no model, graph build,
the run itself) is reported as `error` then `done` inside the stream. The
dataset, thread and generation are captured when the request is handled, so a
turn racing a new upload never writes into the new dataset's state.

An approval resumes the paused turn with `Command(resume=approved)`. Whether
calls are pending is read from the live graph state (`pending_approval`) under
the lock. While they are, a new message is refused (409): new input on a thread
paused at `human_approval` makes LangGraph drop the pending task and leaves a
tool call with no answer in the history. Calls left unanswered by an interrupted
turn (the stream dropped while tools ran) are closed with an error ToolMessage
before the next message runs, since providers reject a history with dangling
tool calls (`_close_dangling_calls`). `GET /chat` serves the transcript,
feed and pending calls so a reload can restore the chat. It snapshots that
state (a stream thread may be mutating it) and returns `SafeJSONResponse` directly: artifacts hold numpy values that
FastAPI's own encoding rejects.
"""
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command
from sse_starlette.sse import EventSourceResponse

from api.encoding import SafeJSONResponse, sse
from api.llm import LLMFactory, get_session_graph, request_llm_factory
from api.routes.sessions import get_session
from api.schemas import ApprovalIn, ChatHistory, ChatIn
from api.sessions import Session
from api.streaming import APPROVAL_PENDING, BUSY, error_message, pending_approval, stream_chat

router = APIRouter(prefix="/api")

NO_KEY = "Chat needs a Groq API key: add your own in Settings."
NOTHING_PENDING = "No tool call is waiting for approval"
CANCELLED = "Cancelled: the previous turn was interrupted"


@router.post("/sessions/{sid}/chat")
def post_chat(body: ChatIn, request: Request, session: Session = Depends(get_session)):
    if session.dco is None:
        raise HTTPException(404, "No dataset loaded")
    if not session.chat_lock.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    try:
        if pending_approval(session) is not None:
            raise HTTPException(409, APPROVAL_PENDING)
        events = _start_turn(session, body.message, request_llm_factory(request, session),
                             request.app.state.checkpointer)
    except BaseException:
        session.chat_lock.release()
        raise
    return EventSourceResponse(events)


def _start_turn(
    session: Session, message: str, factory: LLMFactory | None,
    checkpointer: BaseCheckpointSaver,
) -> Iterator[dict]:
    """Record the user message and return the turn's primed event stream.

    The caller holds `chat_lock`; from the moment this returns, the stream owns it.
    """
    session.messages.append({"role": "user", "content": message})
    graph_input = {"messages": [HumanMessage(message)], "dco": session.dco}
    return _primed_events(session, graph_input, factory, checkpointer)


@router.post("/sessions/{sid}/chat/approval")
def post_approval(body: ApprovalIn, request: Request, session: Session = Depends(get_session)):
    if not session.chat_lock.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    try:
        calls = pending_approval(session)
        if calls is None:
            raise HTTPException(409, NOTHING_PENDING)
        events = _primed_events(session, Command(resume=body.approved),
                                request_llm_factory(request, session), request.app.state.checkpointer,
                                resumed_calls=calls)
    except BaseException:
        session.chat_lock.release()
        raise
    return EventSourceResponse(events)


@router.get("/sessions/{sid}/chat", response_model=None,
            responses={200: {"model": ChatHistory}})
def get_chat(session: Session = Depends(get_session)):
    feed = [dict(card) for card in reversed(list(session.feed.values()))]
    return SafeJSONResponse({
        "messages": [dict(m) for m in list(session.messages)],
        "feed": feed,
        "pending_approval": pending_approval(session),
    })


def _primed_events(
    session: Session, graph_input: dict | Command, factory: LLMFactory | None,
    checkpointer: BaseCheckpointSaver, resumed_calls: list[dict] | None = None,
) -> Iterator[dict]:
    """The run's event stream, primed so it owns (and will release) `chat_lock`."""
    config = {"configurable": {"thread_id": session.thread_id}}
    events = _chat_events(session, graph_input, config, session.generation,
                          factory, checkpointer, resumed_calls)
    next(events)  # enter the generator's try; the primed None is never sent
    return events


def _chat_events(
    session: Session, graph_input: dict | Command, config: dict, generation: int,
    factory: LLMFactory | None, checkpointer: BaseCheckpointSaver,
    resumed_calls: list[dict] | None,
) -> Iterator[dict]:
    try:
        yield None  # priming point, see module docstring
        if factory is None:
            yield sse("error", {"message": NO_KEY})
            yield sse("done", {})
            return
        try:
            graph = get_session_graph(session, factory, checkpointer)
            if not isinstance(graph_input, Command):
                _close_dangling_calls(session, graph, config)
        except Exception as exc:
            yield sse("error", {"message": error_message(exc)})
            yield sse("done", {})
            return
        yield from stream_chat(session, graph, graph_input, config, generation, resumed_calls)
    finally:
        session.chat_lock.release()


def _close_dangling_calls(session: Session, graph, config: dict) -> None:
    """Answer the tool calls of a turn interrupted before `tools` finished.

    Such a thread is checkpointed with `tools` still next; each call without a
    ToolMessage gets an error one (written as the tools node) and its feed card is
    closed, so the next turn sends a history the provider accepts.
    """
    state = graph.get_state(config)
    if "tools" not in state.next:
        return
    messages = state.values.get("messages", [])
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    pending = [tc for tc in (last_ai.tool_calls if last_ai else []) if tc["id"] not in answered]
    if not pending:
        return
    graph.update_state(config, {"messages": [
        ToolMessage(CANCELLED, tool_call_id=tc["id"], name=tc["name"], status="error")
        for tc in pending
    ]}, as_node="tools")
    for tc in pending:
        card = session.feed.get(tc["id"])
        if card is not None and card.get("status") == "running":
            card.update(status="error", summary=CANCELLED)
