"""
Chat route: one agent turn streamed as SSE (spec §3.3, §4.1).

One reply streams per session at a time: the route takes `chat_lock` without
blocking (409 if held) before the response starts, and the stream generator
releases it in `finally`, so it is freed when the turn ends or the client
disconnects. Everything that can fail after that point (no model, graph build,
the run itself) is reported as `error` then `done` inside the stream. The
dataset, thread and generation are captured when the request is handled, so a
turn racing a new upload never writes into the new dataset's state.
"""
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from sse_starlette.sse import EventSourceResponse

from api.encoding import sse
from api.llm import LLMFactory, get_session_graph, request_llm_factory
from api.routes.sessions import get_session
from api.schemas import ChatIn
from api.sessions import Session
from api.streaming import error_message, stream_chat

router = APIRouter(prefix="/api")

NO_KEY = "Chat needs a GROQ_API_KEY in your .env file."
BUSY = "A reply is already streaming"


@router.post("/sessions/{sid}/chat")
def post_chat(body: ChatIn, request: Request, session: Session = Depends(get_session)):
    if session.dco is None:
        raise HTTPException(404, "No dataset loaded")
    if not session.chat_lock.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    session.messages.append({"role": "user", "content": body.message})
    graph_input = {"messages": [HumanMessage(body.message)], "dco": session.dco}
    config = {"configurable": {"thread_id": session.thread_id}}
    return EventSourceResponse(_chat_events(
        session, graph_input, config, session.generation,
        request_llm_factory(request), request.app.state.checkpointer))


def _chat_events(
    session: Session, graph_input: dict, config: dict, generation: int,
    factory: LLMFactory | None, checkpointer: BaseCheckpointSaver,
) -> Iterator[dict]:
    try:
        if factory is None:
            yield sse("error", {"message": NO_KEY})
            yield sse("done", {})
            return
        try:
            graph = get_session_graph(session, factory, checkpointer)
        except Exception as exc:
            yield sse("error", {"message": error_message(exc)})
            yield sse("done", {})
            return
        yield from stream_chat(session, graph, graph_input, config, generation)
    finally:
        session.chat_lock.release()
