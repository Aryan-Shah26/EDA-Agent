"""
Map a LangGraph chat run onto the chat SSE events (spec §3.4, §4.1).

`graph.stream(..., stream_mode=["messages", "updates"])` yields `(mode, chunk)`
pairs. The `messages` channel carries model output as it is produced (token
chunks from a streaming model, or one whole AIMessage from a non-streaming one)
and also ToolMessages from the tools node, so only `agent` AI text becomes
`token`. The `updates` channel carries each node's completed output: tool calls
proposed by `agent` become `tool_start`, ToolMessages from `tools` become
`tool_end`, and the last tool-call-free AIMessage is the turn's answer. A tool
that raises becomes an error ToolMessage (the ToolNode handles tool errors), so
its card closes as an `error` `tool_end` and the turn continues. Should the run
still abort mid-tools, its still-running calls are closed as `tool_end` errors
ahead of the `error` event.

Approvals (spec §4.3): with HITL on, proposed calls wait at `human_approval`
instead of starting, and `finish` emits `approval_required`. Whether calls are
pending is always read from the live graph state (`paused_calls`,
`pending_approval`), never cached on the session, so it stays right however the
stream ended. The approval request resumes the graph through the same mapping,
first emitting `tool_start` for each pending call (`resume`). A rejection's
ToolMessages come from node `human_approval`, not `tools`, and close those calls
as `rejected`.

`ChatEventMapper` is pure bookkeeping (events plus the session's feed cards and
transcript); `stream_chat` drives the graph, turns exceptions into `error`
events and stops emitting if the dataset is replaced mid-stream.
"""
import logging
import time
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from api.encoding import sse
from api.sessions import Session

logger = logging.getLogger(__name__)

Event = tuple[str, dict]

RATE_LIMITED = "Rate limited by the model provider. Try again in a moment."
NO_RESPONSE = "(no response)"
APPROVAL_PENDING = "Approve or reject the pending tool call first"
BUSY = "A reply is already streaming"


class ChatEventMapper:
    """Turns one stream's `(mode, chunk)` pairs into chat events.

    With HITL on, proposed tool calls do not start yet (they wait for approval),
    so `tool_start` is not emitted for them here.
    """

    def __init__(self, session: Session):
        self.session = session
        self.hitl = session.settings.enable_hitl
        self.answer: str | None = None
        self._started: dict[str, float] = {}

    def on_chunk(self, mode: str, chunk: Any) -> list[Event]:
        if mode == "messages":
            msg, meta = chunk
            return self._on_message(msg, meta)
        if mode == "updates":
            events: list[Event] = []
            for node, update in chunk.items():
                messages = update.get("messages", []) if isinstance(update, dict) else []
                if node == "agent":
                    events += self._on_agent(messages)
                elif node == "tools":
                    events += self._on_tools(messages)
                elif node == "human_approval":
                    events += self._on_rejected(messages)
            return events
        return []

    def finish(self, graph, config: dict) -> list[Event]:
        calls = paused_calls(graph, config)
        if calls is not None:
            # Paused for approval: no answer yet; POST /chat/approval resumes the turn.
            return [("approval_required", {"calls": calls}), ("done", {})]
        content = self.answer or NO_RESPONSE
        self.session.messages.append({"role": "assistant", "content": content})
        return [("message_done", {"content": content}), ("done", {})]

    def start_call(self, call_id: str, name: str, args: dict) -> Event:
        """Start the timer and a `running` feed card for one tool call."""
        self._started[call_id] = time.monotonic()
        self.session.feed[call_id] = {
            "call_id": call_id, "name": name, "args": args, "status": "running",
            "summary": None, "artifact": None, "duration_ms": None, "created_at": time.time(),
        }
        return ("tool_start", {"call_id": call_id, "name": name, "args": args})

    def resume(self, calls: list[dict]) -> list[Event]:
        """`tool_start` for every call awaiting approval, which this run decides."""
        return [self.start_call(c["call_id"], c["name"], c["args"]) for c in calls]

    def _on_message(self, msg: Any, meta: dict) -> list[Event]:
        # AIMessageChunk subclasses AIMessage; ToolMessages from the tools node are skipped.
        if (meta.get("langgraph_node") == "agent" and isinstance(msg, AIMessage)
                and isinstance(msg.content, str) and msg.content):
            return [("token", {"text": msg.content})]
        return []

    def _on_agent(self, messages: list) -> list[Event]:
        events: list[Event] = []
        for msg in messages:
            if not isinstance(msg, AIMessage):
                continue
            if not msg.tool_calls:
                self.answer = msg.text
            elif not self.hitl:
                events += [self.start_call(tc["id"], tc["name"], tc["args"]) for tc in msg.tool_calls]
        return events

    def _on_tools(self, messages: list) -> list[Event]:
        events: list[Event] = []
        for msg in messages:
            if isinstance(msg, ToolMessage):
                status = "error" if msg.status == "error" else "done"
                events.append(self._end_call(msg.tool_call_id, msg.name, status,
                                             msg.content, msg.artifact))
        return events

    def _on_rejected(self, messages: list) -> list[Event]:
        # The rejection path injects one ToolMessage per declined call.
        return [self._end_call(msg.tool_call_id, msg.name, "rejected", msg.content, None)
                for msg in messages if isinstance(msg, ToolMessage)]

    def fail_pending(self, message: str) -> list[Event]:
        """`tool_end` (error) for every call started but not finished, e.g. when a tool raised."""
        return [self._end_call(call_id, self.session.feed[call_id]["name"], "error", message, None)
                for call_id in list(self._started)]

    def _end_call(self, call_id: str, name: str | None, status: str,
                  summary: Any, artifact: Any) -> Event:
        started = self._started.pop(call_id, None)
        duration_ms = round((time.monotonic() - started) * 1000) if started is not None else None
        card = self.session.feed.setdefault(call_id, {
            "call_id": call_id, "name": name, "args": {}, "created_at": time.time(),
        })
        payload = {"call_id": call_id, "name": name or card["name"], "status": status,
                   "summary": summary, "artifact": artifact, "duration_ms": duration_ms}
        card.update(payload)
        return ("tool_end", payload)


def paused_calls(graph, config: dict) -> list[dict] | None:
    """The `{call_id, name, args}` calls awaiting approval, or None if not paused."""
    state = graph.get_state(config)
    if "human_approval" not in state.next:
        return None
    return [{"call_id": tc["id"], "name": tc["name"], "args": tc["args"]}
            for tc in state.values["messages"][-1].tool_calls]


def pending_approval(session: Session) -> list[dict] | None:
    """`paused_calls` for the session's thread; none pending until a graph exists."""
    if session.graph is None:
        return None
    return paused_calls(session.graph, {"configurable": {"thread_id": session.thread_id}})


def error_message(exc: Exception) -> str:
    """Human-readable message for an `error` event (never a traceback)."""
    text = str(exc)
    if "rate_limit" in text.lower() or "429" in text:
        return RATE_LIMITED
    return text or type(exc).__name__


def stream_chat(
    session: Session, graph, graph_input: Any, config: dict, generation: int | None = None,
    resumed_calls: list[dict] | None = None,
) -> Iterator[dict]:
    """Run one chat turn and yield SSE dicts, always ending with `done`.

    `generation` is the dataset generation the request was made against (defaults
    to the current one); if a new upload replaces the dataset, emission stops and
    nothing more is written to the session. `resumed_calls` marks an approval run
    (`graph_input` is a `Command(resume=...)`): those pending calls start first.
    """
    generation = session.generation if generation is None else generation
    mapper = ChatEventMapper(session)
    if resumed_calls and session.generation == generation:
        for event, payload in mapper.resume(resumed_calls):
            yield sse(event, payload)
    stream = graph.stream(graph_input, config, stream_mode=["messages", "updates"])
    try:
        for mode, chunk in stream:
            if session.generation != generation:
                break
            for event, payload in mapper.on_chunk(mode, chunk):
                yield sse(event, payload)
        else:
            if session.generation == generation:
                for event, payload in mapper.finish(graph, config):
                    yield sse(event, payload)
                return
    except Exception as exc:
        logger.exception("Chat stream failed for session %s", session.id)
        message = error_message(exc)
        if session.generation == generation:
            # A raising tool aborts the graph before `tools` reports: close its cards.
            for event, payload in mapper.fail_pending(message):
                yield sse(event, payload)
        yield sse("error", {"message": message})
    finally:
        # Also runs on client disconnect (GeneratorExit), stopping the graph run.
        stream.close()
    yield sse("done", {})
