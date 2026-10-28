"""
Scripted chat model for tests and the EDA_FAKE_LLM demo mode: replays a fixed
list of AIMessages instead of calling a real LLM, so the full agent loop
(agent -> tools -> agent) can run offline and deterministically.

Design notes:
- disable_streaming=True is required. GenericFakeChatModel's streaming path
  drops tool-call-only messages (empty content), and LangGraph then fails
  with "No generations found in stream".
- bind_tools() returns self: the script already dictates the tool calls, so
  there is nothing to bind.
- endless_default_script() yields fresh AIMessage objects and a unique
  tool-call id on every lap, so ids stay distinct across turns (message
  dedupe in add_messages, call_id-keyed UI cards). The lap counter is
  module-global, so ids also stay unique when a graph (and its script) is
  rebuilt within the same process.
- endless_text_script() is the canned reply for non-chat tasks (fast,
  vision): text only, since a tool-call-only first message reads as "" there.
"""
import itertools
from typing import Any, Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


DEMO_TEXT_REPLY = "Demo mode: this is a canned reply from the scripted model."

# Shared by every endless_default_script() in the process (see module docstring).
_laps = itertools.count()


class ScriptedChatModel(GenericFakeChatModel):
    """Replays `messages` (an iterator of AIMessage) one per model call."""

    disable_streaming: bool = True

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self


def default_script(call_id: str = "demo_call") -> list[AIMessage]:
    """Demo script: one tool call (with the given call id), then a text answer."""
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": "missingness_report", "args": {}, "id": call_id}],
        ),
        AIMessage(
            content="The column with the most missing values is listed first in the missingness report."
        ),
    ]


def endless_default_script() -> Iterator[AIMessage]:
    """Repeats the demo script forever, yielding FRESH AIMessage objects each
    lap. Replaying the same objects (itertools.cycle) would reuse message ids,
    and add_messages dedupes by id - later turns would overwrite earlier ones
    in a checkpointed thread instead of appending. Each lap also gets its own
    tool-call id ("demo_call", "demo_call_1", ...; numbered process-wide) so
    call_id-keyed consumers don't collapse turns."""
    for lap in _laps:
        yield from default_script("demo_call" if lap == 0 else f"demo_call_{lap}")


def endless_text_script() -> Iterator[AIMessage]:
    """DEMO_TEXT_REPLY forever, as fresh AIMessage objects."""
    while True:
        yield AIMessage(content=DEMO_TEXT_REPLY)
