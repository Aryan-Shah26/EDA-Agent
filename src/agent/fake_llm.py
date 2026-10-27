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
"""
from typing import Any, Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedChatModel(GenericFakeChatModel):
    """Replays `messages` (an iterator of AIMessage) one per model call."""

    disable_streaming: bool = True

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self


def default_script() -> list[AIMessage]:
    """Demo script: one tool call, then a text answer."""
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": "missingness_report", "args": {}, "id": "demo_call"}],
        ),
        AIMessage(
            content="The column with the most missing values is listed first in the missingness report."
        ),
    ]


def endless_default_script() -> Iterator[AIMessage]:
    """Repeats the demo script forever, yielding FRESH AIMessage objects each
    lap. Replaying the same objects (itertools.cycle) would reuse message ids,
    and add_messages dedupes by id - later turns would overwrite earlier ones
    in a checkpointed thread instead of appending."""
    while True:
        yield from default_script()
