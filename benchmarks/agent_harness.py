# -*- coding: utf-8 -*-
"""
Shared harness for running the REAL LangGraph agent end-to-end with
instrumentation. Used by:
  - test_1_task_completion.py  (TestAgentEndToEndTaskCompletion)
  - test_3_agent_efficiency.py (TestAgentEfficiencyInstrumented)

Fixes applied here (see implementation_plan.md review):
  - Issue #3: tests must run the actual graph, not call tool functions directly.
  - Issue #4: instrumentation must record real tool calls + token usage, not
    just tool *availability*.
"""
import os
import time
from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage


def make_llm(tier: str = "reasoning"):
    """
    Build a real Groq-backed chat model for @pytest.mark.llm tests.
    Returns None if GROQ_API_KEY is unset — callers must skip in that case.

    Model IDs are read from env vars (BENCHMARK_MODEL_FAST / _REASONING) so
    this harness doesn't hard-depend on src.config's shape. Defaults match
    the post-deprecation models named in implementation_plan.md.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    from langchain_groq import ChatGroq

    model_map = {
        "fast": os.environ.get("BENCHMARK_MODEL_FAST", "openai/gpt-oss-20b"),
        "reasoning": os.environ.get("BENCHMARK_MODEL_REASONING", "openai/gpt-oss-120b"),
    }
    return ChatGroq(model=model_map.get(tier, model_map["reasoning"]), api_key=api_key, temperature=0)


@dataclass
class ToolCallRecord:
    name: str
    duration_s: float
    output_preview: str


@dataclass
class RunStats:
    tool_calls: list = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    wall_time_s: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_calls)

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tool_calls]

    def as_dict(self) -> dict:
        return {
            "tool_call_count": self.tool_call_count,
            "tool_names": self.tool_names(),
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "retries": self.retries,
            "wall_time_s": self.wall_time_s,
        }


class InstrumentationHandler(BaseCallbackHandler):
    """LangChain callback handler recording tool calls, token usage, retries."""

    def __init__(self):
        self.stats = RunStats()
        self._tool_starts: dict = {}

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = (serialized or {}).get("name", "unknown_tool")
        self._tool_starts[run_id] = (name, time.perf_counter())

    def on_tool_end(self, output, *, run_id, **kwargs):
        start = self._tool_starts.pop(run_id, None)
        if start is None:
            return
        name, t0 = start
        self.stats.tool_calls.append(ToolCallRecord(
            name=name,
            duration_s=round(time.perf_counter() - t0, 4),
            output_preview=str(output)[:200],
        ))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.stats.retries += 1
        self._tool_starts.pop(run_id, None)

    def on_llm_end(self, response, **kwargs):
        self.stats.llm_calls += 1
        try:
            usage = (response.llm_output or {}).get("token_usage", {})
            self.stats.prompt_tokens += usage.get("prompt_tokens", 0)
            self.stats.completion_tokens += usage.get("completion_tokens", 0)
        except Exception:
            pass

    def on_llm_error(self, error, **kwargs):
        self.stats.retries += 1


def run_agent_task(graph, dco, prompt: str, recursion_limit: int = 15):
    """
    Invoke the compiled graph on one task prompt.
    Returns (final_state, RunStats, tool_messages, transcript_text).
    """
    handler = InstrumentationHandler()
    start = time.perf_counter()
    result = graph.invoke(
        {"messages": [HumanMessage(content=prompt)], "dco": dco},
        config={"callbacks": [handler], "recursion_limit": recursion_limit},
    )
    handler.stats.wall_time_s = round(time.perf_counter() - start, 3)

    messages = result.get("messages", [])
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    transcript_text = "\n".join(str(getattr(m, "content", "")) for m in messages)

    return result, handler.stats, tool_messages, transcript_text
