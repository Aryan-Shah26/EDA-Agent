# -*- coding: utf-8 -*-
"""
Metric 3: Agent Efficiency

3A-3C: FREE-process availability, latency, and scheduler overhead — no LLM.
3D:    graph-wiring sanity checks with a mock LLM — no LLM API needed.
3E:    FIX (Issue #4) — the metric claimed "tool-call reduction % and
       tokens/task" but never actually ran the agent or measured tokens.
       This section runs the real graph with a real LLM and records actual
       tool-call count, input/output tokens, latency, and retries via
       agent_harness.InstrumentationHandler. Marked @pytest.mark.llm.

Reports: Tool-call count, latency per process, concurrent vs sequential ratio,
and (3E) real per-task tool calls / tokens / latency / retries.
"""
import os
import sys
import time
import pytest
import pandas as pd
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.bootstrap  # noqa: F401
from src.tools.registry import REGISTRY, ProcessCost
from src.tools.scheduler import run_selected
from src.agent.tool_adapter import build_tools_for_session
from src.ingestion.profiler import profile_dataset
from src.ingestion.data_context import DataContextObject
from src.agent.graph import build_graph
from benchmarks.agent_harness import run_agent_task


@pytest.fixture(scope='module')
def efficiency_dco(tmp_path_factory):
    rng = np.random.default_rng(99)
    n = 1000
    tmp = tmp_path_factory.mktemp('efficiency')
    df = pd.DataFrame({
        'age': rng.integers(18, 80, n),
        'salary': rng.normal(60000, 15000, n).round(2),
        'category': rng.choice(['A', 'B', 'C', 'D'], n),
        'score': rng.uniform(0, 100, n),
        'target': rng.choice([0, 1], n),
    })
    csv_path = str(tmp / 'efficiency_data.csv')
    df.to_csv(csv_path, index=False)
    return profile_dataset(csv_path, sample_dir=str(tmp / 'samples'))


# ═══════════════════════════════════════════════════════════════════════════
# 3A. TOOL CALL COUNTING
# ═══════════════════════════════════════════════════════════════════════════

class TestToolCallCounting:
    """Measure how many tools are available under different configurations."""

    def test_count_registered_free_processes(self):
        free_procs = [p for p in REGISTRY.list() if p.cost == ProcessCost.FREE]
        print(f"\n  FREE processes: {len(free_procs)}")
        assert len(free_procs) >= 5  # We know there are at least 5 free processes

    def test_count_registered_llm_processes(self):
        llm_procs = [p for p in REGISTRY.list() if p.cost == ProcessCost.LLM]
        print(f"\n  LLM processes: {len(llm_procs)}")
        assert len(llm_procs) >= 1

    def test_count_registered_network_processes(self):
        net_procs = [p for p in REGISTRY.list() if p.cost == ProcessCost.NETWORK]
        print(f"\n  NETWORK processes: {len(net_procs)}")
        assert len(net_procs) >= 1

    def test_tool_count_without_llm(self, efficiency_dco):
        """When llm_fn=None, no LLM-cost tools should be included."""
        tools = build_tools_for_session(efficiency_dco, llm_fn=None, search_fn=lambda q: "mock")
        llm_names = {p.name for p in REGISTRY.list() if p.cost == ProcessCost.LLM}
        tool_names = {t.name for t in tools}
        overlap = llm_names & tool_names
        assert len(overlap) == 0, f"LLM tools included without llm_fn: {overlap}"

    def test_tool_count_without_network(self, efficiency_dco):
        """When search_fn=None, no NETWORK-cost tools should be included."""
        tools = build_tools_for_session(efficiency_dco, llm_fn=lambda q: "mock", search_fn=None)
        net_names = {p.name for p in REGISTRY.list() if p.cost == ProcessCost.NETWORK}
        tool_names = {t.name for t in tools}
        overlap = net_names & tool_names
        assert len(overlap) == 0, f"NETWORK tools included without search_fn: {overlap}"

    def test_sandbox_tool_not_counted_when_disabled(self, efficiency_dco):
        tools = build_tools_for_session(efficiency_dco, enable_sandbox=False)
        assert not any(t.name == 'run_python_code' for t in tools)

    def test_sandbox_tool_included_when_enabled(self, efficiency_dco):
        tools = build_tools_for_session(efficiency_dco, enable_sandbox=True)
        assert any(t.name == 'run_python_code' for t in tools)


# ═══════════════════════════════════════════════════════════════════════════
# 3B. PROCESS LATENCY
# ═══════════════════════════════════════════════════════════════════════════

class TestProcessLatency:
    """Time each FREE registered process on a standard dataset."""

    def test_free_processes_under_10s(self, efficiency_dco):
        """Every FREE process must complete within 10 seconds."""
        free_specs = [p for p in REGISTRY.list() if p.cost == ProcessCost.FREE]
        timings = []

        for spec in free_specs:
            start = time.perf_counter()
            try:
                spec.fn(dco=efficiency_dco)
                success = True
            except Exception as e:
                success = False  # May fail due to missing target, etc.
            elapsed = time.perf_counter() - start
            timings.append((spec.name, elapsed, success))

        print("\n  PROCESS LATENCY REPORT:")
        for name, elapsed, success in sorted(timings, key=lambda x: -x[1]):
            status = "OK" if success else "FAIL"
            print(f"    {name:40s} {elapsed:8.4f}s [{status}]")

        for name, elapsed, _ in timings:
            assert elapsed < 10.0, f"Process '{name}' took {elapsed:.2f}s (> 10s limit)"


# ═══════════════════════════════════════════════════════════════════════════
# 3C. SCHEDULER EFFICIENCY
# ═══════════════════════════════════════════════════════════════════════════

class TestSchedulerEfficiency:
    """Compare concurrent (scheduler) vs sequential process execution."""

    def test_concurrent_vs_sequential(self, efficiency_dco):
        free_names = [p.name for p in REGISTRY.list() if p.cost == ProcessCost.FREE]
        if not free_names:
            pytest.skip("No free processes to test")

        kwargs = {'dco': efficiency_dco}

        # Sequential
        start = time.perf_counter()
        for name in free_names:
            try:
                REGISTRY.get(name).fn(**kwargs)
            except Exception:
                pass
        seq_time = time.perf_counter() - start

        # Concurrent via scheduler
        start = time.perf_counter()
        results = list(run_selected(free_names, **kwargs))
        conc_time = time.perf_counter() - start

        print(f"\n  Sequential: {seq_time:.4f}s")
        print(f"  Concurrent: {conc_time:.4f}s")
        print(f"  Speedup:    {seq_time / conc_time:.2f}x" if conc_time > 0 else "  N/A")

        # Concurrent should not be drastically slower than sequential. The 0.25s slack covers
        # thread start-up, which dominates when the whole workload takes ~0.05s.
        assert conc_time <= seq_time * 2.0 + 0.25, (
            f"Concurrent ({conc_time:.2f}s) > 2x sequential ({seq_time:.2f}s) + 0.25s"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 3D. AGENT END-TO-END (requires mock LLM, not real API)
# ═══════════════════════════════════════════════════════════════════════════

class _MockLLM:
    """Mock LLM that returns canned responses without calling any API."""

    def bind_tools(self, tools):
        return self  # No-op, just return self so the graph can wire it

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content="This is a mock analysis response. The dataset has mixed types.")


class TestAgentEndToEnd:
    """Test graph wiring with a mock LLM — no API key needed."""

    def test_graph_wiring_no_tools(self):
        """Agent with no tools should return a direct response."""
        mock_llm = _MockLLM()
        graph = build_graph(llm=mock_llm, tools=[])
        # No checkpointer needed for simple non-HITL graph
        from langchain_core.messages import HumanMessage
        from src.ingestion.data_context import DataContextObject, ColumnProfile
        dco = DataContextObject(
            source_name="test.csv", n_rows=100, n_cols=2,
            columns={"a": ColumnProfile(name="a", dtype="INTEGER"), "b": ColumnProfile(name="b", dtype="VARCHAR")},
        )
        result = graph.invoke({"messages": [HumanMessage(content="Hello")], "dco": dco})
        assert len(result["messages"]) >= 2  # user msg + AI response
        assert "mock analysis" in result["messages"][-1].content.lower()

    def test_graph_wiring_with_tools(self, efficiency_dco):
        """Agent with tools should compile without errors."""
        mock_llm = _MockLLM()
        tools = build_tools_for_session(efficiency_dco, enable_sandbox=False)
        graph = build_graph(llm=mock_llm, tools=tools)
        assert graph is not None


# ═══════════════════════════════════════════════════════════════════════════
# 3E. REAL INSTRUMENTED AGENT RUN (Issue #4 fix)
# ═══════════════════════════════════════════════════════════════════════════

_EFFICIENCY_TASKS = [
    ("profile_and_target", "What is the likely prediction target in this dataset, and what data quality issues does it have?"),
    ("cleaning_plan", "What cleaning steps would you recommend before modeling this dataset?"),
]


@pytest.mark.llm
class TestAgentEfficiencyInstrumented:
    """Runs the real agent and records real tool-call / token / latency stats."""

    @pytest.mark.parametrize("task_name,prompt", _EFFICIENCY_TASKS)
    def test_instrumented_task(self, task_name, prompt, efficiency_dco, llm_reasoning):
        tools = build_tools_for_session(efficiency_dco, enable_sandbox=False)
        graph = build_graph(llm=llm_reasoning, tools=tools)

        result, stats, tool_messages, transcript = run_agent_task(graph, efficiency_dco, prompt)
        report = stats.as_dict()

        print(f"\n  TASK: {task_name}")
        print(f"    Tool calls:   {report['tool_call_count']} {report['tool_names']}")
        print(f"    LLM calls:    {report['llm_calls']}")
        print(f"    Tokens:       prompt={report['prompt_tokens']} "
              f"completion={report['completion_tokens']} total={report['total_tokens']}")
        print(f"    Retries:      {report['retries']}")
        print(f"    Wall time:    {report['wall_time_s']}s")

        # Real assertions on real measurements — not just "did it compile".
        assert stats.tool_call_count > 0, f"{task_name}: agent made no tool calls"
        assert stats.retries == 0, f"{task_name}: {stats.retries} tool/LLM errors during run"
        assert stats.wall_time_s < 60, f"{task_name}: took {stats.wall_time_s}s (> 60s budget)"
