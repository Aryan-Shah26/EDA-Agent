# -*- coding: utf-8 -*-
"""
Comprehensive test suite for EDA Agent.
Tests all major components: config, data context, profiler, target analysis,
process registry, scheduler, sandbox, tool adapter, chat memory, agent graph,
checkpointer, vision, and context lookup.
"""
import math
import os
import pytest
import pandas as pd
from unittest.mock import MagicMock, patch

from src.config import CONFIG
from src.ingestion.data_context import DataContextObject, ColumnProfile, TargetStatus, Flag
from src.ingestion.profiler import profile_dataset, get_class_counts, _read_expr
from src.target_analysis.detector import detect_target_candidates, TARGET_KEYWORDS, _tokens
from src.target_analysis.health_audit import audit_target_health
from src.tools.registry import ProcessRegistry, ProcessCost, ProcessSpec, REGISTRY, process
from src.tools.scheduler import run_selected
from src.tools.sandbox import validate_code, RUNNER_SCRIPT, _limit_resources
from src.tools.context_lookup import web_context_lookup, llm_context_lookup
from src.agent.graph import AgentState, build_graph
from src.agent.checkpointer import get_checkpointer, _conn_cache
from src.memory.chat_memory import ChatMemory
from src.multimodal.vision import encode_image_base64, describe_image, attach_image_context


# ============================================================================
# 1. CONFIG
# ============================================================================

class TestConfig:
    """Tests for the centralized CONFIG singleton."""

    def test_config_singleton_exists(self):
        assert CONFIG is not None

    def test_ingestion_section(self):
        assert hasattr(CONFIG, "ingestion")
        assert isinstance(CONFIG.ingestion.sample_size, int)
        assert CONFIG.ingestion.sample_size > 0

    def test_sandbox_section(self):
        assert hasattr(CONFIG, "sandbox")
        assert isinstance(CONFIG.sandbox.timeout_seconds, (int, float))
        assert CONFIG.sandbox.timeout_seconds > 0

    def test_memory_section(self):
        assert hasattr(CONFIG, "memory")
        assert isinstance(CONFIG.memory.keep_recent, int)
        assert CONFIG.memory.keep_recent > 0

    def test_data_context_section(self):
        assert hasattr(CONFIG, "data_context")
        assert isinstance(CONFIG.data_context.token_budget, int)

    def test_target_analysis_section(self):
        assert hasattr(CONFIG, "target_analysis")
        assert 0 < CONFIG.target_analysis.sparse_threshold < 1


# ============================================================================
# 2. DATA CONTEXT
# ============================================================================

class TestColumnProfile:
    """Tests for ColumnProfile dataclass defaults and behavior."""

    def test_defaults(self):
        cp = ColumnProfile(name="x", dtype="INTEGER")
        assert cp.null_count == 0
        assert cp.null_pct == 0.0
        assert cp.distinct_count is None
        assert cp.mean is None
        assert cp.description == "No domain context provided."

    def test_optional_stats(self):
        cp = ColumnProfile(name="x", dtype="DOUBLE", mean=5.0, std=2.0, skew=-0.5)
        assert cp.mean == 5.0
        assert cp.skew == -0.5


class TestDataContextObject:
    """Tests for DCO flag handling and prompt context generation."""

    def test_add_flag(self, minimal_dco):
        minimal_dco.add_flag("test_code", "warning", "test message", column="age")
        assert len(minimal_dco.flags) == 1
        assert minimal_dco.flags[0].code == "test_code"
        assert minimal_dco.flags[0].severity == "warning"
        assert minimal_dco.flags[0].column == "age"

    def test_add_flag_no_column(self, minimal_dco):
        minimal_dco.add_flag("dataset_flag", "info", "dataset-level flag")
        assert minimal_dco.flags[0].column is None

    def test_to_prompt_context_has_schema(self, minimal_dco):
        ctx = minimal_dco.to_prompt_context()
        assert "SCHEMA" in ctx
        assert "1000 rows" in ctx
        assert "age" in ctx

    def test_to_prompt_context_includes_flags(self, minimal_dco):
        minimal_dco.add_flag("test", "critical", "big problem")
        ctx = minimal_dco.to_prompt_context()
        assert "DATA FLAGS" in ctx
        assert "big problem" in ctx

    def test_to_prompt_context_flag_ordering(self, minimal_dco):
        """Critical flags should appear before info flags."""
        minimal_dco.add_flag("info_flag", "info", "minor note")
        minimal_dco.add_flag("critical_flag", "critical", "urgent issue")
        ctx = minimal_dco.to_prompt_context()
        assert ctx.index("critical") < ctx.index("info")

    def test_to_prompt_context_with_confirmed_target(self, minimal_dco):
        minimal_dco.target.column = "is_fraud"
        minimal_dco.target.confirmed_by_user = True
        ctx = minimal_dco.to_prompt_context()
        assert "TARGET: is_fraud" in ctx
        assert "confirmed_by_user=True" in ctx

    def test_to_prompt_context_with_candidates(self, minimal_dco):
        minimal_dco.target.candidates = [
            {"column": "is_fraud", "score": 0.8, "reasons": ["binary", "keyword match"]},
        ]
        ctx = minimal_dco.to_prompt_context()
        assert "not yet confirmed" in ctx
        assert "is_fraud" in ctx

    def test_to_prompt_context_with_process_log(self, minimal_dco):
        minimal_dco.process_log = ["correlation_matrix", "outlier_detection"]
        ctx = minimal_dco.to_prompt_context()
        assert "ALREADY COMPUTED" in ctx
        assert "correlation_matrix" in ctx

    def test_to_prompt_context_with_external_context(self, minimal_dco):
        minimal_dco.external_context = {"source": "Kaggle", "topic": "fraud detection"}
        ctx = minimal_dco.to_prompt_context()
        assert "EXTERNAL CONTEXT" in ctx

    def test_to_prompt_context_truncates_schema(self, minimal_dco):
        """With a tiny budget, schema should be truncated not dropped."""
        ctx = minimal_dco.to_prompt_context(token_budget=10)
        assert "truncated" in ctx.lower() or len(ctx) < 200


# ============================================================================
# 3. PROFILER
# ============================================================================

class TestProfiler:
    """Tests for the DuckDB out-of-core profiling engine."""

    def test_read_expr_csv(self):
        assert "read_csv_auto" in _read_expr("data.csv")

    def test_read_expr_tsv(self):
        assert "read_csv_auto" in _read_expr("data.tsv")

    def test_read_expr_parquet(self):
        assert "read_parquet" in _read_expr("data.parquet")

    def test_read_expr_json(self):
        assert "read_json_auto" in _read_expr("data.json")

    def test_read_expr_unsupported(self):
        with pytest.raises(ValueError, match="Unsupported"):
            _read_expr("data.xlsx")

    def test_profile_dataset_shape(self, sample_csv, tmp_path):
        dco = profile_dataset(sample_csv, sample_dir=str(tmp_path / "samples"))
        assert dco.n_rows == 100
        assert dco.n_cols == 7  # id, age, salary, category, country, is_fraud, target

    def test_profile_dataset_numeric_stats(self, sample_dco):
        age = sample_dco.columns["age"]
        assert age.dtype.upper() in {"BIGINT", "INTEGER"}
        assert age.mean is not None
        assert age.std is not None
        assert age.min_val is not None
        assert age.max_val is not None

    def test_profile_dataset_categorical_stats(self, sample_dco):
        cat = sample_dco.columns["category"]
        assert cat.distinct_count == 4
        assert cat.null_pct == 0.0

    def test_profile_dataset_reservoir_sample_created(self, sample_dco):
        assert sample_dco.reservoir_sample_path is not None
        assert os.path.exists(sample_dco.reservoir_sample_path)

    def test_profile_dataset_source_name(self, sample_csv, sample_dco):
        assert sample_dco.source_name == sample_csv

    def test_constant_column_flag(self, tmp_path):
        df = pd.DataFrame({"const_col": [1] * 50, "x": range(50)})
        csv = tmp_path / "const.csv"
        df.to_csv(csv, index=False)
        dco = profile_dataset(str(csv), sample_dir=str(tmp_path / "s"))
        flag_codes = [f.code for f in dco.flags]
        assert "constant_column" in flag_codes

    def test_near_empty_column_flag(self, tmp_path):
        data = {"almost_null": [None] * 99 + [1], "x": range(100)}
        df = pd.DataFrame(data)
        csv = tmp_path / "nulls.csv"
        df.to_csv(csv, index=False)
        dco = profile_dataset(str(csv), sample_dir=str(tmp_path / "s"))
        flag_codes = [f.code for f in dco.flags]
        assert "near_empty_column" in flag_codes

    def test_path_with_apostrophe(self, tmp_path):
        folder = tmp_path / "Bob's data"
        folder.mkdir()
        csv = folder / "a.csv"
        pd.DataFrame({"x": range(10)}).to_csv(csv, index=False)
        dco = profile_dataset(str(csv), sample_dir=str(folder / "samples"))
        assert dco.n_rows == 10
        assert os.path.isfile(dco.reservoir_sample_path)

    def test_get_class_counts(self, sample_csv):
        counts = get_class_counts(sample_csv, "target")
        # DuckDB infers yes/no as BOOLEAN, so the keys are True/False.
        assert counts[True] == 50 and counts[False] == 50


# ============================================================================
# 4. TARGET DETECTOR
# ============================================================================

class TestTargetDetector:
    """Tests for the balance-agnostic target candidate scoring."""

    def test_binary_target_keyword_scores_high(self, minimal_dco):
        candidates = detect_target_candidates(minimal_dco)
        target_entry = next((c for c in candidates if c["column"] == "target"), None)
        assert target_entry is not None
        assert target_entry["score"] >= 0.5  # keyword + binary

    def test_is_fraud_matches_keyword(self, minimal_dco):
        candidates = detect_target_candidates(minimal_dco)
        fraud_entry = next((c for c in candidates if c["column"] == "is_fraud"), None)
        assert fraud_entry is not None
        assert fraud_entry["score"] >= 0.5

    def test_last_column_bonus(self, minimal_dco):
        """The last column in the dict should get a +0.15 position bonus."""
        cols = list(minimal_dco.columns.keys())
        last_col = cols[-1]
        candidates = detect_target_candidates(minimal_dco)
        last_entry = next((c for c in candidates if c["column"] == last_col), None)
        if last_entry:
            assert any("last column" in r for r in last_entry["reasons"])

    def test_high_null_penalty(self):
        """A column with >50% nulls should get a score reduction."""
        cols = {
            "high_null_target": ColumnProfile(
                name="high_null_target", dtype="INTEGER",
                null_count=800, null_pct=0.8, distinct_count=2
            ),
        }
        dco = DataContextObject(source_name="t.csv", n_rows=1000, n_cols=1, columns=cols)
        candidates = detect_target_candidates(dco)
        entry = next((c for c in candidates if c["column"] == "high_null_target"), None)
        if entry:
            assert any("null" in r.lower() for r in entry["reasons"])

    def test_high_cardinality_text_penalty(self):
        cols = {
            "notes": ColumnProfile(
                name="notes", dtype="VARCHAR",
                null_count=0, null_pct=0.0, distinct_count=5000
            ),
        }
        dco = DataContextObject(source_name="t.csv", n_rows=10000, n_cols=1, columns=cols)
        candidates = detect_target_candidates(dco)
        # Should not appear or have very low score
        entry = next((c for c in candidates if c["column"] == "notes"), None)
        assert entry is None or entry["score"] == 0.0

    def test_token_splitting_country_no_match_y(self):
        """'country' should NOT match keyword 'y' due to token splitting."""
        tokens = _tokens("country")
        assert "y" not in tokens
        assert "country" in tokens

    def test_token_splitting_is_churn(self):
        tokens = _tokens("is_churn")
        assert "is" in tokens
        assert "churn" in tokens

    def test_results_sorted_descending(self, minimal_dco):
        candidates = detect_target_candidates(minimal_dco)
        if len(candidates) > 1:
            scores = [c["score"] for c in candidates]
            assert scores == sorted(scores, reverse=True)


# ============================================================================
# 5. HEALTH AUDIT
# ============================================================================

class TestHealthAudit:
    """Tests for target health auditing (class balance, sparsity, entropy)."""

    def test_balanced_target_no_sparse_flag(self, minimal_dco):
        minimal_dco.target.column = "target"
        result = audit_target_health(minimal_dco, "target", class_counts={"yes": 500, "no": 500})
        flag_codes = [f["code"] for f in result["flags"]]
        assert "sparse_target" not in flag_codes

    def test_sparse_target_flag(self, minimal_dco):
        minimal_dco.target.column = "is_fraud"
        # 3% minority - below default sparse_threshold (5%)
        result = audit_target_health(minimal_dco, "is_fraud", class_counts={0: 970, 1: 30})
        flag_codes = [f["code"] for f in result["flags"]]
        assert "sparse_target" in flag_codes

    def test_extreme_sparse_has_recommendations(self, minimal_dco):
        minimal_dco.target.column = "is_fraud"
        # 0.5% minority - extreme imbalance
        result = audit_target_health(minimal_dco, "is_fraud", class_counts={0: 995, 1: 5})
        assert len(result["recommendations"]) > 0
        assert any("anomaly" in r.lower() for r in result["recommendations"])

    def test_single_class_flag(self, minimal_dco):
        minimal_dco.target.column = "target"
        result = audit_target_health(minimal_dco, "target", class_counts={"yes": 1000})
        flag_codes = [f["code"] for f in result["flags"]]
        assert "single_class" in flag_codes

    def test_target_nulls_flag(self):
        cols = {
            "y": ColumnProfile(name="y", dtype="INTEGER", null_count=600, null_pct=0.6, distinct_count=2),
        }
        dco = DataContextObject(source_name="t.csv", n_rows=1000, n_cols=1, columns=cols)
        result = audit_target_health(dco, "y", class_counts={0: 300, 1: 100})
        flag_codes = [f["code"] for f in result["flags"]]
        assert "target_nulls" in flag_codes

    def test_entropy_calculation(self, minimal_dco):
        minimal_dco.target.column = "target"
        result = audit_target_health(minimal_dco, "target", class_counts={"yes": 500, "no": 500})
        # 50/50 binary entropy = 1.0
        assert result["entropy"] == 1.0

    def test_entropy_unbalanced(self, minimal_dco):
        minimal_dco.target.column = "target"
        result = audit_target_health(minimal_dco, "target", class_counts={"yes": 750, "no": 250})
        # Should be less than 1.0 for non-uniform
        assert 0 < result["entropy"] < 1.0

    def test_no_class_counts(self, minimal_dco):
        """Without class_counts, only null-based flags should appear."""
        minimal_dco.target.column = "target"
        result = audit_target_health(minimal_dco, "target")
        assert "n_classes" not in result


# ============================================================================
# 6. PROCESS REGISTRY
# ============================================================================

class TestProcessRegistry:
    """Tests for ProcessRegistry and @process decorator."""

    def test_register_and_get(self):
        reg = ProcessRegistry()
        fn = lambda **kw: None
        spec = ProcessSpec(name="test_proc", description="d", fn=fn, cost=ProcessCost.FREE)
        reg.register(spec)
        assert reg.get("test_proc").fn is fn

    def test_duplicate_raises(self):
        reg = ProcessRegistry()
        fn = lambda **kw: None
        spec = ProcessSpec(name="dup", description="d", fn=fn, cost=ProcessCost.FREE)
        reg.register(spec)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(spec)

    def test_list_all(self):
        reg = ProcessRegistry()
        for i in range(3):
            reg.register(ProcessSpec(name=f"p{i}", description="d", fn=lambda **kw: None, cost=ProcessCost.FREE, category="cat_a" if i < 2 else "cat_b"))
        assert len(reg.list()) == 3

    def test_list_by_category(self):
        reg = ProcessRegistry()
        reg.register(ProcessSpec(name="a1", description="d", fn=lambda **kw: None, cost=ProcessCost.FREE, category="viz"))
        reg.register(ProcessSpec(name="a2", description="d", fn=lambda **kw: None, cost=ProcessCost.FREE, category="stats"))
        assert len(reg.list(category="viz")) == 1

    def test_process_decorator_registers(self):
        """The global REGISTRY should contain processes registered via @process at import time."""
        # bootstrap.py imports all process modules; those imports should have populated REGISTRY
        import src.bootstrap  # noqa: F401
        assert len(REGISTRY.list()) > 0

    def test_process_cost_enum(self):
        assert ProcessCost.FREE.value == "free"
        assert ProcessCost.LLM.value == "llm"
        assert ProcessCost.NETWORK.value == "network"


# ============================================================================
# 7. SCHEDULER
# ============================================================================

class TestScheduler:
    """Tests for the concurrent process executor."""

    def test_empty_list_returns_nothing(self):
        results = list(run_selected([]))
        assert results == []

    def test_run_selected_yields_results(self):
        """Register a temporary process and verify it runs via scheduler."""
        reg = ProcessRegistry()
        fn = lambda **kw: {"type": "text", "data": "ok"}
        reg.register(ProcessSpec(name="tmp_test", description="d", fn=fn, cost=ProcessCost.FREE))
        with patch("src.tools.scheduler.REGISTRY", reg):
            results = list(run_selected(["tmp_test"]))
        assert len(results) == 1
        name, result = results[0]
        assert name == "tmp_test"
        assert result["data"] == "ok"

    def test_failing_process_yields_exception(self):
        """A process that raises should yield (name, exception), not crash."""
        reg = ProcessRegistry()
        def bad_fn(**kw):
            raise RuntimeError("boom")
        reg.register(ProcessSpec(name="bad", description="d", fn=bad_fn, cost=ProcessCost.FREE))
        with patch("src.tools.scheduler.REGISTRY", reg):
            results = list(run_selected(["bad"]))
        assert len(results) == 1
        name, result = results[0]
        assert name == "bad"
        assert isinstance(result, RuntimeError)

    def test_concurrent_multiple_processes(self):
        """Multiple processes should all complete."""
        reg = ProcessRegistry()
        for i in range(4):
            reg.register(ProcessSpec(name=f"p{i}", description="d", fn=lambda **kw: "done", cost=ProcessCost.FREE))
        with patch("src.tools.scheduler.REGISTRY", reg):
            results = list(run_selected([f"p{i}" for i in range(4)]))
        assert len(results) == 4
        assert all(r == "done" for _, r in results)


# ============================================================================
# 8. SANDBOX
# ============================================================================

class TestSandbox:
    """Tests for AST validation and subprocess-isolated code execution."""

    # -- validate_code --

    def test_safe_code_passes(self):
        assert validate_code("import math\nresult = math.pi") == []

    def test_safe_code_pandas(self):
        assert validate_code("import pandas as pd\nresult = pd.DataFrame()") == []

    def test_reject_os_import(self):
        violations = validate_code("import os")
        assert len(violations) == 1
        assert "disallowed import" in violations[0]

    def test_reject_sys_import(self):
        assert len(validate_code("import sys")) > 0

    def test_reject_subprocess_import(self):
        assert len(validate_code("import subprocess")) > 0

    def test_reject_from_import(self):
        assert len(validate_code("from os import path")) > 0

    def test_reject_eval_call(self):
        violations = validate_code("eval('1+1')")
        assert any("eval" in v for v in violations)

    def test_reject_exec_call(self):
        assert len(validate_code("exec('x=1')")) > 0

    def test_reject_open_call(self):
        assert len(validate_code("open('file.txt')")) > 0

    def test_reject_dunder_attribute(self):
        violations = validate_code("x.__class__")
        assert any("dunder" in v for v in violations)

    def test_syntax_error(self):
        violations = validate_code("def if:")
        assert len(violations) == 1
        assert "syntax" in violations[0].lower()

    def test_multiple_violations(self):
        violations = validate_code("import os\nimport sys\neval('x')")
        assert len(violations) == 3

    # -- RUNNER_SCRIPT --

    def test_runner_script_has_safe_import(self):
        assert "_safe_import" in RUNNER_SCRIPT
        assert "__import__" in RUNNER_SCRIPT

    def test_runner_script_has_allowed_imports(self):
        assert "_ALLOWED_IMPORTS" in RUNNER_SCRIPT

    def test_runner_script_has_safe_builtins(self):
        assert "safe_builtins" in RUNNER_SCRIPT

    # -- _limit_resources --

    def test_limit_resources_no_crash(self):
        """Applies the limits in a child, as run_sandboxed does: calling it here would cap
        pytest itself on POSIX. On Windows it is a no-op."""
        import subprocess, sys
        if os.name != "posix":
            _limit_resources()  # no-op without the resource module
            return
        out = subprocess.run(
            [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_AS)[0])"],
            preexec_fn=_limit_resources, capture_output=True, text=True, check=True,
        ).stdout
        assert int(out) == CONFIG.sandbox.max_memory_mb * 1024 * 1024


# ============================================================================
# 9. TOOL ADAPTER
# ============================================================================

class TestToolAdapter:
    """Tests for converting registry processes to LangChain StructuredTools."""

    def test_build_tools_returns_list(self, minimal_dco):
        import src.bootstrap  # noqa: F401 - ensure registry is populated
        from src.agent.tool_adapter import build_tools_for_session
        tools = build_tools_for_session(minimal_dco)
        assert isinstance(tools, list)
        assert len(tools) > 0

    def test_llm_cost_excluded_without_llm_fn(self, minimal_dco):
        import src.bootstrap  # noqa: F401
        from src.agent.tool_adapter import build_tools_for_session
        tools = build_tools_for_session(minimal_dco, llm_fn=None)
        # LLM-cost tools should be excluded
        llm_processes = [s.name for s in REGISTRY.list() if s.cost == ProcessCost.LLM]
        tool_names = {t.name for t in tools}
        for name in llm_processes:
            assert name not in tool_names

    def test_network_cost_excluded_without_search_fn(self, minimal_dco):
        import src.bootstrap  # noqa: F401
        from src.agent.tool_adapter import build_tools_for_session
        tools = build_tools_for_session(minimal_dco, search_fn=None)
        network_processes = [s.name for s in REGISTRY.list() if s.cost == ProcessCost.NETWORK]
        tool_names = {t.name for t in tools}
        for name in network_processes:
            assert name not in tool_names

    def test_sandbox_tool_off_by_default(self, minimal_dco):
        import src.bootstrap  # noqa: F401
        from src.agent.tool_adapter import build_tools_for_session
        tools = build_tools_for_session(minimal_dco)
        tool_names = {t.name for t in tools}
        assert "run_python_code" not in tool_names

    def test_sandbox_tool_included_when_enabled(self, minimal_dco):
        import src.bootstrap  # noqa: F401
        from src.agent.tool_adapter import build_tools_for_session
        tools = build_tools_for_session(minimal_dco, enable_sandbox=True)
        tool_names = {t.name for t in tools}
        assert "run_python_code" in tool_names

    def test_build_sandbox_tool_name(self, minimal_dco):
        from src.agent.tool_adapter import build_sandbox_tool
        tool = build_sandbox_tool(minimal_dco)
        assert tool.name == "run_python_code"


# ============================================================================
# 10. CHAT MEMORY
# ============================================================================

class TestChatMemory:
    """Tests for rolling chat memory with summary folding."""

    def test_add_stores_message(self):
        mem = ChatMemory(keep_recent=5)
        mem.add("user", "hello")
        assert len(mem.recent) == 1
        assert mem.recent[0]["role"] == "user"
        assert mem.recent[0]["content"] == "hello"

    def test_recent_bounded_by_keep_recent(self):
        mem = ChatMemory(keep_recent=3)
        for i in range(5):
            mem.add("user", f"msg {i}")
        assert len(mem.recent) == 3
        assert mem.recent[0]["content"] == "msg 2"

    def test_overflow_dropped_without_summarize_fn(self):
        mem = ChatMemory(keep_recent=2)
        for i in range(5):
            mem.add("user", f"msg {i}")
        # No summarize_fn -> overflow dropped, summary stays empty
        assert mem.summary == ""
        assert len(mem.recent) == 2

    def test_overflow_calls_summarize_fn(self):
        mem = ChatMemory(keep_recent=2)
        summarize_fn = MagicMock(return_value="summary of older messages")
        for i in range(4):
            mem.add("user", f"msg {i}", summarize_fn=summarize_fn)
        assert summarize_fn.called
        assert mem.summary == "summary of older messages"

    def test_as_context_empty_when_no_summary(self):
        mem = ChatMemory(keep_recent=5)
        assert mem.as_context() == ""

    def test_as_context_returns_summary(self):
        mem = ChatMemory(keep_recent=5)
        mem.summary = "User asked about fraud detection."
        ctx = mem.as_context()
        assert "CONVERSATION SUMMARY" in ctx
        assert "fraud detection" in ctx


# ============================================================================
# 11. AGENT GRAPH
# ============================================================================

class TestAgentGraph:
    """Tests for LangGraph agent construction and HITL configuration."""

    def test_agent_state_has_approved_key(self):
        """Verify the name-mangling fix: 'approved' not '__approved'."""
        annotations = AgentState.__annotations__
        assert "approved" in annotations
        assert "__approved" not in annotations

    def test_build_graph_hitl_requires_checkpointer(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools = MagicMock(return_value=mock_llm)
        with pytest.raises(ValueError, match="checkpointer"):
            build_graph(llm=mock_llm, tools=[], enable_hitl=True, checkpointer=None)

    def test_build_graph_no_hitl_no_tools(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools = MagicMock(return_value=mock_llm)
        graph = build_graph(llm=mock_llm, tools=[])
        assert graph is not None

    def test_build_graph_with_tools(self):
        mock_llm = MagicMock()
        mock_llm.bind_tools = MagicMock(return_value=mock_llm)
        from langchain_core.tools import StructuredTool
        mock_tool = StructuredTool.from_function(func=lambda: "ok", name="test_tool", description="test")
        graph = build_graph(llm=mock_llm, tools=[mock_tool])
        assert graph is not None


# ============================================================================
# 12. CHECKPOINTER
# ============================================================================

class TestCheckpointer:
    """Tests for SQLite checkpointer with connection caching."""

    def test_conn_cache_is_dict(self):
        assert isinstance(_conn_cache, dict)

    def test_get_checkpointer_returns_object(self, tmp_path):
        db_path = str(tmp_path / "test_cp.db")
        cp = get_checkpointer(db_path)
        assert cp is not None

    def test_connection_caching(self, tmp_path):
        db_path = str(tmp_path / "cache_test.db")
        cp1 = get_checkpointer(db_path)
        cp2 = get_checkpointer(db_path)
        # Same db_path should return cached connection
        assert db_path in _conn_cache


# ============================================================================
# 13. VISION
# ============================================================================

class TestVision:
    """Tests for multimodal image-to-text context pipeline."""

    def test_encode_image_base64(self, tmp_path):
        # Create a tiny 1-byte test file
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG\r\n")
        result = encode_image_base64(str(img))
        assert isinstance(result, str)
        assert len(result) > 0

    def test_describe_image_calls_vision_fn(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG\r\n")
        mock_vision = MagicMock(return_value="A bar chart showing revenue by quarter.")
        result = describe_image(str(img), vision_fn=mock_vision)
        assert mock_vision.called
        assert result == "A bar chart showing revenue by quarter."

    def test_describe_image_passes_correct_args(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(b"\x89PNG\r\n")
        mock_vision = MagicMock(return_value="desc")
        describe_image(str(img), vision_fn=mock_vision, mime_type="image/jpeg", prompt="custom prompt")
        args = mock_vision.call_args[0]
        assert args[1] == "image/jpeg"
        assert args[2] == "custom prompt"

    def test_attach_image_context_creates_entry(self, minimal_dco):
        attach_image_context(minimal_dco, "A scatter plot.", "chart1")
        assert minimal_dco.external_context is not None
        assert len(minimal_dco.external_context["images"]) == 1
        assert minimal_dco.external_context["images"][0]["label"] == "chart1"

    def test_attach_image_context_accumulates(self, minimal_dco):
        attach_image_context(minimal_dco, "Chart A", "a")
        attach_image_context(minimal_dco, "Chart B", "b")
        assert len(minimal_dco.external_context["images"]) == 2


# ============================================================================
# 14. CONTEXT LOOKUP
# ============================================================================

class TestContextLookup:
    """Tests for web/LLM context lookup processes."""

    def test_web_context_raises_without_search_fn(self, minimal_dco):
        with pytest.raises(ValueError, match="search_fn"):
            web_context_lookup(dco=minimal_dco, search_fn=None)

    def test_llm_context_raises_without_llm_fn(self, minimal_dco):
        with pytest.raises(ValueError, match="llm_fn"):
            llm_context_lookup(dco=minimal_dco, llm_fn=None)

    def test_web_context_calls_search_fn(self, minimal_dco, mock_search_fn):
        result = web_context_lookup(dco=minimal_dco, search_fn=mock_search_fn)
        assert result["type"] == "text"
        assert "Kaggle" in result["data"]

    def test_llm_context_calls_llm_fn(self, minimal_dco, mock_llm_fn):
        result = llm_context_lookup(dco=minimal_dco, llm_fn=mock_llm_fn)
        assert result["type"] == "text"
        assert isinstance(result["data"], str)
