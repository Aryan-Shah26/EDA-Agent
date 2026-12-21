# -*- coding: utf-8 -*-
"""
Metric 1: Task Completion / Correctness

Two layers:
  1A-1G: unit-level correctness of the agent's deterministic TOOLS (profiler,
         target detector, health audit, feature engineering, model selection,
         cleaning plan, built-in processes) against the ground truth manifest.
         These call the functions directly — fast, no LLM, run by default.
  1H:    end-to-end correctness of the AGENT itself — the real compiled graph,
         a real LLM, and a curated subset of datasets (Issues #2/#3: 1A-1G
         alone can't tell you whether the agent ever calls the right tools).
         Marked @pytest.mark.llm, skipped without GROQ_API_KEY.

Reports: % tasks correctly completed (pass/fail per assertion).
"""
import os
import sys
import pytest
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.bootstrap  # noqa: F401
from benchmarks.dataset_generators import DATASET_REGISTRY
from benchmarks.ground_truth import MANIFESTS
from src.ingestion.profiler import profile_dataset, get_class_counts
from src.target_analysis.detector import detect_target_candidates
from src.target_analysis.health_audit import audit_target_health
from src.feature_model.feature_engineering import suggest_feature_engineering
from src.feature_model.model_selection import infer_problem_type, suggest_models
from src.tools.builtin_processes import (
    missingness_report, correlation_matrix, distribution_summary,
    data_cleaning_plan, box_plots, nullity_matrix,
)
from src.agent.tool_adapter import build_tools_for_session
from src.agent.graph import build_graph
from benchmarks.agent_harness import run_agent_task


# ═══════════════════════════════════════════════════════════════════════════
# 1A. PROFILER CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

_all_names = list(DATASET_REGISTRY.keys())


class TestProfilerCorrectness:
    """Verify profiler produces correct shape, dtypes, and flags for every dataset."""

    @pytest.mark.parametrize("ds_name", _all_names)
    def test_row_count(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        assert dco.n_rows == manifest.n_rows, (
            f"{ds_name}: expected {manifest.n_rows} rows, got {dco.n_rows}"
        )

    @pytest.mark.parametrize("ds_name", _all_names)
    def test_column_count(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        assert dco.n_cols == manifest.n_cols, (
            f"{ds_name}: expected {manifest.n_cols} cols, got {dco.n_cols}"
        )

    @pytest.mark.parametrize("ds_name", _all_names)
    def test_reservoir_sample_exists(self, ds_name, all_dcos):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        if dco.n_rows > 0:
            assert dco.reservoir_sample_path is not None
            assert os.path.exists(dco.reservoir_sample_path)

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.flags.constant_columns])
    def test_constant_column_flag(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        flag_cols = [f.column for f in dco.flags if f.code == "constant_column"]
        for expected_col in manifest.flags.constant_columns:
            assert expected_col in flag_cols, (
                f"{ds_name}: expected constant_column flag for '{expected_col}', got flags on {flag_cols}"
            )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.flags.near_empty_columns])
    def test_near_empty_column_flag(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        flag_cols = [f.column for f in dco.flags if f.code == "near_empty_column"]
        for expected_col in manifest.flags.near_empty_columns:
            assert expected_col in flag_cols, (
                f"{ds_name}: expected near_empty_column flag for '{expected_col}', got flags on {flag_cols}"
            )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.columns_with_nulls])
    def test_nulls_detected(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        for col_name in manifest.columns_with_nulls:
            prof = dco.columns.get(col_name)
            assert prof is not None, f"{ds_name}: column '{col_name}' not found in profile"
            assert prof.null_pct > 0, (
                f"{ds_name}: expected nulls in '{col_name}', got null_pct={prof.null_pct}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# 1B. TARGET DETECTION CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

_datasets_with_target = [n for n, m in MANIFESTS.items() if m.target.top_candidate]


class TestTargetDetection:
    """Verify target detector identifies the correct top candidate."""

    @pytest.mark.parametrize("ds_name", _datasets_with_target)
    def test_top_candidate(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        candidates = detect_target_candidates(dco)
        if not candidates:
            pytest.fail(f"{ds_name}: no target candidates detected, expected '{manifest.target.top_candidate}'")
        top = candidates[0]["column"]
        assert top == manifest.target.top_candidate, (
            f"{ds_name}: expected top candidate '{manifest.target.top_candidate}', got '{top}'"
        )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.target.keyword_matches])
    def test_keyword_columns_score(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        candidates = detect_target_candidates(dco)
        candidate_cols = {c["column"] for c in candidates}
        for kw_col in manifest.target.keyword_matches:
            assert kw_col in candidate_cols, (
                f"{ds_name}: expected '{kw_col}' to be a target candidate via keyword match"
            )

    def test_no_obvious_target_returns_low_scores(self, all_dcos):
        if "no_obvious_target" not in all_dcos:
            pytest.skip("Dataset no_obvious_target failed to profile")
        dco = all_dcos["no_obvious_target"]
        candidates = detect_target_candidates(dco)
        if candidates:
            assert candidates[0]["score"] < 0.5, (
                f"no_obvious_target: top candidate scored {candidates[0]['score']}, expected < 0.5"
            )

    @pytest.mark.parametrize("ds_name", _all_names)
    def test_candidates_sorted_descending(self, ds_name, all_dcos):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        candidates = detect_target_candidates(dco)
        scores = [c["score"] for c in candidates]
        assert scores == sorted(scores, reverse=True), (
            f"{ds_name}: candidates not sorted descending by score"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 1C. HEALTH AUDIT CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

_datasets_with_health = [n for n, m in MANIFESTS.items()
                         if m.health.sparse_target or m.health.single_class or m.health.target_nulls]


class TestHealthAudit:
    """Verify health audit detects imbalance, single-class, and target null flags."""

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.health.sparse_target])
    def test_sparse_target_detected(self, ds_name, all_dcos, all_csv_paths, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        target_col = manifest.target.top_candidate
        dco.target.column = target_col
        class_counts = get_class_counts(all_csv_paths[ds_name], target_col)
        result = audit_target_health(dco, target_col, class_counts)
        flag_codes = [f["code"] for f in result["flags"]]
        assert "sparse_target" in flag_codes, (
            f"{ds_name}: expected sparse_target flag, got {flag_codes}"
        )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.health.extreme_sparse])
    def test_extreme_sparse_has_recommendations(self, ds_name, all_dcos, all_csv_paths, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        target_col = manifest.target.top_candidate
        dco.target.column = target_col
        class_counts = get_class_counts(all_csv_paths[ds_name], target_col)
        result = audit_target_health(dco, target_col, class_counts)
        assert len(result["recommendations"]) > 0, (
            f"{ds_name}: expected recommendations for extreme sparse target"
        )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.health.single_class])
    def test_single_class_detected(self, ds_name, all_dcos, all_csv_paths, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        target_col = manifest.target.top_candidate
        dco.target.column = target_col
        class_counts = get_class_counts(all_csv_paths[ds_name], target_col)
        result = audit_target_health(dco, target_col, class_counts)
        flag_codes = [f["code"] for f in result["flags"]]
        assert "single_class" in flag_codes, (
            f"{ds_name}: expected single_class flag, got {flag_codes}"
        )

    def test_balanced_no_sparse_flag(self, all_dcos):
        """Mild imbalance (80/20) should NOT trigger sparse_target."""
        ds_name = "mild_imbalance_80_20"
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        dco.target.column = "target"
        result = audit_target_health(dco, "target", class_counts={0: 800, 1: 200})
        flag_codes = [f["code"] for f in result["flags"]]
        assert "sparse_target" not in flag_codes, (
            f"{ds_name}: 80/20 split should NOT trigger sparse_target"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 1D. FEATURE ENGINEERING CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

class TestFeatureEngineering:
    """Verify feature engineering suggestions match ground truth."""

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.features.high_null_columns])
    def test_high_null_detected(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        result = suggest_feature_engineering(dco)
        found_cols = [s["column"] for s in result["data"] if s["kind"] == "missingness"]
        for expected_col in manifest.features.high_null_columns:
            assert expected_col in found_cols, (
                f"{ds_name}: expected missingness suggestion for '{expected_col}', found {found_cols}"
            )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.features.skew_transform_columns])
    def test_skew_transform_detected(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        result = suggest_feature_engineering(dco)
        found_cols = [s["column"] for s in result["data"] if s["kind"] == "skew_transform"]
        for expected_col in manifest.features.skew_transform_columns:
            assert expected_col in found_cols, (
                f"{ds_name}: expected skew_transform for '{expected_col}', found {found_cols}"
            )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.features.drop_identifier_columns])
    def test_identifier_drop_detected(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        result = suggest_feature_engineering(dco)
        found_cols = [s["column"] for s in result["data"] if s["kind"] == "drop_identifier"]
        for expected_col in manifest.features.drop_identifier_columns:
            assert expected_col in found_cols, (
                f"{ds_name}: expected drop_identifier for '{expected_col}', found {found_cols}"
            )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.features.high_cardinality_columns])
    def test_high_cardinality_detected(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        result = suggest_feature_engineering(dco)
        found_cols = [s["column"] for s in result["data"] if s["kind"] == "high_cardinality_encoding"]
        for expected_col in manifest.features.high_cardinality_columns:
            assert expected_col in found_cols, (
                f"{ds_name}: expected high_cardinality_encoding for '{expected_col}', found {found_cols}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# 1E. MODEL SELECTION CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

class TestModelSelection:
    """Verify model selection correctly infers problem type and sparsity tier."""

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.target.is_binary])
    def test_binary_classification_inferred(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        problem_type = infer_problem_type(dco)
        assert problem_type == "binary_classification", (
            f"{ds_name}: expected binary_classification, got {problem_type}"
        )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.target.is_regression])
    def test_regression_inferred(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        problem_type = infer_problem_type(dco)
        assert problem_type == "regression", (
            f"{ds_name}: expected regression, got {problem_type}"
        )

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.target.is_multiclass])
    def test_multiclass_inferred(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        dco.target.column = manifest.target.top_candidate
        problem_type = infer_problem_type(dco)
        assert problem_type == "multiclass_classification", (
            f"{ds_name}: expected multiclass_classification, got {problem_type}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 1F. CLEANING PLAN CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

class TestCleaningPlan:
    """Verify data cleaning plan recommends correct strategies."""

    @pytest.mark.parametrize("ds_name", [n for n, m in MANIFESTS.items() if m.cleaning.drop_columns])
    def test_drop_column_recommended(self, ds_name, all_dcos, all_manifests):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        result = data_cleaning_plan(dco)
        drop_cols = [r["Column"] for r in result["data"] if r["Recommended Action"] == "Drop Column"]
        for expected_col in manifest.cleaning.drop_columns:
            assert expected_col in drop_cols, (
                f"{ds_name}: expected Drop Column for '{expected_col}', got drops for {drop_cols}"
            )

    @pytest.mark.parametrize("ds_name", ["clean_classification_balanced", "clean_binary", "clean_regression"])
    def test_clean_dataset_no_cleaning_needed(self, ds_name, all_dcos):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        result = data_cleaning_plan(dco)
        assert len(result["data"]) == 0, (
            f"{ds_name}: clean dataset should produce empty cleaning plan, got {len(result['data'])} items"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 1G. BUILT-IN PROCESS TOOL CORRECTNESS
# ═══════════════════════════════════════════════════════════════════════════

class TestBuiltinProcesses:
    """Verify built-in processes return correct structure and don't crash."""

    @pytest.mark.parametrize("ds_name", _all_names)
    def test_missingness_report_runs(self, ds_name, all_dcos):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        result = missingness_report(dco)
        assert result["type"] == "table"
        assert isinstance(result["data"], list)

    @pytest.mark.parametrize("ds_name", [n for n in _all_names if n != "single_row" and n != "all_categorical"])
    def test_correlation_matrix_runs(self, ds_name, all_dcos):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        result = correlation_matrix(dco)
        assert result["type"] == "heatmap"

    def test_target_leakage_correlation(self, all_dcos):
        """target_leakage_perfect: leaked feature should have |r| > 0.95 with target."""
        ds_name = "target_leakage_perfect"
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        dco.target.column = "target"
        # Import inline to avoid top-level circular issues
        from src.tools.builtin_processes import target_correlation_rank
        result = target_correlation_rank(dco)
        assert result["data"], (
            "target_correlation_rank returned no data for target_leakage_perfect"
        )
        top_feature = result["data"][0]
        assert top_feature["Feature"] == "feat_leaked", (
            f"Expected feat_leaked as top correlated, got {top_feature['Feature']}"
        )
        assert abs(top_feature["Correlation"]) > 0.95, (
            f"Expected |r| > 0.95, got {top_feature['Correlation']}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 1H. END-TO-END AGENT TASKS (real graph, real LLM)
#
# FIX (Issues #2, #3): everything above calls deterministic tool functions
# directly — it validates the TOOLS, not the AGENT. "100% task completion"
# from those tests only means the underlying functions are correct; it says
# nothing about whether the agent decides to call them, in what order, or
# whether it reports what it found. This section runs the actual compiled
# LangGraph agent (build_graph) against a real LLM and grades the agent's
# own tool-call trace + final answer against the ground truth manifest.
#
# Kept to a curated subset (not all 30 datasets) because each case is a real
# LLM call — costs time/tokens. Marked @pytest.mark.llm; skipped without
# GROQ_API_KEY (see agent_harness.make_llm / conftest.llm_reasoning).
# ═══════════════════════════════════════════════════════════════════════════

_E2E_DATASETS = [
    "clean_binary",              # sanity: no issues to over-report
    "high_null_columns",         # should surface missingness / drop suggestion
    "severe_imbalance_99_1",     # should surface class imbalance
    "target_leakage_perfect",    # should surface leakage
    "identifier_leakage",        # should surface identifier column
    "fraud_detection_full",      # composite case
]
_E2E_DATASETS = [d for d in _E2E_DATASETS if d in MANIFESTS]


def _expected_terms(manifest) -> set[str]:
    """Ground-truth strings we expect to see referenced in the agent's own
    tool calls or final answer (column names are the most reliable signal —
    they're unambiguous, unlike free-text phrasing)."""
    terms = set()
    if manifest.target.top_candidate:
        terms.add(manifest.target.top_candidate)
    for issue in manifest.planted_issues[:3]:
        if issue.column:
            terms.add(issue.column)
    return terms


@pytest.mark.llm
class TestAgentEndToEndTaskCompletion:
    """Runs the real agent end-to-end and checks it actually did the work."""

    @pytest.mark.parametrize("ds_name", _E2E_DATASETS)
    def test_agent_completes_analysis_task(self, ds_name, all_dcos, all_manifests, llm_reasoning):
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]

        tools = build_tools_for_session(dco, enable_sandbox=False)
        graph = build_graph(llm=llm_reasoning, tools=tools)

        prompt = (
            "Analyze this dataset. Identify the likely prediction target and "
            "any data quality issues (missing values, imbalance, leakage, "
            "identifier columns). Be specific about column names."
        )
        result, stats, tool_messages, transcript = run_agent_task(graph, dco, prompt)

        print(f"\n  {ds_name}: {stats.as_dict()}")

        # Issue #3: the agent must actually have USED tools — a direct-answer
        # response with zero tool calls means it's not doing real EDA work.
        assert stats.tool_call_count > 0, (
            f"{ds_name}: agent completed the task without calling any tools"
        )

        expected = _expected_terms(manifest)
        found = {term for term in expected if term in transcript}
        missed = expected - found
        if missed:
            print(f"  {ds_name} MISSED terms in agent transcript: {missed}")
        # At least half of the expected ground-truth signals must surface
        # somewhere in the agent's tool calls + final answer.
        if expected:
            coverage = len(found) / len(expected)
            assert coverage >= 0.5, (
                f"{ds_name}: agent transcript covered only {coverage:.0%} of "
                f"expected findings {expected}; found {found}"
            )
