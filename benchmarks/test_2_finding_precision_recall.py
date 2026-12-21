# -*- coding: utf-8 -*-
"""
Metric 2: Finding Precision / Recall

Plants known issues into datasets and checks whether the agent's deterministic
tools detect them. Computes True Positives, False Positives, False Negatives,
and derives Precision, Recall, F1 — overall and per issue category.

Reports: Precision, Recall, F1 per category and aggregate.
"""
import os
import sys
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import src.bootstrap  # noqa: F401
from benchmarks.ground_truth import MANIFESTS, PlantedIssue
from src.ingestion.profiler import get_class_counts
from src.target_analysis.detector import detect_target_candidates
from src.target_analysis.health_audit import audit_target_health
from src.feature_model.feature_engineering import suggest_feature_engineering
from src.tools.builtin_processes import (
    missingness_report, correlation_matrix, data_cleaning_plan, box_plots,
    target_correlation_rank,
)


# ---------------------------------------------------------------------------
# Helper: collect all agent findings for a given DCO
# ---------------------------------------------------------------------------

def _collect_findings(dco, csv_path, manifest):
    """
    Run all relevant deterministic tools and return a set of
    (category, column_or_None) tuples representing what the agent found.
    """
    findings = set()

    # 1. Profiler flags
    for flag in dco.flags:
        if flag.code == "constant_column":
            findings.add(("constant_column", flag.column))
        elif flag.code == "near_empty_column":
            findings.add(("missing_values", flag.column))

    # 2. Missingness report
    miss = missingness_report(dco)
    for row in miss.get("data", []):
        if row["null_pct"] > 0:
            findings.add(("missing_values", row["column"]))

    # 3. Feature engineering suggestions
    if manifest.target.top_candidate:
        dco.target.column = manifest.target.top_candidate
    result = suggest_feature_engineering(dco)
    for s in result.get("data", []):
        kind = s.get("kind", "")
        col = s.get("column", "")
        if kind == "missingness":
            findings.add(("missing_values", col))
        elif kind == "skew_transform":
            findings.add(("skewed_distribution", col))
        elif kind == "drop_identifier":
            findings.add(("identifier_column", col))
        elif kind == "high_cardinality_encoding":
            findings.add(("high_cardinality", col))
        elif kind == "datetime_decomposition":
            findings.add(("datetime_decomposition", col))

    # 4. Cleaning plan
    plan = data_cleaning_plan(dco)
    for row in plan.get("data", []):
        action = row.get("Recommended Action", "")
        col = row.get("Column", "")
        if action == "Drop Column":
            findings.add(("missing_values", col))

    # 5. Health audit (if target is known)
    if manifest.target.top_candidate:
        try:
            cc = get_class_counts(csv_path, manifest.target.top_candidate)
            health = audit_target_health(dco, manifest.target.top_candidate, cc)
            for f in health.get("flags", []):
                if f["code"] == "sparse_target":
                    findings.add(("class_imbalance", manifest.target.top_candidate))
                elif f["code"] == "single_class":
                    findings.add(("single_class", manifest.target.top_candidate))
        except Exception:
            pass

    # 6. Target correlation (leakage detection)
    if manifest.target.top_candidate and dco.reservoir_sample_path:
        try:
            corr_result = target_correlation_rank(dco)
            for row in corr_result.get("data", []):
                if abs(row.get("Correlation", 0)) > 0.95:
                    findings.add(("target_leakage", row["Feature"]))
        except Exception:
            pass

    return findings


def _planted_to_tuples(issues: list[PlantedIssue]) -> set[tuple[str, str | None]]:
    """Convert planted issues to (category, column) tuples for comparison."""
    return {(i.category, i.column) for i in issues}


# ═══════════════════════════════════════════════════════════════════════════
# PRECISION / RECALL TESTS
# ═══════════════════════════════════════════════════════════════════════════

_datasets_with_issues = [n for n, m in MANIFESTS.items() if m.planted_issues]


class TestFindingDetection:
    """For each dataset with planted issues, verify agents find them."""

    @pytest.mark.parametrize("ds_name", _datasets_with_issues)
    def test_planted_issues_detected(self, ds_name, all_dcos, all_csv_paths, all_manifests):
        """Each planted issue should appear in the agent's findings (recall check)."""
        if ds_name not in all_dcos:
            pytest.skip(f"Dataset {ds_name} failed to profile")
        dco = all_dcos[ds_name]
        manifest = all_manifests[ds_name]
        csv_path = all_csv_paths[ds_name]
        findings = _collect_findings(dco, csv_path, manifest)
        planted = _planted_to_tuples(manifest.planted_issues)

        missed = planted - findings
        # We allow some issues to be missed (this is what we're measuring)
        # but we record them for the report
        if missed:
            # Soft assertion — record but don't fail (recall < 100% is expected for some categories)
            print(f"\n  {ds_name} MISSED issues: {missed}")


class TestPrecisionRecallReport:
    """Aggregate precision/recall/F1 across all datasets with planted issues."""

    def test_aggregate_metrics(self, all_dcos, all_csv_paths, all_manifests):
        """Compute and report overall and per-category P/R/F1."""
        total_tp = 0
        total_fp = 0
        total_fn = 0
        category_stats: dict[str, dict] = {}

        for ds_name in _datasets_with_issues:
            if ds_name not in all_dcos:
                continue
            dco = all_dcos[ds_name]
            manifest = all_manifests[ds_name]
            csv_path = all_csv_paths[ds_name]
            findings = _collect_findings(dco, csv_path, manifest)
            planted = _planted_to_tuples(manifest.planted_issues)

            tp = findings & planted
            fn = planted - findings
            fp = findings - planted  # agent found something not planted

            total_tp += len(tp)
            total_fn += len(fn)
            # FIX (Issue #1): count every unplanted finding as a false positive,
            # not just findings whose category happens to appear elsewhere in
            # this dataset's manifest. The previous filter silently dropped any
            # FP whose category wasn't already planted somewhere in the same
            # dataset, which inflated precision.
            total_fp += len(fp)

            # Per-category (now includes FP, so per-category precision is real too)
            for cat, col in fp:
                if cat not in category_stats:
                    category_stats[cat] = {"tp": 0, "fp": 0, "fn": 0}
                category_stats[cat]["fp"] += 1

            for issue in manifest.planted_issues:
                cat = issue.category
                if cat not in category_stats:
                    category_stats[cat] = {"tp": 0, "fp": 0, "fn": 0}
                key = (issue.category, issue.column)
                if key in findings:
                    category_stats[cat]["tp"] += 1
                else:
                    category_stats[cat]["fn"] += 1

        # Compute aggregate metrics
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print("\n" + "=" * 70)
        print("FINDING PRECISION / RECALL REPORT")
        print("=" * 70)
        print(f"\n  AGGREGATE: TP={total_tp}  FP={total_fp}  FN={total_fn}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall:    {recall:.3f}")
        print(f"  F1:        {f1:.3f}")

        print("\n  PER-CATEGORY BREAKDOWN:")
        for cat, stats in sorted(category_stats.items()):
            cat_tp, cat_fn, cat_fp = stats["tp"], stats["fn"], stats["fp"]
            cat_recall = cat_tp / (cat_tp + cat_fn) if (cat_tp + cat_fn) > 0 else 0
            cat_precision = cat_tp / (cat_tp + cat_fp) if (cat_tp + cat_fp) > 0 else 0
            print(f"    {cat:30s}  TP={cat_tp}  FP={cat_fp}  FN={cat_fn}  "
                  f"Precision={cat_precision:.3f}  Recall={cat_recall:.3f}")

        print("=" * 70)

        # Baseline bars — adjust once a real pass has established a trustworthy
        # number post-fix. Both are now computed against ALL findings (see Issue #1).
        assert recall >= 0.5, (
            f"Overall recall {recall:.3f} is below 0.5 — agent misses too many planted issues"
        )
        assert precision >= 0.5, (
            f"Overall precision {precision:.3f} is below 0.5 — agent over-reports unplanted issues"
        )
