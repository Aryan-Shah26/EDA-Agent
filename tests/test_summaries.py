from src.tools.summaries import summarize, MAX_SUMMARY_CHARS


def test_table_lists_first_15_rows_and_total():
    rows = [{"column": f"c{i}", "null_pct": i / 100} for i in range(40)]
    s = summarize("missingness_report", {"type": "table", "data": rows})
    assert "c14" in s and "c15" not in s and "40 rows total" in s


def test_table_includes_note():
    s = summarize("x", {"type": "table", "data": [], "note": "no target set"})
    assert "no target set" in s


def test_heatmap_top_10_pairs_by_abs_value():
    cols = [f"v{i}" for i in range(6)]
    m = [[1.0 if i == j else 0.01 * (i + j) for j in range(6)] for i in range(6)]
    m[0][5] = m[5][0] = -0.95
    s = summarize("correlation_matrix", {"type": "heatmap", "columns": cols, "matrix": m})
    assert s.index("v0") < s.index("v3")      # strongest pair listed first
    assert "-0.95" in s and s.count("\n") <= 11


def test_boxplots_have_stats_but_no_raw_values():
    data = {"amount": [1.0, 2.0, 3.0, 4.0, 1000.123456]}
    s = summarize("box_plots", {"type": "altair_boxplots", "data": data})
    assert "median" in s and "outliers=1" in s and "1000.123456" not in s


def test_null_matrix_reports_pct_per_column():
    s = summarize("nullity_matrix", {"type": "null_matrix", "data": {"a": [0, 1, 1, 0]}, "rows": 4})
    assert "a" in s and "50.0%" in s


def test_automl_lists_leaderboard_and_top_features():
    r = {"type": "automl_results", "task": "Classification",
         "leaderboard": [{"Model": "Random Forest", "Accuracy": 0.9}],
         "feature_importance": [{"Feature": f"f{i}", "Importance": 1 / (i + 1)} for i in range(8)]}
    s = summarize("run_automl_suite", r)
    assert "Random Forest" in s and "f4" in s and "f5" not in s


def test_multi_chart_and_grouped():
    hist = {"kind": "histogram", "counts": [0, 5, 9, 0], "bin_edges": [0, 1, 2, 3, 4]}
    assert "peak" in summarize("distribution_summary", {"type": "multi_chart", "data": {"age": hist}})
    g = {"kind": "grouped_histogram", "bin_edges": [0, 1, 2], "class_counts": {"0": [3, 1], "1": [0, 4]}}
    assert "class 1" in summarize("feature_vs_target_distributions", {"type": "multi_chart_grouped", "data": {"age": g}})


def test_everything_is_capped():
    huge = {"type": "text", "data": "x" * 50_000}
    assert len(summarize("t", huge)) <= MAX_SUMMARY_CHARS


def test_malformed_payloads_never_raise():
    bad = [
        {"type": "multi_chart", "data": {"a": {"kind": "histogram", "counts": [], "bin_edges": [0]}}},
        {"type": "multi_chart", "data": {"a": "not a dict"}},
        {"type": "table", "data": 5},
        {"type": "altair_boxplots", "data": {"a": ["x", "y"]}},
        {"type": "heatmap", "columns": ["a", "b", "c"], "matrix": [[1.0]]},
    ]
    for payload in bad:
        s = summarize("t", payload)
        assert isinstance(s, str) and s and "keys" in s


def test_exception_and_unknown_type():
    assert "boom" in summarize("t", ValueError("boom"))
    assert "keys" in summarize("t", {"type": "mystery", "payload": [1, 2, 3]})
