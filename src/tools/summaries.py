"""
LLM-facing summaries of tool results. Agent tools return (summary, artifact):
the LLM sees only the short text produced here, while the UI receives the full
result dict. Summaries therefore carry the *findings* (top pairs, medians,
outlier counts, leaderboards) but never raw data, and are hard-capped at
MAX_SUMMARY_CHARS so a wide table or a huge text blob can't flood the context.

One private helper per result `type`; unknown types fall back to key names and
sizes only. summarize() never raises - exceptions and non-dict results are
rendered as their string form.
"""
from typing import Any, Callable

import numpy as np

MAX_SUMMARY_CHARS = 2000
TABLE_ROWS = 15
HEATMAP_PAIRS = 10
BAR_CATEGORIES = 5
TOP_FEATURES = 5
_TRUNCATION_MARKER = "… [truncated]"


def _fmt(v: Any) -> str:
    """Compact scalar formatting: floats to 4 significant figures."""
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def _row_line(row: Any) -> str:
    if isinstance(row, dict):
        return ", ".join(f"{k}={_fmt(v)}" for k, v in row.items())
    return _fmt(row)


def _table(result: dict) -> str:
    rows = result.get("data") or []
    lines = [_row_line(r) for r in rows[:TABLE_ROWS]]
    lines.append(f"{len(rows)} rows total")
    return "\n".join(lines)


def _heatmap(result: dict) -> str:
    cols, matrix = result.get("columns") or [], result.get("matrix") or []
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = matrix[i][j]
            if v is not None and not np.isnan(v):
                pairs.append((abs(v), cols[i], cols[j], v))
    if not pairs:
        return "No column pairs to report."
    pairs.sort(key=lambda p: p[0], reverse=True)
    lines = [f"Top {min(HEATMAP_PAIRS, len(pairs))} of {len(pairs)} column pairs by |correlation|:"]
    lines += [f"{a} x {b}: {v:+.4g}" for _, a, b, v in pairs[:HEATMAP_PAIRS]]
    return "\n".join(lines)


def _peak_bin(counts: list, edges: list) -> str:
    i = int(np.argmax(counts))
    return f"[{_fmt(edges[i])}, {_fmt(edges[i + 1])})"


def _multi_chart(result: dict) -> str:
    lines = []
    for col, chart in (result.get("data") or {}).items():
        if chart.get("kind") == "histogram":
            counts, edges = chart["counts"], chart["bin_edges"]
            non_empty = sum(1 for c in counts if c)
            lines.append(
                f"{col}: histogram range [{_fmt(edges[0])}, {_fmt(edges[-1])}], "
                f"peak bin {_peak_bin(counts, edges)} (n={counts[int(np.argmax(counts))]}), "
                f"{non_empty}/{len(counts)} bins non-empty"
            )
        elif chart.get("kind") == "bar":
            top = sorted(zip(chart["labels"], chart["values"]), key=lambda lv: lv[1], reverse=True)
            cats = ", ".join(f"{label}={_fmt(v)}" for label, v in top[:BAR_CATEGORIES])
            lines.append(f"{col}: top {min(BAR_CATEGORIES, len(top))} of {len(top)} categories: {cats}")
        else:
            lines.append(f"{col}: {chart.get('kind', 'unknown')} chart")
    return "\n".join(lines) or "No charts."


def _multi_chart_grouped(result: dict) -> str:
    lines = []
    for col, chart in (result.get("data") or {}).items():
        edges = chart["bin_edges"]
        peaks = [
            f"class {label}: peak bin {_peak_bin(counts, edges)}"
            for label, counts in chart["class_counts"].items()
            if any(counts)
        ]
        lines.append(f"{col}: " + "; ".join(peaks))
    return "\n".join(lines) or "No charts."


def _boxplots(result: dict) -> str:
    lines = []
    for col, values in (result.get("data") or {}).items():
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            lines.append(f"{col}: no non-null values")
            continue
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = q3 - q1
        outliers = int(np.sum((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr)))
        lines.append(f"{col}: median={_fmt(med)}, Q1={_fmt(q1)}, Q3={_fmt(q3)}, outliers={outliers}")
    return "\n".join(lines) or "No numeric columns."


def _null_matrix(result: dict) -> str:
    data = result.get("data") or {}
    lines = [f"Null % per column (sampled rows: {result.get('rows', 'unknown')}):"]
    for col, flags in data.items():
        pct = 100 * float(np.mean(flags)) if len(flags) else 0.0
        lines.append(f"{col}: {pct:.1f}%")
    return "\n".join(lines)


def _automl(result: dict) -> str:
    lines = [f"Task: {result.get('task', 'unknown')}", "Leaderboard:"]
    lines += [_row_line(r) for r in result.get("leaderboard") or []]
    lines.append(f"Top {TOP_FEATURES} feature importances:")
    lines += [_row_line(r) for r in (result.get("feature_importance") or [])[:TOP_FEATURES]]
    return "\n".join(lines)


def _text(result: dict) -> str:
    return str(result.get("data", ""))


def _other(name: str, result: dict) -> str:
    def size(v: Any) -> str:
        try:
            return f"{type(v).__name__}[{len(v)}]"
        except TypeError:
            return type(v).__name__
    keys = ", ".join(f"{k} ({size(v)})" for k, v in result.items())
    return f"{name}: result type {result.get('type')!r}; keys: {keys}"


_HELPERS: dict[str, Callable[[dict], str]] = {
    "table": _table,
    "heatmap": _heatmap,
    "multi_chart": _multi_chart,
    "multi_chart_grouped": _multi_chart_grouped,
    "altair_boxplots": _boxplots,
    "null_matrix": _null_matrix,
    "automl_results": _automl,
    "text": _text,
}


def summarize(name: str, result: Any) -> str:
    """Short LLM-facing text for a tool result, capped at MAX_SUMMARY_CHARS."""
    if isinstance(result, BaseException):
        text = f"{type(result).__name__}: {result}"
    elif not isinstance(result, dict):
        text = str(result)
    else:
        rtype = result.get("type")
        helper = _HELPERS.get(rtype) if isinstance(rtype, str) else None
        try:
            text = helper(result) if helper else _other(name, result)
        except Exception as e:  # malformed payload must not crash the tool wrapper
            text = f"{_other(name, result)} (summary failed: {type(e).__name__}: {e})"
        if result.get("note"):
            text = f"{result['note']}\n{text}"
    if len(text) > MAX_SUMMARY_CHARS:
        text = text[: MAX_SUMMARY_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    return text
