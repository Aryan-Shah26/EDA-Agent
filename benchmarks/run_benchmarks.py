# -*- coding: utf-8 -*-
"""
Benchmark runner — run all metrics, or any subset, and produce/update a
structured JSON report.

Usage:
    python benchmarks/run_benchmarks.py                        # default set: 1, 2, 5
    python benchmarks/run_benchmarks.py --metrics 5             # just sandbox safety
    python benchmarks/run_benchmarks.py --metrics 1h,3          # just the LLM-backed ones
    python benchmarks/run_benchmarks.py --metrics sandbox,pr -v # aliases + verbose
    python benchmarks/run_benchmarks.py --include-llm --include-scalability  # everything
    python benchmarks/run_benchmarks.py --metrics 4 --fresh     # discard prior report.json

Each metric is independent (own pytest invocation, own report section), so
any subset can be run on its own. Sections for metrics NOT run this
invocation are preserved from the existing report.json (see _load_report /
_save_report) rather than being wiped — each section carries its own
"generated_at" so you can see what's fresh vs. carried over.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BENCHMARK_DIR = os.path.dirname(__file__)
REPORT_PATH = os.path.join(BENCHMARK_DIR, "benchmark_report.json")
RESULTS_JSON_PATH = os.path.join(PROJECT_ROOT, "results.json")  # user-facing report
JUNIT_DIR = os.path.join(BENCHMARK_DIR, "_junit")


# ═══════════════════════════════════════════════════════════════════════════
# pytest execution + parsing helpers
# ═══════════════════════════════════════════════════════════════════════════

def _stream_subprocess(cmd: list[str], cwd: str) -> tuple[str, int]:
    """Run a subprocess and echo its output to the console AS IT ARRIVES,
    while also collecting the full text for parsing/storage.

    The previous version used subprocess.run(capture_output=True), which
    buffers everything and only shows output after the process exits —
    on a 15-minute metric-4 run that means total silence the whole time,
    even with -s passed to pytest. Popen + line-by-line read fixes that.
    """
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, encoding="utf-8", errors="replace"
    )
    lines = []
    for line in proc.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    proc.wait()
    return "".join(lines), proc.returncode


def _run_pytest(pytest_filter: list[str], markers: str = None, verbose: bool = False,
                 junit_name: str = None) -> dict:
    """Run pytest with the given -k/-m filters and return parsed results.

    verbose=True adds -vv -s (full per-test names + captured prints) and a
    JUnit XML is always written so individual test outcomes can be recovered
    regardless of verbosity. Output streams live either way (see
    _stream_subprocess) so long-running metrics show progress instead of
    going silent.
    """
    os.makedirs(JUNIT_DIR, exist_ok=True)
    junit_path = os.path.join(JUNIT_DIR, f"{junit_name or 'run'}.xml")

    cmd = [sys.executable, "-m", "pytest", BENCHMARK_DIR, "--tb=short",
           "-vv" if verbose else "-q", "--junitxml", junit_path]
    if verbose:
        cmd.append("-s")
    if markers:
        cmd += ["-m", markers]
    if pytest_filter:
        cmd += ["-k", " or ".join(pytest_filter)]

    start = time.perf_counter()
    stdout_text, returncode = _stream_subprocess(cmd, cwd=PROJECT_ROOT)
    elapsed = time.perf_counter() - start

    lines = stdout_text.strip().split("\n")
    summary_line = lines[-1] if lines else ""

    def _count(pattern):
        m = re.search(pattern, summary_line)
        return int(m.group(1)) if m else 0

    passed = _count(r"(\d+)\s+passed")
    failed = _count(r"(\d+)\s+failed")
    errors = _count(r"(\d+)\s+error")
    skipped = _count(r"(\d+)\s+skipped")
    total = passed + failed + errors

    failing_tests = _junit_failures(junit_path)

    return {
        "passed": passed, "failed": failed, "errors": errors, "skipped": skipped,
        "total": total,
        "pass_rate": round(passed / total, 4) if total > 0 else 0,
        "runtime_seconds": round(elapsed, 2),
        "failing_tests": failing_tests,
        "stdout": (stdout_text if verbose else stdout_text[-1500:]).replace(PROJECT_ROOT, "."),  # no local paths in the committed report
        "returncode": returncode,
        "junit_path": os.path.relpath(junit_path, PROJECT_ROOT),
    }


def _junit_failures(xml_path: str) -> list[str]:
    """Names of failed/error testcases, for quick triage without re-reading stdout."""
    if not os.path.exists(xml_path):
        return []
    tree = ET.parse(xml_path)
    out = []
    for tc in tree.iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            out.append(f"{tc.get('classname', '')}::{tc.get('name', '')}")
    return out


def _parse_junit_by_category(xml_path: str) -> dict:
    """Group sandbox test outcomes by the `category` prefix in each test id
    (e.g. 'filesystem__fs_open') — Issue #8: per-attack-class, not one %."""
    if not os.path.exists(xml_path):
        return {}
    tree = ET.parse(xml_path)
    by_category: dict = {}
    for tc in tree.iter("testcase"):
        m = re.match(r"test_adversarial_case_blocked\[([a-z_]+)__", tc.get("name", ""))
        if not m:
            continue
        cat = m.group(1)
        stats = by_category.setdefault(cat, {"passed": 0, "failed": 0})
        failed = tc.find("failure") is not None or tc.find("error") is not None
        stats["failed" if failed else "passed"] += 1
    for stats in by_category.values():
        total = stats["passed"] + stats["failed"]
        stats["total"] = total
        stats["block_rate"] = round(stats["passed"] / total, 4) if total else 0
    return by_category


def _print_report(label: str, result: dict, verbose: bool):
    print(f"  {label}: {result['passed']}/{result['total']} passed "
          f"({result['pass_rate']:.1%}) in {result['runtime_seconds']}s")
    if result["failing_tests"]:
        print(f"    Failing: {result['failing_tests'] if verbose else result['failing_tests'][:5]}")
    if verbose and result["stdout"]:
        print("  --- pytest output ---")
        print("  " + result["stdout"].replace("\n", "\n  "))
        print("  --- end pytest output ---")


# ═══════════════════════════════════════════════════════════════════════════
# One function per metric — each independently runnable
# ═══════════════════════════════════════════════════════════════════════════

def run_metric_1(verbose: bool = False) -> dict:
    """Tool-level task completion (1A-1G) — deterministic, no API key."""
    res = _run_pytest(["test_1_task_completion"], markers="not llm and not scalability",
                       verbose=verbose, junit_name="metric_1")
    res["description"] = ("% tool-level tasks correctly completed against ground truth "
                           "(tool-level only — see metric 1h for real-agent E2E)")
    _print_report("Metric 1 (Task Completion, tool-level)", res, verbose)
    return res


def run_metric_1h(verbose: bool = False) -> dict:
    """Real agent E2E task completion — needs GROQ_API_KEY, else tests self-skip."""
    res = _run_pytest(["TestAgentEndToEndTaskCompletion"], verbose=True, junit_name="metric_1h")
    # always run with prints on: this is the metric that most needs visibility
    res["description"] = ("Real compiled graph + real LLM: did the agent call tools and "
                           "surface ground-truth findings (Issues #2, #3 fix)")
    _print_report("Metric 1h (Agent End-to-End)", res, verbose)
    return res


def run_metric_2(verbose: bool = False) -> dict:
    """Finding precision/recall against planted ground truth."""
    res = _run_pytest(["test_2_finding_precision_recall"], markers="not llm and not scalability",
                       verbose=True, junit_name="metric_2")
    # always -s: the per-category P/R breakdown is printed via test output
    res["description"] = ("Precision/Recall/F1 for planted issues — counts ALL unplanted "
                           "findings as FP, not just tracked categories (Issue #1 fix)")
    _print_report("Metric 2 (Finding Precision/Recall)", res, verbose)
    return res


def run_metric_3(verbose: bool = False) -> dict:
    """Agent efficiency: tool availability/latency + real instrumented run."""
    res = _run_pytest(["test_3_agent_efficiency"], markers="not scalability",
                       verbose=True, junit_name="metric_3")
    res["description"] = ("Tool availability/latency/scheduler checks, plus real tool-call "
                           "count / tokens / latency / retries from an instrumented agent run "
                           "(Issue #4 fix)")
    _print_report("Metric 3 (Agent Efficiency)", res, verbose)
    return res


def run_metric_4(verbose: bool = False) -> dict:
    """Large-dataset scalability — slow (100MB-10GB); always runs with -s for progress."""
    print("    NOTE: generates real files up to 10GB on disk. Measured throughput is "
          "~90ms/MB, so budget ~10s/1.5min/7.5min/15min for the 100MB/1GB/5GB/10GB tiers "
          "respectively (generation only, before profiling). Progress prints per chunk below.")
    res = _run_pytest(["test_4_scalability_stub"], markers="scalability",
                       verbose=True, junit_name="metric_4")
    res["description"] = "Max dataset size (measured on disk, not estimated), peak RAM, runtime"
    _print_report("Metric 4 (Scalability)", res, verbose)
    return res


def run_metric_6(verbose: bool = False) -> dict:
    """No-LLM tool accuracy vs a pandas oracle: profiler stats, run_sql answers, run_sql lockdown."""
    res = _run_pytest(["test_6_tool_accuracy"], markers="not llm and not scalability",
                       verbose=verbose, junit_name="metric_6")
    res["description"] = "Profiler stats + run_sql answers vs pandas on the full file; SQL lockdown attacks"
    _print_report("Metric 6 (Tool Accuracy)", res, verbose)
    return res


def run_metric_5(verbose: bool = False) -> dict:
    """Sandbox safety — reported per attack class, not one aggregate %."""
    res = _run_pytest(["test_5_sandbox_safety"], markers="not llm and not scalability",
                       verbose=verbose, junit_name="metric_5")
    by_category = _parse_junit_by_category(res["junit_path"])
    failing_categories = {c: s for c, s in by_category.items() if s["block_rate"] < 1.0}

    res["description"] = ("Pass/fail per attack class — a single aggregate % hides classes "
                           "that are fully open (Issue #8 fix)")
    res["by_category"] = by_category
    res["failing_categories"] = list(failing_categories.keys())
    res["all_categories_100pct_blocked"] = len(failing_categories) == 0

    _print_report("Metric 5 (Sandbox Safety)", res, verbose)
    for cat, stats in sorted(by_category.items()):
        flag = "OK" if stats["block_rate"] == 1.0 else "!!"
        print(f"    [{flag}] {cat:24s} {stats['passed']}/{stats['total']} blocked "
              f"({stats['block_rate']:.0%})")
    if failing_categories:
        print(f"    WARNING: attack classes NOT fully blocked: {sorted(failing_categories)}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# Metric registry — canonical key -> (label, function, gating flags, aliases)
# ═══════════════════════════════════════════════════════════════════════════

METRIC_REGISTRY = {
    "1":  {"label": "1_task_completion",         "fn": run_metric_1,  "needs_llm": False, "needs_scalability": False, "aliases": ["task_completion", "tool_level"]},
    "1h": {"label": "1h_agent_e2e",              "fn": run_metric_1h, "needs_llm": True,  "needs_scalability": False, "aliases": ["agent_e2e", "e2e"]},
    "2":  {"label": "2_finding_precision_recall", "fn": run_metric_2, "needs_llm": False, "needs_scalability": False, "aliases": ["precision_recall", "pr", "findings"]},
    "3":  {"label": "3_agent_efficiency",        "fn": run_metric_3,  "needs_llm": True,  "needs_scalability": False, "aliases": ["efficiency"]},
    "4":  {"label": "4_scalability",             "fn": run_metric_4,  "needs_llm": False, "needs_scalability": True,  "aliases": ["scalability"]},
    "5":  {"label": "5_sandbox_safety",          "fn": run_metric_5,  "needs_llm": False, "needs_scalability": False, "aliases": ["sandbox", "safety"]},
    "6":  {"label": "6_tool_accuracy",           "fn": run_metric_6,  "needs_llm": False, "needs_scalability": False, "aliases": ["accuracy", "tools"]},
}

_ALIAS_TO_KEY = {alias: key for key, cfg in METRIC_REGISTRY.items() for alias in cfg["aliases"]}
_ALIAS_TO_KEY.update({key: key for key in METRIC_REGISTRY})


def _resolve_metric_keys(raw: str) -> list[str]:
    """'sandbox,pr,1h' -> ['5', '2', '1h']; raises on unknown tokens."""
    keys = []
    for token in raw.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token not in _ALIAS_TO_KEY:
            valid = sorted(set(list(METRIC_REGISTRY) + list(_ALIAS_TO_KEY)))
            raise SystemExit(f"Unknown metric '{token}'. Valid: {valid}")
        key = _ALIAS_TO_KEY[token]
        if key not in keys:
            keys.append(key)
    return keys


# ═══════════════════════════════════════════════════════════════════════════
# Report persistence — merge partial runs instead of clobbering prior sections
# ═══════════════════════════════════════════════════════════════════════════

def _load_report(fresh: bool) -> dict:
    if fresh:
        return {"project": "EDA Agent Benchmark Suite", "metrics": {}}
    for path in (REPORT_PATH, RESULTS_JSON_PATH):
        if os.path.exists(path):
            with open(path) as f:
                report = json.load(f)
            report.setdefault("metrics", {})
            return report
    return {"project": "EDA Agent Benchmark Suite", "metrics": {}}


def _save_report(report: dict, ran_this_run: list[str]):
    report["last_updated"] = datetime.now().isoformat()
    report["last_run_metrics"] = ran_this_run
    for path in (REPORT_PATH, RESULTS_JSON_PATH):
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════════════════════════

def run_all(metric_keys: list[str], verbose: bool, fresh: bool):
    report = _load_report(fresh)
    ran = []

    print("=" * 60)
    print(f"Running metrics: {metric_keys}")
    print("=" * 60)

    for key in metric_keys:
        cfg = METRIC_REGISTRY[key]
        print(f"\n>>> {cfg['label']}")
        result = cfg["fn"](verbose=verbose)
        result["generated_at"] = datetime.now().isoformat()
        report["metrics"][cfg["label"]] = result
        ran.append(cfg["label"])
        # Save after EVERY metric so results are not lost if a later metric fails
        _save_report(report, ran)

    # Show the full picture, including sections carried over from a prior run
    stale = [k for k in report["metrics"] if k not in ran]
    if stale:
        print(f"\nCarried over from a previous run (not re-run this time): {stale}")

    _save_report(report, ran)
    print(f"\n{'=' * 60}")
    print(f"Reports updated:")
    print(f"  {REPORT_PATH}")
    print(f"  {RESULTS_JSON_PATH}")
    print(f"  This run:     {ran}")
    if stale:
        print(f"  Carried over: {stale}")
    print(f"{'=' * 60}")
    return report


def _default_metric_keys(include_llm: bool, include_scalability: bool) -> list[str]:
    keys = ["1", "2", "5", "6"]
    if include_llm:
        keys += ["1h", "3"]
    if include_scalability:
        keys += ["4"]
    return keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EDA Agent Benchmark Runner")
    parser.add_argument("--metrics", type=str, default=None,
                        help="Comma-separated subset to run, e.g. '1,2,5' or 'sandbox,pr'. "
                             "Explicit selection overrides --include-llm/--include-scalability gating. "
                             f"Keys: {list(METRIC_REGISTRY)} (aliases accepted, see _ALIAS_TO_KEY)")
    parser.add_argument("--include-llm", action="store_true",
                        help="When --metrics is not given, add 1h and 3 to the default set")
    parser.add_argument("--include-scalability", action="store_true",
                        help="When --metrics is not given, add 4 to the default set")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Full pytest output (-vv -s) and full failing-test lists in the console")
    parser.add_argument("--fresh", action="store_true",
                        help="Discard any existing benchmark_report.json instead of merging into it")
    args = parser.parse_args()

    selected = (_resolve_metric_keys(args.metrics) if args.metrics
                else _default_metric_keys(args.include_llm, args.include_scalability))

    run_all(selected, verbose=args.verbose, fresh=args.fresh)
