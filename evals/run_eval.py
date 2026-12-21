"""
Accuracy eval: asks the real agent (Groq) questions about a seeded 50,000-row
churn dataset and checks each answer against ground truth computed with DuckDB
on the full file. Two modes, same model and prompt:

  sql     - registered tools + pandas sandbox (on the sample) + run_sql (every row)
  sample  - registered tools + pandas sandbox only; the agent sees a 2,000-row sample

Spends API calls, so it is not part of pytest. Every LLM call is counted and the
run stops before --max-calls. Each answer is saved as soon as it arrives, so a
stopped run resumes where it left off, and --rescore re-scores saved answers
without any API call.

    python -m evals.run_eval                       # both modes, sql first
    python -m evals.run_eval --mode sql --max-calls 40
    python -m evals.run_eval --rescore             # free: score saved answers
    EDA_FAKE_LLM=1 python -m evals.run_eval --out <tmp.json>   # dry run, no API
"""
import argparse
import datetime
import json
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

import duckdb
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "llm_eval_results.json"
N_ROWS, SEED, SAMPLE_SIZE = 50_000, 42, 2_000
RECURSION_LIMIT = 8  # at most ~4 model calls per question
MODES = ("sql", "sample")

# (question, SQL returning one value on table t). The first three are answerable
# from the dataset profile alone (a control); the rest need filtering or grouping.
QUESTIONS = [
    ("How many rows are in the dataset?", "SELECT COUNT(*) FROM t"),
    ("What is the average monthly_spend?", "SELECT AVG(monthly_spend) FROM t"),
    ("What fraction of discount_code values are missing?", "SELECT AVG((discount_code IS NULL)::INT) FROM t"),
    ("What is the churn rate for customers on the free plan?", "SELECT AVG(churned) FROM t WHERE plan = 'free'"),
    ("What is the churn rate for customers with more than 3 support_tickets?",
     "SELECT AVG(churned) FROM t WHERE support_tickets > 3"),
    ("How many customers have more than 3 support_tickets?", "SELECT COUNT(*) FROM t WHERE support_tickets > 3"),
    ("Which plan has the highest average monthly_spend?",
     "SELECT plan FROM t GROUP BY plan ORDER BY AVG(monthly_spend) DESC LIMIT 1"),
    ("Which region has the highest churn rate?",
     "SELECT region FROM t GROUP BY region ORDER BY AVG(churned) DESC LIMIT 1"),
    ("How many enterprise customers are in the EU region?",
     "SELECT COUNT(*) FROM t WHERE plan = 'enterprise' AND region = 'EU'"),
    ("What is the median tenure_months of churned customers?", "SELECT MEDIAN(tenure_months) FROM t WHERE churned = 1"),
    ("What is the average satisfaction_score of customers who churned?",
     "SELECT AVG(satisfaction_score) FROM t WHERE churned = 1"),
    ("How many customers have a monthly_spend above 1000?", "SELECT COUNT(*) FROM t WHERE monthly_spend > 1000"),
    ("What is the churn rate among customers with satisfaction_score of 1?",
     "SELECT AVG(churned) FROM t WHERE satisfaction_score = 1"),
    ("Which country_code has the most customers?",
     "SELECT country_code FROM t GROUP BY country_code ORDER BY COUNT(*) DESC, country_code LIMIT 1"),
    ("What is the average tenure_months for customers on the pro plan?",
     "SELECT AVG(tenure_months) FROM t WHERE plan = 'pro'"),
    ("How many customers have at least one referral and churned?",
     "SELECT COUNT(*) FROM t WHERE referrals >= 1 AND churned = 1"),
    ("What is the total monthly_spend of customers in the APAC region?",
     "SELECT SUM(monthly_spend) FROM t WHERE region = 'APAC'"),
    ("What fraction of customers who signed up in 2024 have churned?",
     "SELECT AVG(churned) FROM t WHERE signup_date >= '2024-01-01'"),
]

REL_TOL = 0.005
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def score(answer: str, truth, question: str = "") -> bool:
    """Text truth: case-insensitive word match. Numeric truth: any number in the answer
    within REL_TOL of it (rates also match as a percentage). Numbers that only echo the
    question ("more than 3") don't count."""
    if isinstance(truth, str):
        return re.search(rf"\b{re.escape(truth)}\b", answer, re.IGNORECASE) is not None
    echoed = {n.replace(",", "") for n in NUMBER.findall(question)}
    nums = [float(m.replace(",", "")) for m in NUMBER.findall(answer)
            if m.replace(",", "").rstrip(".") and m.replace(",", "") not in echoed]
    targets = (float(truth), float(truth) * 100)
    return any(abs(n - t) <= max(REL_TOL * abs(t), 0.005) for n in nums for t in targets)


def dataset_path() -> Path:
    """The seeded eval dataset, generated once into the temp dir (not committed)."""
    path = Path(tempfile.gettempdir()) / f"eda_eval_churn_{N_ROWS}_{SEED}.csv"
    if not path.exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from make_sample_dataset import make_sample
        make_sample(n=N_ROWS, seed=SEED).to_csv(path, index=False)
    return path


def truth_for(sql: str, path: Path = None):
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_csv_auto('{(path or dataset_path()).as_posix()}')")
        return con.sql(sql).fetchone()[0]
    finally:
        con.close()


class CallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1

    def on_llm_start(self, *args, **kwargs):
        self.calls += 1


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": {m: {} for m in MODES}}


def _save(data: dict, path: Path):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def summarize(data: dict) -> dict:
    """Scores every saved answer (no API calls) and returns per-mode totals."""
    from src.agent.verifier import unsupported_numbers
    path = dataset_path()
    summary = {}
    for mode, runs in data["runs"].items():
        rows = [r for r in runs.values() if r.get("status") == "done"]
        for r in rows:
            r["correct"] = score(r["answer"], truth_for(r["sql"], path), r["question"])
            r["unsupported_numbers"] = unsupported_numbers(r["answer"], r["sources"])
        if not rows:
            continue
        wrong = [r for r in rows if not r["correct"]]
        summary[mode] = {
            "answered": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            "avg_llm_calls": round(sum(r["llm_calls"] for r in rows) / len(rows), 2),
            "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
            "wrong_answers_flagged_by_verifier": f"{sum(bool(r['unsupported_numbers']) for r in wrong)}/{len(wrong)}",
            "right_answers_flagged_by_verifier": f"{sum(bool(r['unsupported_numbers']) for r in rows if r['correct'])}"
                                                 f"/{len(rows) - len(wrong)}",
        }
    data["summary"] = summary
    return summary


def run(modes, max_calls: int, out: Path):
    from src.agent.graph import build_graph
    from src.agent.llm_router import get_llm
    from src.agent.tool_adapter import build_tools_for_session
    from src.config import CONFIG
    from src.ingestion.profiler import profile_dataset

    path = dataset_path()
    dco = profile_dataset(str(path), sample_size=SAMPLE_SIZE, sample_dir=tempfile.mkdtemp())
    counter = CallCounter()
    llm = get_llm("reasoning", callbacks=[counter])
    data = _load(out)
    data["config"] = {"model": CONFIG.llm.models["reasoning"], "rows": N_ROWS, "sample_size": SAMPLE_SIZE,
                      "seed": SEED, "recursion_limit": RECURSION_LIMIT}
    sources_base = [dco.to_prompt_context()]

    for mode in modes:
        tools = build_tools_for_session(dco, enable_sandbox=True, sql_path=str(path) if mode == "sql" else None)
        graph = build_graph(llm=llm, tools=tools, checkpointer=InMemorySaver())
        runs = data["runs"].setdefault(mode, {})
        for question, sql in QUESTIONS:
            if runs.get(question, {}).get("status") == "done":
                continue
            if counter.calls + RECURSION_LIMIT // 2 > max_calls:
                print(f"call budget reached ({counter.calls}/{max_calls}); rerun tomorrow to resume")
                return
            before, start = counter.calls, time.time()
            config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": RECURSION_LIMIT}
            try:
                out_state = graph.invoke({"messages": [HumanMessage(question)], "dco": dco}, config)
                msgs = out_state["messages"]
                record = {"status": "done", "answer": msgs[-1].text,
                          "tools_used": [m.name for m in msgs if isinstance(m, ToolMessage)],
                          "tool_calls": [{"name": tc["name"], "args": tc["args"]}
                                         for m in msgs for tc in (getattr(m, "tool_calls", None) or [])],
                          "sources": sources_base + [question] + [str(m.content) for m in msgs if isinstance(m, ToolMessage)]}
            except Exception as e:  # a rate limit is "not run" (retried next time), anything else a wrong answer
                limited = "429" in str(e) or "ratelimit" in type(e).__name__.lower() or "rate_limit" in str(e)
                record = {"status": "not_run" if limited else "done", "answer": f"ERROR {type(e).__name__}: {e}"[:500],
                          "tools_used": [], "sources": []}
                if limited:
                    print(f"rate limited: {e}"[:200])
                    return
            record.update(question=question, sql=sql, llm_calls=counter.calls - before,
                          seconds=round(time.time() - start, 1), date=datetime.date.today().isoformat())
            runs[question] = record
            _save(data, out)
            print(f"[{mode}] {counter.calls - before} calls  {question}\n      {record['answer'][:140]!r}")
    print(f"\nLLM calls this run: {counter.calls}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # answers contain non-cp1252 characters on Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=(*MODES, "both"), default="both")
    ap.add_argument("--max-calls", type=int, default=95)
    ap.add_argument("--rescore", action="store_true", help="score saved answers only; no API calls")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    if not args.rescore:
        run(MODES if args.mode == "both" else (args.mode,), args.max_calls, args.out)
    data = _load(args.out)
    summary = summarize(data)
    _save(data, args.out)
    for mode, runs in data["runs"].items():
        for r in runs.values():
            if r.get("status") == "done" and not r["correct"]:
                print(f"WRONG [{mode}] {r['question']}  truth={truth_for(r['sql'])!r}\n      {r['answer'][:200]!r}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
