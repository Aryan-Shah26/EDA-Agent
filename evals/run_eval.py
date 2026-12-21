"""
Accuracy eval: asks the real agent (Groq) questions about the sample churn
dataset and checks each answer against ground truth computed with DuckDB
on the full file. Not part of pytest (it spends tokens).

    python -m evals.run_eval            # all questions
    python -m evals.run_eval --only 3   # one question (1-based)
"""
import argparse
import re
import sys
import tempfile
import uuid
from pathlib import Path

import duckdb
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

DATASET = Path(__file__).resolve().parent.parent / "api" / "sample_data" / "churn.csv"

# (question, SQL returning one value on table t)
QUESTIONS = [
    ("How many rows are in the dataset?", "SELECT COUNT(*) FROM t"),
    ("What is the overall churn rate?", "SELECT AVG(churned) FROM t"),
    ("What is the average monthly_spend?", "SELECT AVG(monthly_spend) FROM t"),
    ("How many distinct regions are there?", "SELECT COUNT(DISTINCT region) FROM t"),
    ("Which plan has the highest average monthly_spend?",
     "SELECT plan FROM t GROUP BY plan ORDER BY AVG(monthly_spend) DESC LIMIT 1"),
    ("Which region has the most customers?",
     "SELECT region FROM t GROUP BY region ORDER BY COUNT(*) DESC LIMIT 1"),
    ("How many customers have more than 3 support_tickets?", "SELECT COUNT(*) FROM t WHERE support_tickets > 3"),
    ("What is the churn rate for customers on the free plan?", "SELECT AVG(churned) FROM t WHERE plan = 'free'"),
    ("What fraction of discount_code values are missing?", "SELECT AVG((discount_code IS NULL)::INT) FROM t"),
    ("What is the median tenure_months?", "SELECT MEDIAN(tenure_months) FROM t"),
]

REL_TOL = 0.005


def score(answer: str, truth) -> bool:
    """Text truth: case-insensitive substring. Numeric truth: any number in the answer
    within REL_TOL of it (rates also match as a percentage)."""
    if isinstance(truth, str):
        return truth.lower() in answer.lower()
    nums = [float(m.replace(",", "")) for m in re.findall(r"-?\d[\d,]*\.?\d*", answer)]
    targets = (float(truth), float(truth) * 100)
    return any(abs(n - t) <= max(REL_TOL * abs(t), 0.005) for n in nums for t in targets)


def truth_for(sql: str):
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW t AS SELECT * FROM read_csv_auto('{DATASET.as_posix()}')")
        return con.sql(sql).fetchone()[0]
    finally:
        con.close()


def main() -> int:
    from src.agent.graph import build_graph
    from src.agent.llm_router import get_llm
    from src.agent.tool_adapter import build_tools_for_session
    from src.ingestion.profiler import profile_dataset

    sys.stdout.reconfigure(encoding="utf-8")  # answers contain non-cp1252 characters on Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, help="run just question N (1-based)")
    args = ap.parse_args()

    dco = profile_dataset(str(DATASET), sample_dir=tempfile.mkdtemp())
    fast = get_llm("fast")
    tools = build_tools_for_session(dco, llm_fn=lambda p: fast.invoke(p).content, sql_path=str(DATASET))
    graph = build_graph(llm=get_llm("reasoning"), tools=tools, checkpointer=InMemorySaver())

    picked = [QUESTIONS[args.only - 1]] if args.only else QUESTIONS
    passed = 0
    for i, (question, sql) in enumerate(picked, 1):
        truth = truth_for(sql)
        config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 20}
        try:
            out = graph.invoke({"messages": [HumanMessage(question)], "dco": dco}, config)
            answer = out["messages"][-1].text
        except Exception as e:  # one bad question must not stop the run
            answer = f"ERROR {type(e).__name__}: {e}"
        ok = score(answer, truth)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      truth={truth!r}  answer={answer[:160]!r}")
    print(f"\n{passed}/{len(picked)} correct")
    return 0 if passed == len(picked) else 1


if __name__ == "__main__":
    sys.exit(main())
