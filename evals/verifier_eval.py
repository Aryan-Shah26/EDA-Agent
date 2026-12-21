"""
LLM-free eval of src/agent/verifier.py: builds labelled answers from real tool
results on the sample dataset, then measures how many invented numbers the
verifier catches and how many faithful answers it wrongly flags.

    python -m evals.verifier_eval
"""
import json
import random
from pathlib import Path

from src.agent.verifier import unsupported_numbers
from src.tools.sql_tool import run_sql

DATASET = str(Path(__file__).resolve().parent.parent / "api" / "sample_data" / "churn.csv")

# (sql returning one row with column v, how an analyst would phrase it)
FACTS = [
    ("SELECT AVG(churned) AS v FROM t", "The overall churn rate is {}."),
    ("SELECT AVG(monthly_spend) AS v FROM t", "Average monthly spend is ${}."),
    ("SELECT MEDIAN(tenure_months) AS v FROM t", "Median tenure is {} months."),
    ("SELECT COUNT(*) AS v FROM t WHERE support_tickets > 3", "{} customers filed more than 3 support tickets."),
    ("SELECT AVG(churned) AS v FROM t WHERE plan = 'free'", "Free-plan churn is {}."),
    ("SELECT AVG((discount_code IS NULL)::INT) AS v FROM t", "{} of discount codes are missing."),
    ("SELECT MAX(monthly_spend) AS v FROM t", "The largest monthly spend is {}."),
    ("SELECT STDDEV(monthly_spend) AS v FROM t", "Spend has a standard deviation of {}."),
    ("SELECT COUNT(*) AS v FROM t WHERE plan = 'enterprise'", "There are {} enterprise customers."),
    ("SELECT AVG(satisfaction_score) AS v FROM t WHERE churned = 1", "Churned customers average a satisfaction of {}."),
    ("SELECT CORR(support_tickets, churned) AS v FROM t", "Tickets and churn correlate at r = {}."),
    ("SELECT AVG(last_login_days) AS v FROM t", "On average, customers last logged in {} days ago."),
]


def _is_rate(v: float) -> bool:
    return 0 < abs(v) < 1


def faithful_forms(v: float) -> list[str]:
    """Ways a correct answer writes v: rounded, percent, thousands separators."""
    if float(v).is_integer():
        return [str(int(v)), f"{int(v):,}"]
    forms = [f"{v:.2f}", f"{v:.3f}", f"{v:.1f}"]
    if _is_rate(v):
        forms += [f"{v * 100:.1f}%", f"{v * 100:.2f}%"]
    return forms


def invented_forms(v: float, rng: random.Random) -> list[str]:
    """Plausible wrong values: off by 3-40%, written the same way a faithful one would be."""
    out = []
    for _ in range(3):
        wrong = v * (1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.4))
        if float(v).is_integer():
            wrong = round(wrong)
            if abs(wrong) <= 10 or wrong == v:
                continue  # small counts are exempt by design; not a fair miss
            out.append(f"{wrong:,}")
        elif _is_rate(v):
            out.append(f"{wrong * 100:.1f}%")
        else:
            out.append(f"{wrong:.2f}")
    return out


def build_cases(seed: int = 7):
    rng = random.Random(seed)
    cases = []  # (answer, sources, should_flag)
    for sql, template in FACTS:
        res = run_sql(sql, DATASET)
        v = res["data"][0]["v"]
        sources = [json.dumps(res["data"], default=str)]
        question = template  # the question text is a source too (its "3" is not invented)
        for form in faithful_forms(v):
            cases.append((template.format(form), sources + [question], False))
        for form in invented_forms(v, rng):
            cases.append((template.format(form), sources + [question], True))
    return cases


def build_hard_cases(seed: int = 11):
    """Known weak spots: faithful answers that derive a new number from tool values
    (the verifier does no arithmetic, so these are expected false alarms), and
    invented numbers only 0.5-3% off the truth."""
    rng = random.Random(seed)
    rates = run_sql("SELECT plan, AVG(churned) AS v FROM t GROUP BY plan ORDER BY plan", DATASET)["data"]
    src = [json.dumps(rates, default=str)]
    (p1, r1), (p2, r2) = [(r["plan"], r["v"]) for r in rates[:2]]
    cases = [
        (f"{p1} churns at {r1 * 100:.1f}% and {p2} at {r2 * 100:.1f}%.", src, False),
        (f"{p1} churn is {abs(r1 - r2) * 100:.1f} percentage points away from {p2}.", src, False),
        (f"{p1} customers churn {r1 / r2:.2f}x as often as {p2}.", src, False),
    ]
    for sql, template in FACTS:
        res = run_sql(sql, DATASET)
        v = res["data"][0]["v"]
        if float(v).is_integer() or v == 0:
            continue
        wrong = v * (1 + rng.choice([-1, 1]) * rng.uniform(0.005, 0.03))
        form = f"{wrong * 100:.2f}%" if _is_rate(v) else f"{wrong:.2f}"
        cases.append((template.format(form), [json.dumps(res["data"], default=str), template], True))
    return cases


def evaluate(cases) -> dict:
    tp = sum(1 for a, s, bad in cases if bad and unsupported_numbers(a, s))
    fp = sum(1 for a, s, bad in cases if not bad and unsupported_numbers(a, s))
    n_bad = sum(1 for *_, bad in cases if bad)
    n_good = len(cases) - n_bad
    return {"invented": n_bad, "caught": tp, "catch_rate": tp / n_bad,
            "faithful": n_good, "false_alarms": fp, "false_alarm_rate": fp / n_good}


if __name__ == "__main__":
    cases, hard = build_cases(), build_hard_cases()
    print("standard:", json.dumps(evaluate(cases)))
    print("hard:    ", json.dumps(evaluate(hard)))
    for a, s, bad in cases + hard:
        got = unsupported_numbers(a, s)
        if bool(got) != bad:
            print(("MISSED " if bad else "FALSE ALARM ") + a, got)
