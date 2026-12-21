from evals.verifier_eval import build_cases, evaluate
from src.agent.verifier import unsupported_numbers


def test_rounded_percent_and_thousands_forms_are_supported():
    sources = ['[{"v": 0.08234}]', '{"rows": 5000}', '{"v": 73.4112}']
    assert unsupported_numbers("Churn is 8.2% (0.08) over 5,000 rows; spend 73.41.", sources) == []


def test_invented_number_is_flagged():
    assert unsupported_numbers("Churn is 9.1%.", ['[{"v": 0.08234}]']) == ["9.1"]


def test_precision_decides_support():
    # 0.08234 -> 8.23%, so 8.25% is wrong even though 8.2% is right
    assert unsupported_numbers("Churn is 8.25%.", ['0.08234']) == ["8.25"]


def test_identifiers_list_markers_and_small_counts_are_ignored():
    answer = "1. Region C06 and col_179 lead.\n2. The top 3 plans differ."
    assert unsupported_numbers(answer, []) == []


def test_question_numbers_count_as_sources():
    assert unsupported_numbers("412 customers have more than 30 tickets.", ["412", "more than 30 tickets?"]) == []


def test_labelled_set_rates():
    r = evaluate(build_cases())
    assert r["catch_rate"] >= 0.95 and r["false_alarm_rate"] <= 0.05, r


def test_numbers_followed_by_commas_are_read():
    # real run_sql summary format; "715," used to be swallowed with its comma and dropped
    src = ["churned_count=715, total=3215, churn_rate=0.2224"]
    assert unsupported_numbers("715 of 3,215 customers churned (22.24%).", src) == []
