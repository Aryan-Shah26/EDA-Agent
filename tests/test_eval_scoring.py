import pytest

from evals.run_eval import QUESTIONS, score, truth_for


@pytest.mark.parametrize("answer,truth,ok", [
    ("The churn rate is 8.34%", 0.0834, True),
    ("About 0.0834 of customers churn", 0.0834, True),
    ("There are 5,000 rows", 5000, True),
    ("There are 4,000 rows", 5000, False),
    ("The EU region has the most", "EU", True),
    ("The ANZ region has the most", "EU", False),
    ("EUROPE leads", "EU", False),
])
def test_score(answer, truth, ok):
    assert score(answer, truth) is ok


def test_numbers_echoed_from_the_question_do_not_score():
    q = "How many customers have more than 3 support_tickets?"
    assert score("Customers with more than 3 tickets: unknown", 3, q) is False
    assert score("3 customers have more than 3 tickets", 3, q) is False  # shortcut: an echoed number that is also the truth can't score


def test_every_question_has_a_ground_truth():
    for _, sql in QUESTIONS:
        assert truth_for(sql) is not None
    assert len({q for q, _ in QUESTIONS}) == len(QUESTIONS)
