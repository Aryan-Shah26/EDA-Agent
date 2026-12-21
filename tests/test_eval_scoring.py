import pytest

from evals.run_eval import QUESTIONS, score, truth_for


@pytest.mark.parametrize("answer,truth,ok", [
    ("The churn rate is 8.34%", 0.0834, True),
    ("About 0.0834 of customers churn", 0.0834, True),
    ("There are 5,000 rows", 5000, True),
    ("There are 4,000 rows", 5000, False),
    ("The EU region has the most", "EU", True),
    ("The ANZ region has the most", "EU", False),
])
def test_score(answer, truth, ok):
    assert score(answer, truth) is ok


def test_every_question_has_a_ground_truth():
    for _, sql in QUESTIONS:
        assert truth_for(sql) is not None
