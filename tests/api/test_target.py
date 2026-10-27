"""Target candidate listing and confirmation (problem type, health audit, class counts)."""
import json

from tests.api.test_dataset import upload


def put_target(client, sid, column):
    return client.put(f"/api/sessions/{sid}/target", json={"column": column})


def test_candidates_listed_after_upload(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = client.get(f"/api/sessions/{sid}/target/candidates")
    assert r.status_code == 200
    candidates = r.json()
    assert candidates and set(candidates[0]) == {"column", "score", "reasons"}


def test_candidates_and_confirm_without_dataset_are_404(client, sid):
    r = client.get(f"/api/sessions/{sid}/target/candidates")
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}
    r = put_target(client, sid, "is_fraud")
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}


def test_confirm_binary_target_reports_counts_and_sparsity(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = put_target(client, sid, "is_fraud")
    assert r.status_code == 200
    body = r.json()
    assert body["column"] == "is_fraud"
    assert body["problem_type"] == "binary_classification"
    assert body["class_counts"] == {"0": 96, "1": 4}
    assert "sparse_target" in {f["code"] for f in body["health"]["flags"]}


def test_confirm_boolean_target_serialises_to_valid_json(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = put_target(client, sid, "target")
    assert r.status_code == 200
    body = json.loads(r.text)  # strict parse of the raw body
    assert body["class_counts"] == {"True": 50, "False": 50}


def test_confirm_regression_target_has_no_class_counts(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    body = put_target(client, sid, "salary").json()
    assert body["problem_type"] == "regression"
    assert body["class_counts"] is None
    assert body["health"]["column"] == "salary"


def test_unknown_column_is_422(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = put_target(client, sid, "nope")
    assert r.status_code == 422 and r.json() == {"error": "Unknown column: nope"}


def test_confirmation_is_reflected_in_dataset_profile(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    put_target(client, sid, "is_fraud")
    target = client.get(f"/api/sessions/{sid}/dataset").json()["target"]
    assert target["column"] == "is_fraud"
    assert target["confirmed_by_user"] is True
    assert target["health"]["column"] == "is_fraud"
