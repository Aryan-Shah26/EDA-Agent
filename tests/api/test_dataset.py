"""Dataset upload / sample / profile endpoints and the optimization-hint heuristic."""
import io

import pandas as pd

from api.profile import optimization_hint
from src.config import CONFIG
from src.ingestion.data_context import ColumnProfile


def upload(client, sid, path, name=None):
    with open(path, "rb") as f:
        return client.post(f"/api/sessions/{sid}/dataset",
                           files={"file": (name or "data.csv", f, "text/csv")})


def test_upload_returns_profile(client, sid, sample_csv):
    r = upload(client, sid, sample_csv, "sample.csv")
    assert r.status_code == 200
    body = r.json()
    assert body["source_name"] == "sample.csv"
    assert body["n_rows"] == 100 and body["n_cols"] == 7
    assert len(body["preview"]) == 10
    assert set(body["preview"][0]) == {"id", "age", "salary", "category", "country", "is_fraud", "target"}
    assert body["target"]["candidates"][0]["column"]
    assert body["optimization_hints"]["age"] == "Downcast to uint8"
    assert body["optimization_hints"]["category"] == "-"
    cols = {c["name"]: c for c in body["columns"]}
    assert cols["age"]["dtype"] == "BIGINT" and "description" in cols["age"]
    assert any(f["code"] == "constant_column" for f in body["flags"]) is False


def test_get_dataset_matches_upload(client, sid, sample_csv):
    posted = upload(client, sid, sample_csv).json()
    assert client.get(f"/api/sessions/{sid}/dataset").json() == posted


def test_get_before_upload_is_404(client, sid):
    r = client.get(f"/api/sessions/{sid}/dataset")
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}


def test_unsupported_extension_is_422(client, sid):
    r = client.post(f"/api/sessions/{sid}/dataset",
                    files={"file": ("book.xlsx", io.BytesIO(b"PK"), "application/octet-stream")})
    assert r.status_code == 422
    assert ".xlsx" in r.json()["error"]


def test_unsupported_extension_keeps_existing_dataset(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    client.post(f"/api/sessions/{sid}/dataset",
                files={"file": ("book.xlsx", io.BytesIO(b"PK"), "application/octet-stream")})
    assert client.get(f"/api/sessions/{sid}/dataset").status_code == 200


def test_upload_over_limit_is_413(client, sid, sample_csv, monkeypatch):
    monkeypatch.setattr(CONFIG.api, "max_upload_mb", 0)
    r = upload(client, sid, sample_csv)
    assert r.status_code == 413
    assert "error" in r.json()
    assert client.get(f"/api/sessions/{sid}/dataset").status_code == 404


def test_second_upload_resets_session_state(client, sid, sample_csv):
    store = client.app.state.store
    session = store.get(sid)
    upload(client, sid, sample_csv)
    first_thread, first_gen = session.thread_id, session.generation
    session.results["describe_dataset"] = {"type": "x"}

    assert upload(client, sid, sample_csv).status_code == 200
    assert session.results == {}
    assert session.thread_id != first_thread
    assert session.generation > first_gen
    assert session.dco is not None and session.dataset_path


def test_sample_dataset(client, sid):
    r = client.post(f"/api/sessions/{sid}/dataset/sample")
    assert r.status_code == 200
    body = r.json()
    assert body["source_name"].endswith("churn.csv")
    assert body["n_rows"] == 5000
    assert len(body["preview"]) == 10
    assert any(f["code"] == "constant_column" and f["column"] == "staff_account" for f in body["flags"])
    assert body["target"]["candidates"][0]["column"] == "churned"


def test_header_with_quote_is_422_not_500(client, sid, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text('a"b,c\n1,2\n3,4\n')
    r = upload(client, sid, bad)
    assert r.status_code == 422
    assert r.json()["error"].startswith("Couldn't read this file")


def test_filename_with_apostrophe_is_kept_as_source_name(client, sid, sample_csv):
    r = upload(client, sid, sample_csv, "Bob's data.csv")
    assert r.status_code == 200
    assert r.json()["source_name"] == "Bob's data.csv"


def test_filename_with_quote_is_not_a_server_error(client, sid, sample_csv):
    r = upload(client, sid, sample_csv, 'a"b.csv')
    assert r.status_code == 200
    assert r.json()["source_name"].endswith(".csv")  # the test client percent-encodes the quote


def test_unknown_route_uses_error_envelope(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and "error" in r.json()


def test_unknown_session_upload_is_404(client, sample_csv):
    assert upload(client, "missing", sample_csv).status_code == 404


def _prof(dtype, lo=None, hi=None):
    return ColumnProfile(name="c", dtype=dtype, min_val=lo, max_val=hi)


def test_optimization_hint_numeric_downcasts():
    assert optimization_hint(_prof("BIGINT", 0, 200), None) == "Downcast to uint8"
    assert optimization_hint(_prof("BIGINT", -5, 100), None) == "Downcast to int8"
    assert optimization_hint(_prof("INTEGER", 0, 60000), None) == "Downcast to uint16"
    assert optimization_hint(_prof("BIGINT", -1, 2**31 - 1), None) == "Downcast to int32"
    assert optimization_hint(_prof("BIGINT", -1, 2**40), None) == "-"
    assert optimization_hint(_prof("DOUBLE", -1.5, 1000.0), None) == "Downcast to float16"
    assert optimization_hint(_prof("DOUBLE", -1.0, 1e10), None) == "Downcast to float32"


def test_optimization_hint_datetime_strings():
    dates = pd.Series(["2021-01-01", "2021-02-03", None])
    assert optimization_hint(_prof("VARCHAR"), dates) == "Convert to Datetime"
    assert optimization_hint(_prof("VARCHAR"), pd.Series(["alpha", "beta"])) == "-"
    assert optimization_hint(_prof("VARCHAR"), pd.Series(["12", "34"])) == "-"
    assert optimization_hint(_prof("VARCHAR"), None) == "-"


def test_json_with_list_field_profiles_and_refetches(client, sid, tmp_path):
    """Array columns reach the preview as numpy arrays; the response must still encode."""
    path = tmp_path / "rows.json"
    path.write_text('[{"id": 1, "tags": ["a", "b"]}, {"id": 2, "tags": ["c"]}]', encoding="utf-8")
    r = upload(client, sid, str(path), "rows.json")
    assert r.status_code == 200
    assert sorted(map(tuple, (row["tags"] for row in r.json()["preview"]))) == [("a", "b"), ("c",)]
    assert client.get(f"/api/sessions/{sid}/dataset").status_code == 200


def test_parquet_with_binary_column_profiles(client, sid, tmp_path):
    path = tmp_path / "blobs.parquet"
    pd.DataFrame({"id": [1, 2], "blob": [b"\xff\xfe\x00", b"ok"]}).to_parquet(path)
    r = upload(client, sid, str(path), "blobs.parquet")
    assert r.status_code == 200
    assert isinstance(r.json()["preview"][0]["blob"], str)
    assert client.get(f"/api/sessions/{sid}/dataset").status_code == 200
