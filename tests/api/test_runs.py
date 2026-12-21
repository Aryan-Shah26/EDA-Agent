"""Process listing, streaming runs (SSE) and cached results."""
import numpy as np
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import src.bootstrap  # noqa: F401  (populates REGISTRY)
from api.main import create_app
from api.sessions import SessionStore
from src.tools.registry import REGISTRY
from tests.api.conftest import parse_sse
from tests.api.test_dataset import upload


def run(client, sid, processes):
    with client.stream("POST", f"/api/sessions/{sid}/runs", json={"processes": processes}) as r:
        assert r.status_code == 200
        return parse_sse(r)


def test_run_streams_results_then_done_and_caches(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    events = run(client, sid, ["missingness_report", "correlation_matrix"])
    names = {data["name"] for ev, data in events if ev == "process_result"}
    assert names == {"missingness_report", "correlation_matrix"}
    assert all("duration_ms" in d and "result" in d for ev, d in events if ev == "process_result")
    assert events[-1] == ("done", {})
    cached = client.get(f"/api/sessions/{sid}/results").json()
    assert set(cached) == {"missingness_report", "correlation_matrix"}


def test_failing_process_is_isolated(client, sid, sample_csv, monkeypatch):
    upload(client, sid, sample_csv)

    def boom(**_):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(REGISTRY.get("correlation_matrix"), "fn", boom)
    events = run(client, sid, ["missingness_report", "correlation_matrix"])
    assert ("process_error", {"name": "correlation_matrix", "message": "kaboom"}) in events
    assert any(ev == "process_result" and d["name"] == "missingness_report" for ev, d in events)
    assert events[-1] == ("done", {})
    assert set(client.get(f"/api/sessions/{sid}/results").json()) == {"missingness_report"}


def test_blank_process_error_falls_back_to_exception_name(client, sid, sample_csv, monkeypatch):
    upload(client, sid, sample_csv)

    def bare(**_):
        raise AssertionError()

    monkeypatch.setattr(REGISTRY.get("correlation_matrix"), "fn", bare)
    events = run(client, sid, ["correlation_matrix"])
    assert ("process_error", {"name": "correlation_matrix", "message": "AssertionError"}) in events


def test_llm_build_failure_fails_only_llm_processes(sid, tmp_path, sample_csv):
    def broken(task):
        raise RuntimeError("model config invalid")

    app = create_app(SessionStore(str(tmp_path)), llm_factory=broken, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        new_sid = c.post("/api/sessions").json()["session_id"]
        upload(c, new_sid, sample_csv)
        events = run(c, new_sid, ["context_aware_cleaning_plan", "missingness_report"])
    assert ("process_error", {"name": "context_aware_cleaning_plan",
                              "message": "model config invalid"}) in events
    assert any(ev == "process_result" and d["name"] == "missingness_report" for ev, d in events)
    assert events[-1] == ("done", {})


def test_unknown_process_is_422_before_streaming(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = client.post(f"/api/sessions/{sid}/runs", json={"processes": ["nope"]})
    assert r.status_code == 422 and "nope" in r.json()["error"]


def test_run_without_dataset_is_404(client, sid):
    r = client.post(f"/api/sessions/{sid}/runs", json={"processes": ["missingness_report"]})
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}


def test_target_process_needs_confirmed_target(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    events = run(client, sid, ["target_correlation_rank"])
    assert events[0] == ("process_error", {"name": "target_correlation_rank",
                                           "message": "Confirm a target first"})
    assert events[-1] == ("done", {})
    client.put(f"/api/sessions/{sid}/target", json={"column": "is_fraud"})
    events = run(client, sid, ["target_correlation_rank"])
    assert events[0][0] == "process_result"


def test_llm_process_uses_injected_factory(client, sid, sample_csv, monkeypatch):
    upload(client, sid, sample_csv)
    seen = {}

    def fake(dco, llm_fn=None, **_):
        seen["reply"] = llm_fn("hi")
        return {"ok": True}

    monkeypatch.setattr(REGISTRY.get("context_aware_cleaning_plan"), "fn", fake)
    events = run(client, sid, ["context_aware_cleaning_plan"])
    assert events[0][0] == "process_result" and isinstance(seen["reply"], str)


def test_generation_change_stops_run(client, sid, sample_csv, monkeypatch):
    upload(client, sid, sample_csv)
    session = client.app.state.store.get(sid)

    def bump(**_):
        session.generation += 1
        return {"ok": True}

    monkeypatch.setattr(REGISTRY.get("missingness_report"), "fn", bump)
    events = run(client, sid, ["missingness_report"])
    assert events == [("done", {})]
    assert session.results == {}


def test_processes_listing(client):
    body = client.get("/api/processes").json()
    by_name = {p["name"]: p for p in body}
    assert set(by_name["missingness_report"]) == {
        "name", "description", "cost", "category", "requires_target",
        "available", "unavailable_reason"}
    assert by_name["missingness_report"]["available"] is True
    assert by_name["target_correlation_rank"]["requires_target"] is True
    # conftest `client` has an explicit factory, so LLM processes count as available
    assert by_name["context_aware_cleaning_plan"]["available"] is True
    net = by_name["web_context_lookup"]
    assert net["available"] is False and net["unavailable_reason"] == "No search provider is configured"


def test_llm_process_unavailable_without_key_or_factory(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDA_FAKE_LLM", raising=False)
    app = create_app(SessionStore(str(tmp_path)), llm_factory=None, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        by_name = {p["name"]: p for p in c.get("/api/processes").json()}
    llm = by_name["context_aware_cleaning_plan"]
    assert llm["available"] is False
    assert llm["unavailable_reason"] == "Needs a Groq API key: add your own in Settings"


def test_results_serialize_numpy_and_nan(client, sid):
    client.app.state.store.get(sid).results["raw"] = {
        "n": np.int64(3), "bad": float("nan"), "arr": np.array([1, 2])}
    r = client.get(f"/api/sessions/{sid}/results")
    assert r.status_code == 200
    assert r.json() == {"raw": {"n": 3, "bad": None, "arr": [1, 2]}}
