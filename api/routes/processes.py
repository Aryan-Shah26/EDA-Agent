"""
Process catalogue, streaming runs and cached results.

`/runs` wraps `run_selected` as an SSE stream in completion order. The scheduler
is a blocking generator, so the stream body is a sync generator that
`EventSourceResponse` iterates in a worker thread. Validation (unknown names,
missing dataset) happens before the response starts so it can still be a plain
4xx. Per-process problems (no confirmed target, no LLM, a model that fails to
build) become `process_error` events so the rest of the batch still runs. `duration_ms` is measured from the
start of the run to each completion (the scheduler runs processes concurrently
and does not report per-process timings). A run that outlives a dataset replace
(`generation` changed) stops emitting and stores nothing.
"""
import logging
import time
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

import src.bootstrap  # noqa: F401  (registers every built-in process)
from api.encoding import SafeJSONResponse, sse
from api.llm import LLMFactory, make_llm_fn, request_llm_factory
from api.routes.sessions import get_session
from api.schemas import ProcessOut, RunIn
from api.sessions import Session
from src.tools.registry import REGISTRY, ProcessCost
from src.tools.scheduler import run_selected

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

NO_SEARCH = "No search provider is configured"
NO_KEY = "Needs a Groq API key: add your own in Settings"
NO_TARGET = "Confirm a target first"


def _message(exc: Exception) -> str:
    """A `process_error` message that is never blank (e.g. a bare `AssertionError()`)."""
    return str(exc) or type(exc).__name__


def _require_dataset(session: Session) -> None:
    if session.dco is None:
        raise HTTPException(404, "No dataset loaded")


@router.get("/processes")
def list_processes(request: Request) -> list[ProcessOut]:
    llm_ok = request_llm_factory(request) is not None
    out = []
    for spec in REGISTRY.list():
        reason = None
        if spec.cost == ProcessCost.NETWORK:
            reason = NO_SEARCH
        elif spec.cost == ProcessCost.LLM and not llm_ok:
            reason = NO_KEY
        out.append(ProcessOut(
            name=spec.name, description=spec.description, cost=spec.cost.value,
            category=spec.category, requires_target=spec.requires_target,
            available=reason is None, unavailable_reason=reason))
    return out


@router.post("/sessions/{sid}/runs")
def start_run(body: RunIn, request: Request, session: Session = Depends(get_session)):
    _require_dataset(session)
    names = list(dict.fromkeys(body.processes))
    known = {s.name for s in REGISTRY.list()}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise HTTPException(422, f"Unknown process: {', '.join(unknown)}")
    return EventSourceResponse(_run_events(session, names, request_llm_factory(request, session)))


def _run_events(session: Session, names: list[str], factory: LLMFactory | None) -> Iterator[dict]:
    generation = session.generation
    dco = session.dco
    specs = {n: REGISTRY.get(n) for n in names}
    started = time.perf_counter()

    runnable = []
    for name in names:
        spec = specs[name]
        if spec.requires_target and not dco.target.confirmed_by_user:
            yield sse("process_error", {"name": name, "message": NO_TARGET})
        elif spec.cost == ProcessCost.LLM and factory is None:
            yield sse("process_error", {"name": name, "message": NO_KEY})
        else:
            runnable.append(name)

    kwargs: dict = {"dco": dco}
    llm_names = [n for n in runnable if specs[n].cost == ProcessCost.LLM]
    if llm_names:
        try:
            kwargs["llm_fn"] = make_llm_fn(factory)
        except Exception as exc:
            # The model could not be built: fail only the LLM processes, run the rest.
            logger.exception("Building the LLM for a run failed")
            for name in llm_names:
                yield sse("process_error", {"name": name, "message": _message(exc)})
            runnable = [n for n in runnable if n not in llm_names]

    for name, outcome in run_selected(runnable, **kwargs):
        if session.generation != generation:
            break
        if isinstance(outcome, Exception):
            yield sse("process_error", {"name": name, "message": _message(outcome)})
            continue
        session.results[name] = outcome
        duration_ms = round((time.perf_counter() - started) * 1000)
        yield sse("process_result", {"name": name, "result": outcome, "duration_ms": duration_ms})
    yield sse("done", {})


@router.get("/sessions/{sid}/results", response_model=None)
def get_results(session: Session = Depends(get_session)):
    # Returned as a Response directly: FastAPI would otherwise run jsonable_encoder
    # (or a pydantic response model) over raw artifacts (numpy, NaN, frames) first and 500.
    return SafeJSONResponse(session.results)
