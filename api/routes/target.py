"""
Target routes: list scored candidates and confirm the user's choice.

Confirming a target sets it on the DataContextObject, infers the problem type
(so the UI and model suggestions agree) and runs the unconditional health
audit. Classification targets get exact full-data class counts from DuckDB
rather than the reservoir sample, since a rare class can be missing from the
sample. DuckDB may return keys as bool/int/float (e.g. yes/no columns infer to
BOOLEAN), so they are stringified for JSON; the audit only uses them as labels.
Changing the confirmed column drops cached results that depend on the target
(`requires_target` processes and the AutoML suite); re-confirming the same
column keeps them.
"""
from fastapi import APIRouter, Depends, HTTPException

from api.routes.sessions import get_session
from api.schemas import CandidateOut, TargetConfirmed, TargetIn
from api.sessions import Session
from src.feature_model.model_selection import infer_problem_type
from src.ingestion.profiler import get_class_counts
from src.target_analysis.health_audit import audit_target_health
from src.tools.registry import REGISTRY

router = APIRouter(prefix="/api")

CLASSIFICATION_TYPES = {"binary_classification", "multiclass_classification"}
AUTOML_PROCESS = "run_automl_suite"


def _target_dependent() -> set[str]:
    """Processes whose cached results are only valid for the target they ran with."""
    return {s.name for s in REGISTRY.list() if s.requires_target} | {AUTOML_PROCESS}


def _require_dataset(session: Session) -> None:
    if session.dco is None:
        raise HTTPException(404, "No dataset loaded")


@router.get("/sessions/{sid}/target/candidates")
def list_candidates(session: Session = Depends(get_session)) -> list[CandidateOut]:
    _require_dataset(session)
    return session.dco.target.candidates


@router.put("/sessions/{sid}/target")
def confirm_target(body: TargetIn, session: Session = Depends(get_session)) -> TargetConfirmed:
    _require_dataset(session)
    dco = session.dco
    if body.column not in dco.columns:
        raise HTTPException(422, f"Unknown column: {body.column}")

    # Atomic: `infer_problem_type` reads dco.target.column, so it is set first, but
    # a failure while counting/auditing must not leave the new column paired with
    # the previous column's health, so the prior state is restored and re-raised.
    target = dco.target
    previous = (target.column, target.confirmed_by_user, target.health)
    target.column = body.column
    try:
        problem_type = infer_problem_type(dco)
        class_counts = None
        if problem_type in CLASSIFICATION_TYPES:
            raw = get_class_counts(session.dataset_path, body.column)
            class_counts = {str(k): int(v) for k, v in raw.items()}
        health = audit_target_health(dco, body.column, class_counts)
    except Exception:
        target.column, target.confirmed_by_user, target.health = previous
        raise
    previous_column = previous[0] if previous[1] else None
    if body.column != previous_column:
        stale = _target_dependent()
        session.results = {name: result for name, result in session.results.items()
                           if name not in stale}
    target.confirmed_by_user = True
    target.health = health

    return TargetConfirmed(column=body.column, problem_type=problem_type,
                           health=health, class_counts=class_counts)
