"""Session lifecycle and settings routes."""
from fastapi import APIRouter, Depends, HTTPException, Request

from api.schemas import SessionOut, SettingsIn, SettingsOut
from api.sessions import Session
from api.streaming import APPROVAL_PENDING, pending_approval

router = APIRouter(prefix="/api")


def get_session(sid: str, request: Request) -> Session:
    """Dependency: resolve `{sid}` to its Session (SessionNotFound -> 404 handler)."""
    return request.app.state.store.get(sid)


@router.post("/sessions")
def create_session(request: Request) -> SessionOut:
    return SessionOut(session_id=request.app.state.store.create().id)


@router.get("/sessions/{sid}/settings")
def get_settings(session: Session = Depends(get_session)) -> SettingsOut:
    """Current settings, so a reloaded client shows what the server will actually do."""
    return SettingsOut(**vars(session.settings))


@router.patch("/sessions/{sid}/settings")
def update_settings(body: SettingsIn, session: Session = Depends(get_session)) -> SettingsOut:
    if pending_approval(session) is not None:
        # A rebuilt graph (e.g. without `human_approval`) could not resume the interrupt.
        raise HTTPException(409, APPROVAL_PENDING)
    for name, value in body.model_dump(exclude_none=True).items():
        setattr(session.settings, name, value)
    # Tools/HITL wiring is baked into the compiled graph; force a rebuild next chat.
    session.graph = None
    return SettingsOut(**vars(session.settings))
