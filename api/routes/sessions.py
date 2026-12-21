"""Session lifecycle and settings routes."""
from fastapi import APIRouter, Depends, HTTPException, Request

from api.llm import GROQ_KEY_PATTERN, verify_groq_key
from api.schemas import GroqKeyIn, SessionOut, SettingsIn, SettingsOut
from api.sessions import Session
from api.streaming import APPROVAL_PENDING, BUSY, pending_approval

router = APIRouter(prefix="/api")


def get_session(sid: str, request: Request) -> Session:
    """Dependency: resolve `{sid}` to its Session (SessionNotFound -> 404 handler)."""
    return request.app.state.store.get(sid)


@router.post("/sessions")
def create_session(request: Request) -> SessionOut:
    return SessionOut(session_id=request.app.state.store.create().id)


def _settings_out(session: Session) -> SettingsOut:
    return SettingsOut(**vars(session.settings), custom_groq_key=session.groq_api_key is not None)


@router.get("/sessions/{sid}/settings")
def get_settings(session: Session = Depends(get_session)) -> SettingsOut:
    """Current settings, so a reloaded client shows what the server will actually do."""
    return _settings_out(session)


@router.patch("/sessions/{sid}/settings")
def update_settings(body: SettingsIn, session: Session = Depends(get_session)) -> SettingsOut:
    # Under `chat_lock`: a stream in flight may be about to pause for approval.
    if not session.chat_lock.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    try:
        if pending_approval(session) is not None:
            # A rebuilt graph (e.g. without `human_approval`) could not resume the interrupt.
            raise HTTPException(409, APPROVAL_PENDING)
        for name, value in body.model_dump(exclude_none=True).items():
            setattr(session.settings, name, value)
    finally:
        session.chat_lock.release()
    # No explicit invalidation: `get_session_graph` keys its cache on both settings,
    # and keeping the old graph lets `pending_approval` still read the live thread.
    return _settings_out(session)


def _swap_key(session: Session, key: str | None) -> SettingsOut:
    """Same locking as a settings change: never swap models under a running turn."""
    if not session.chat_lock.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    try:
        if pending_approval(session) is not None:
            raise HTTPException(409, APPROVAL_PENDING)
        session.groq_api_key = key
        session.key_generation += 1
    finally:
        session.chat_lock.release()
    return _settings_out(session)


@router.put("/sessions/{sid}/groq-key")
def set_groq_key(body: GroqKeyIn, session: Session = Depends(get_session)) -> SettingsOut:
    """Use the visitor's own Groq key for this session. Checked with Groq first; error
    messages never repeat the key."""
    key = body.api_key.strip()
    if not GROQ_KEY_PATTERN.fullmatch(key):
        raise HTTPException(422, "That doesn't look like a Groq API key (they start with gsk_)")
    try:
        ok = verify_groq_key(key)
    except Exception:
        raise HTTPException(502, "Couldn't reach Groq to check the key; try again") from None
    if not ok:
        raise HTTPException(422, "Groq rejected this key")
    return _swap_key(session, key)


@router.delete("/sessions/{sid}/groq-key")
def clear_groq_key(session: Session = Depends(get_session)) -> SettingsOut:
    return _swap_key(session, None)
