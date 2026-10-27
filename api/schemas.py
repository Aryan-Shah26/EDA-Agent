"""Pydantic request/response models for the API."""
from pydantic import BaseModel


class SessionOut(BaseModel):
    session_id: str


class SettingsIn(BaseModel):
    """Partial update: omitted fields keep their current value."""
    enable_sandbox: bool | None = None
    enable_hitl: bool | None = None


class SettingsOut(BaseModel):
    enable_sandbox: bool
    enable_hitl: bool
