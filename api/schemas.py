"""Pydantic request/response models for the API."""
from typing import Any

from pydantic import BaseModel, Field


class SessionOut(BaseModel):
    session_id: str


class SettingsIn(BaseModel):
    """Partial update: omitted fields keep their current value."""
    enable_sandbox: bool | None = None
    enable_hitl: bool | None = None


class SettingsOut(BaseModel):
    enable_sandbox: bool
    enable_hitl: bool
    custom_groq_key: bool = False  # whether the session uses its own key; the key never leaves the server


class GroqKeyIn(BaseModel):
    api_key: str = Field(min_length=1, max_length=200)


class ColumnProfileOut(BaseModel):
    """Mirrors `ingestion.data_context.ColumnProfile`."""
    name: str
    dtype: str
    null_count: int
    null_pct: float
    distinct_count: int | None
    distinct_is_approx: bool
    min_val: Any = None
    max_val: Any = None
    mean: float | None
    std: float | None
    skew: float | None
    description: str


class FlagOut(BaseModel):
    code: str
    severity: str
    message: str
    column: str | None


class TargetStatusOut(BaseModel):
    column: str | None
    confirmed_by_user: bool
    candidates: list[dict[str, Any]]
    health: dict[str, Any] | None


class DatasetProfile(BaseModel):
    source_name: str
    n_rows: int | None
    n_cols: int
    columns: list[ColumnProfileOut]
    flags: list[FlagOut]
    preview: list[dict[str, Any]]            # first 10 rows of the reservoir sample
    optimization_hints: dict[str, str]       # column -> hint ("-" when none applies)
    target: TargetStatusOut


class CandidateOut(BaseModel):
    """One scored target candidate from `detect_target_candidates`."""
    column: str
    score: float
    reasons: list[str]


class TargetIn(BaseModel):
    column: str


class TargetConfirmed(BaseModel):
    column: str
    problem_type: str
    health: dict[str, Any]
    class_counts: dict[str, int] | None      # classification only; keys stringified


class ProcessOut(BaseModel):
    name: str
    description: str
    cost: str                                # "free" | "llm" | "network"
    category: str
    requires_target: bool
    available: bool
    unavailable_reason: str | None


class RunIn(BaseModel):
    processes: list[str]


class ChatIn(BaseModel):
    message: str = Field(min_length=1)


class ApprovalIn(BaseModel):
    approved: bool


class ChatMessageOut(BaseModel):
    role: str                                # "user" | "assistant"
    content: str


class PendingCall(BaseModel):
    """A proposed tool call waiting for approval."""
    call_id: str
    name: str
    args: dict[str, Any]


class FeedCard(BaseModel):
    call_id: str
    name: str | None
    args: dict[str, Any]
    status: str                              # "running" | "done" | "error" | "rejected"
    summary: Any = None
    artifact: Any = None                     # the process result dict ({type: ...})
    duration_ms: int | None
    created_at: float


class ChatHistory(BaseModel):
    """`GET /chat`: what a page reload needs to restore the conversation."""
    messages: list[ChatMessageOut]
    feed: list[FeedCard]                     # newest first
    pending_approval: list[PendingCall] | None
