"""
In-memory session store: one `Session` per browser tab.

A session owns everything a conversation needs (dataset context, results,
Agent-feed cards, transcript, compiled graph) plus a per-session directory for
uploaded files. The SQLite checkpointer stays the only persistence; a server
restart loses sessions, which is fine for a local demo. `reset_dataset` is the
single place that wipes dataset-scoped state, so a new upload starts clean.
"""
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ingestion.data_context import DataContextObject


@dataclass
class Settings:
    enable_sandbox: bool = False
    enable_hitl: bool = False


class SessionNotFound(KeyError):
    """Raised when a session id is unknown (never created, or lost on restart)."""


@dataclass
class Session:
    id: str
    dir: Path
    thread_id: str
    generation: int = 0
    settings: Settings = field(default_factory=Settings)
    dco: DataContextObject | None = None
    dataset_path: str | None = None
    results: dict[str, Any] = field(default_factory=dict)
    feed: dict[str, dict] = field(default_factory=dict)        # keyed by call_id, insertion-ordered
    messages: list[dict] = field(default_factory=list)         # {"role", "content"}
    graph: Any | None = None
    graph_key: tuple | None = None
    # A visitor's own Groq key: memory only (never on disk, in the checkpoint or in a
    # response), repr=False so it can't leak through a logged Session.
    groq_api_key: str | None = field(default=None, repr=False)
    key_generation: int = 0  # bumped on every key change, so the cached graph is rebuilt
    chat_lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self, root: str):
        self.root = Path(root)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        sid = str(uuid.uuid4())
        session_dir = self.root / sid
        session_dir.mkdir(parents=True, exist_ok=True)
        session = Session(id=sid, dir=session_dir, thread_id=str(uuid.uuid4()))
        with self._lock:
            self._sessions[sid] = session
        return session

    def get(self, sid: str) -> Session:
        try:
            return self._sessions[sid]
        except KeyError:
            raise SessionNotFound(sid) from None

    def reset_dataset(self, session: Session) -> None:
        """Drop all dataset-scoped state and files; the session id and settings survive."""
        session.generation += 1
        session.thread_id = str(uuid.uuid4())
        session.dco = None
        session.dataset_path = None
        session.results = {}
        session.feed = {}
        session.messages = []
        session.graph = None
        session.graph_key = None
        # ignore_errors: on Windows a file still held open (e.g. by DuckDB) cannot be
        # removed; leftovers are harmless and must not fail the upload.
        shutil.rmtree(session.dir, ignore_errors=True)
        session.dir.mkdir(parents=True, exist_ok=True)
