"""Shared fixtures for API tests: an app wired with a scripted LLM and in-memory state."""
import json

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from api.main import create_app
from api.sessions import SessionStore
from src.agent.fake_llm import ScriptedChatModel, endless_default_script


def parse_sse(response) -> list[tuple[str, dict]]:
    """Parse a `client.stream(...)` SSE response into (event, data) pairs."""
    events: list[tuple[str, dict]] = []
    event = None
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            events.append((event, json.loads(line[len("data:"):].strip())))
            event = None
    return events


@pytest.fixture
def scripted_llm():
    """LLM factory used by `client`; override in a test module to script other turns."""
    return lambda task: ScriptedChatModel(messages=endless_default_script())


@pytest.fixture
def client(tmp_path, scripted_llm):
    app = create_app(SessionStore(str(tmp_path)), llm_factory=scripted_llm,
                     checkpointer=InMemorySaver())
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sid(client) -> str:
    return client.post("/api/sessions").json()["session_id"]
