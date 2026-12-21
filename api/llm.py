"""
LLM wiring for the API layer.

Routes never import the Groq router directly: they receive an `LLMFactory`
(`task -> chat model`) from `app.state`, so tests inject scripted models and
production falls back to `get_llm`. `llm_available` is the single check for
"can an LLM-cost process run at all" (a real key, or the offline fake model).
`get_session_graph` compiles the chat agent once per (dataset generation,
sandbox, HITL) combination and caches it on the session.
"""
import os
import re
from collections.abc import Callable

from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from api.sessions import Session
from src.agent.graph import build_graph
from src.agent.llm_router import get_llm
from src.agent.tool_adapter import build_tools_for_session

LLMFactory = Callable[[str], BaseChatModel]

default_llm_factory: LLMFactory = get_llm


def llm_available(session: Session | None = None) -> bool:
    return (bool(session and session.groq_api_key) or bool(os.getenv("GROQ_API_KEY"))
            or os.getenv("EDA_FAKE_LLM") == "1")


GROQ_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9]{20,100}")


def verify_groq_key(api_key: str) -> bool:
    """True if Groq accepts the key. Lists models: authenticated, but no inference and no cost."""
    import groq
    try:
        groq.Groq(api_key=api_key, max_retries=0, timeout=10).models.list()
    except groq.AuthenticationError:
        return False
    return True


def make_llm_fn(factory: LLMFactory) -> Callable[[str], str]:
    """Prompt -> text callable backed by the fast model, as registry processes expect."""
    model = factory("fast")
    return lambda prompt: model.invoke(prompt).content


def request_llm_factory(request: Request, session: Session | None = None) -> LLMFactory | None:
    """The injected factory, else the Groq router: with the session's own key when the
    visitor gave one, otherwise the server's key (or fake mode).

    None means no LLM can be used; routes turn that into their own "needs a key" error.
    """
    explicit = request.app.state.llm_factory
    if explicit is not None:
        return explicit
    if session is not None and session.groq_api_key and os.getenv("EDA_FAKE_LLM") != "1":
        key = session.groq_api_key
        return lambda task: default_llm_factory(task, api_key=key)
    return default_llm_factory if llm_available() else None


def strip_code_fences(reply: str) -> str:
    """Drop a leading ``` / ```python fence line and a trailing ``` from a model reply."""
    lines = reply.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines)


def _sandbox_fix_fn(llm_fn: Callable[[str], str]) -> Callable[[str, str], str]:
    """(code, error) -> corrected code, for the sandbox's self-correction loop."""
    def fix(code: str, error: str) -> str:
        return strip_code_fences(llm_fn(
            f"Fix this Python code.\nCode:\n{code}\nError:\n{error}\n\n"
            "Return ONLY the corrected code, no explanation."
        ))
    return fix


def get_session_graph(
    session: Session, factory: LLMFactory, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """The session's compiled agent graph, rebuilt when the dataset or settings change.

    Tools close over the session's DataContextObject, so a new upload (generation)
    needs a new graph; sandbox and HITL change the tool list and graph shape.
    """
    settings = session.settings
    key = (session.generation, settings.enable_sandbox, settings.enable_hitl, session.key_generation)
    if session.graph is not None and session.graph_key == key:
        return session.graph
    llm_fn = make_llm_fn(factory)
    tools = build_tools_for_session(
        session.dco,
        llm_fn=llm_fn,
        enable_sandbox=settings.enable_sandbox,
        sql_path=session.dataset_path,
        sandbox_fix_fn=_sandbox_fix_fn(llm_fn) if settings.enable_sandbox else None,
    )
    session.graph = build_graph(llm=factory("reasoning"), tools=tools,
                                checkpointer=checkpointer, enable_hitl=settings.enable_hitl)
    session.graph_key = key
    return session.graph
