"""
LLM wiring for the API layer.

Routes never import the Groq router directly: they receive an `LLMFactory`
(`task -> chat model`) from `app.state`, so tests inject scripted models and
production falls back to `get_llm`. `llm_available` is the single check for
"can an LLM-cost process run at all" (a real key, or the offline fake model).
"""
import os
from collections.abc import Callable

from fastapi import Request
from langchain_core.language_models.chat_models import BaseChatModel

from src.agent.llm_router import get_llm

LLMFactory = Callable[[str], BaseChatModel]

default_llm_factory: LLMFactory = get_llm


def llm_available() -> bool:
    return bool(os.getenv("GROQ_API_KEY")) or os.getenv("EDA_FAKE_LLM") == "1"


def make_llm_fn(factory: LLMFactory) -> Callable[[str], str]:
    """Prompt -> text callable backed by the fast model, as registry processes expect."""
    model = factory("fast")
    return lambda prompt: model.invoke(prompt).content


def request_llm_factory(request: Request) -> LLMFactory | None:
    """The injected factory, else the Groq router when a key (or fake mode) exists.

    None means no LLM can be used; routes turn that into their own "needs a key" error.
    """
    explicit = request.app.state.llm_factory
    if explicit is not None:
        return explicit
    return default_llm_factory if llm_available() else None
