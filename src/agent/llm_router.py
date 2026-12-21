"""
Groq model router. API key is loaded from the environment (GROQ_API_KEY in
.env for local dev, a secrets manager / platform env var for deployment).
Never sourced from user input. Model IDs live in config.py so they're a
one-line edit when Groq's lineup changes.

[Unverified] model IDs - check console.groq.com/docs/models before running.
"""
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ..config import CONFIG
from ..observability import tracing_callbacks
from .fake_llm import ScriptedChatModel, endless_default_script, endless_text_script

load_dotenv()  # no-op if already loaded; safe to call multiple times


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "GROQ_API_KEY not set. Add it to your .env file (local) "
            "or as an environment variable / secret (deployment)."
        )
    return key


def get_llm(task: str = "reasoning", **kwargs) -> ChatGroq | ScriptedChatModel:
    """Returns a ChatGroq instance for the given task ('fast' | 'reasoning' | 'vision').
    API key is read from the environment, never passed in by callers.

    EDA_FAKE_LLM=1 short-circuits to a scripted offline model (demo mode / UI
    tests), before the API key is looked up: the chat script for 'reasoning',
    a canned text reply for 'fast' and 'vision' (they only ever read text)."""
    if os.getenv("EDA_FAKE_LLM") == "1":
        if task in ("fast", "vision"):
            return ScriptedChatModel(messages=endless_text_script())
        return ScriptedChatModel(messages=endless_default_script())
    models = CONFIG.llm.models
    if task not in models:
        raise ValueError(f"Unknown task '{task}', expected one of {list(models)}")
    callbacks = tracing_callbacks() + list(kwargs.pop("callbacks", None) or [])
    api_key = kwargs.pop("api_key", None) or get_api_key()  # a visitor's key, else the server's
    return ChatGroq(model=models[task], api_key=api_key, callbacks=callbacks or None, **kwargs)
