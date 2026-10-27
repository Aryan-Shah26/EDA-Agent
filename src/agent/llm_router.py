"""
Groq model router. API key is loaded from the environment (GROQ_API_KEY in
.env for local dev, a secrets manager / platform env var for deployment).
Never sourced from user input. Model IDs live in config.py so they're a
one-line edit when Groq's lineup changes.

[Unverified] model IDs - check console.groq.com/docs/models before running.
"""
import itertools
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from ..config import CONFIG
from ..observability import tracing_callbacks
from .fake_llm import ScriptedChatModel, default_script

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

    EDA_FAKE_LLM=1 short-circuits to a scripted offline model for any task
    (demo mode / UI tests), before the API key is looked up."""
    if os.getenv("EDA_FAKE_LLM") == "1":
        return ScriptedChatModel(messages=itertools.cycle(default_script()))
    models = CONFIG.llm.models
    if task not in models:
        raise ValueError(f"Unknown task '{task}', expected one of {list(models)}")
    callbacks = tracing_callbacks() + list(kwargs.pop("callbacks", None) or [])
    return ChatGroq(model=models[task], api_key=get_api_key(), callbacks=callbacks or None, **kwargs)
