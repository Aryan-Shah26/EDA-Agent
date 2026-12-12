"""
Traccia tracing setup. init_tracing() is called from `api.main.create_app`;
every @observe span and the LangChain callback below export to
TRACCIA_ENDPOINT (a local trace service on port 8000 by default; the API
itself listens on 8001). Tracing is skipped entirely when TRACCIA_API_KEY is unset, so the
app runs the same with or without a Traccia server.

auto_start_trace is off: each chat turn / dashboard run opens its own root
span instead of everything in a long-lived server process nesting under
one never-ending trace.
"""
import os
from dotenv import load_dotenv

load_dotenv()

DEFAULT_ENDPOINT = "http://localhost:8000/v2/traces"

_enabled = False


def init_tracing() -> bool:
    """Idempotent: safe to call more than once; only the first call sets tracing up."""
    global _enabled
    if _enabled:
        return True
    api_key = os.getenv("TRACCIA_API_KEY", "")
    if not api_key:
        return False

    import traccia
    traccia.init(
        api_key=api_key,
        endpoint=os.getenv("TRACCIA_ENDPOINT", DEFAULT_ENDPOINT),
        auto_start_trace=False,
        service_name=os.getenv("TRACCIA_SERVICE_NAME", "eda-agent"),
    )
    _enabled = True
    return True


def tracing_callbacks() -> list:
    """LangChain callbacks that emit LLM spans (model, prompts, token usage)
    for every ChatGroq call - empty when tracing is off."""
    if not _enabled:
        return []
    from traccia.integrations.langchain import CallbackHandler
    return [CallbackHandler()]
