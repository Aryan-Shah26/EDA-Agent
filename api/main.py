"""
FastAPI app factory.

`create_app` first turns on Traccia tracing (a no-op without TRACCIA_API_KEY;
`@observe` resolves its tracer per call and graphs read `tracing_callbacks()`
when built, so later setup still covers them), then wires the session store,
LLM factory and checkpointer onto `app.state` (tests inject fakes; production
defaults apply when omitted),
registers uniform `{"error": ...}` handlers, and, when a built frontend exists,
serves `web/dist` at `/` after the API routers so `/api/*` always wins.
"""
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.base import BaseCheckpointSaver
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.encoding import SafeJSONResponse
from api.llm import LLMFactory
from api.routes import chat as chat_routes
from api.routes import context as context_routes
from api.routes import dataset as dataset_routes
from api.routes import processes as processes_routes
from api.routes import sessions as sessions_routes
from api.routes import target as target_routes
from api.sessions import SessionNotFound, SessionStore
from src.agent.checkpointer import get_checkpointer
from src.config import CONFIG
from src.observability import init_tracing

logger = logging.getLogger(__name__)

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


def create_app(
    store: SessionStore | None = None,
    llm_factory: LLMFactory | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> FastAPI:
    init_tracing()
    app = FastAPI(title="EDA Agent API", default_response_class=SafeJSONResponse)
    app.state.store = store or SessionStore(CONFIG.api.session_root)
    app.state.llm_factory = llm_factory
    app.state.checkpointer = checkpointer or get_checkpointer()

    @app.exception_handler(SessionNotFound)
    async def _session_not_found(request: Request, exc: SessionNotFound):
        return SafeJSONResponse({"error": "Session not found"}, status_code=404)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        message = errors[0]["msg"] if errors else "Invalid request"
        return SafeJSONResponse({"error": message}, status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        # Covers HTTPException raised by routes and Starlette's own 404/405s.
        return SafeJSONResponse({"error": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return SafeJSONResponse({"error": "Something went wrong on the server"}, status_code=500)

    app.include_router(sessions_routes.router)
    app.include_router(dataset_routes.router)
    app.include_router(target_routes.router)
    app.include_router(processes_routes.router)
    app.include_router(context_routes.router)
    app.include_router(chat_routes.router)

    if (WEB_DIST / "index.html").is_file():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
