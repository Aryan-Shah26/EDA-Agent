"""
Domain context routes: a text data dictionary and chart/diagram images.

Both feed the DataContextObject and both need an LLM, so a missing key is
rejected up front (422) rather than failing inside the model call. A dictionary
is mapped onto the dataset's real columns by one fast-model pass; names the
model invents are dropped. An image is described once by the vision model and
only that text is kept; a failing vision call is a 502 with a short reason
(traceback logged), not a generic 500. Images are saved under a fixed safe name (`image<ext>`)
inside the session dir, never the client's filename; the original basename is
only the display `label`.
"""
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile

from api.llm import request_llm_factory
from api.routes.dataset import _save_upload
from api.routes.processes import NO_KEY, _require_dataset
from api.routes.sessions import get_session
from api.sessions import Session
from api.streaming import error_message
from src.config import CONFIG
from src.multimodal.vision import attach_image_context, build_groq_vision_fn, describe_image
from src.tools.rag_tools import parse_domain_dictionary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

DICTIONARY_EXTENSIONS = {".txt", ".md"}
IMAGE_MIME_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def _extension(file: UploadFile, allowed: set[str]) -> tuple[str, str]:
    """(basename, extension) of the upload, or 422 when the extension isn't allowed."""
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            422, f"Unsupported file type '{ext or name}'. Upload a {' or '.join(sorted(allowed))} file.")
    return name, ext


@router.post("/sessions/{sid}/context/dictionary")
def upload_dictionary(request: Request, file: UploadFile, session: Session = Depends(get_session)) -> dict:
    _require_dataset(session)
    _extension(file, DICTIONARY_EXTENSIONS)
    factory = request_llm_factory(request, session)
    if factory is None:
        raise HTTPException(422, NO_KEY)

    limit = CONFIG.api.max_upload_mb * 1024 * 1024
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"File is larger than the {CONFIG.api.max_upload_mb} MB upload limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, "Couldn't read this file as UTF-8 text") from None

    model = factory("fast")
    parsed = parse_domain_dictionary(
        text, list(session.dco.columns), llm_fn=lambda prompt: model.invoke(prompt).content)
    mapped = {}
    if isinstance(parsed, dict):
        mapped = {col: str(desc) for col, desc in parsed.items() if col in session.dco.columns}
    for col, desc in mapped.items():
        session.dco.columns[col].description = desc
    return {"mapped": mapped}


@router.post("/sessions/{sid}/context/image")
def upload_image(request: Request, file: UploadFile, session: Session = Depends(get_session)) -> dict:
    _require_dataset(session)
    label, ext = _extension(file, set(IMAGE_MIME_TYPES))
    factory = request_llm_factory(request, session)
    if factory is None:
        raise HTTPException(422, NO_KEY)

    dest = session.dir / f"image{ext}"
    _save_upload(file, dest)
    try:
        description = describe_image(
            str(dest), build_groq_vision_fn(factory("vision")), mime_type=IMAGE_MIME_TYPES[ext])
    except Exception as exc:
        logger.exception("Image description failed for %s", label)
        raise HTTPException(502, f"Image description failed: {error_message(exc)[:200]}") from exc
    attach_image_context(session.dco, description, label)
    return {"label": label, "description": description}
