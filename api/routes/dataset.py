"""
Dataset routes: upload, bundled sample, and profile fetch.

Both POSTs run one pipeline: reset session state -> land the file in the
session dir (streamed in 1 MiB chunks so size limits abort early) -> profile
with DuckDB -> score target candidates -> build the response. Uploads are
validated by extension before anything is reset, so a rejected file never
wipes the dataset the user already has loaded. Files are stored under a fixed
safe name (`dataset<ext>`) because the path is interpolated into DuckDB SQL and
client filenames can hold quotes or characters the filesystem rejects; the
user's original filename is kept only as the display `source_name`.
"""
import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile

from api.profile import build_profile
from api.routes.sessions import get_session
from api.schemas import DatasetProfile
from api.sessions import Session
from src.config import CONFIG
from src.ingestion.profiler import profile_dataset
from src.target_analysis.detector import detect_target_candidates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".parquet", ".json"}
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "churn.csv"
CHUNK_BYTES = 1024 * 1024


def _profile_file(session: Session, path: Path, display_name: str) -> DatasetProfile:
    """Profile `path` into `session` and return the response; unreadable files -> 422."""
    try:
        dco = profile_dataset(str(path), sample_dir=str(session.dir / "samples"))
        dco.target.candidates = detect_target_candidates(dco)
    except Exception as exc:
        # Surface the reason to the user, but keep the cause in the server log in case
        # it is a server fault rather than a bad file.
        logger.exception("Profiling failed for %s", display_name)
        raise HTTPException(422, f"Couldn't read this file: {exc}") from exc
    dco.source_name = display_name
    session.dco = dco
    session.dataset_path = str(path)
    return build_profile(session)


def _save_upload(upload: UploadFile, dest: Path) -> None:
    """Write `upload` to `dest` in chunks, aborting with 413 past the configured limit."""
    limit = CONFIG.api.max_upload_mb * 1024 * 1024
    written = 0
    with open(dest, "wb") as out:
        while chunk := upload.file.read(CHUNK_BYTES):
            written += len(chunk)
            if written > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than the {CONFIG.api.max_upload_mb} MB upload limit")
            out.write(chunk)


@router.post("/sessions/{sid}/dataset")
def upload_dataset(request: Request, file: UploadFile, session: Session = Depends(get_session)) -> DatasetProfile:
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            422, f"Unsupported file type '{ext or name}'. Upload a .csv, .tsv, .parquet or .json file.")
    request.app.state.store.reset_dataset(session)
    dest = session.dir / f"dataset{ext}"
    _save_upload(file, dest)
    return _profile_file(session, dest, name)


@router.post("/sessions/{sid}/dataset/sample")
def load_sample_dataset(request: Request, session: Session = Depends(get_session)) -> DatasetProfile:
    request.app.state.store.reset_dataset(session)
    dest = session.dir / f"dataset{SAMPLE_PATH.suffix}"
    shutil.copyfile(SAMPLE_PATH, dest)
    return _profile_file(session, dest, SAMPLE_PATH.name)


@router.get("/sessions/{sid}/dataset")
def get_dataset(session: Session = Depends(get_session)) -> DatasetProfile:
    if session.dco is None:
        raise HTTPException(404, "No dataset loaded")
    return build_profile(session)
