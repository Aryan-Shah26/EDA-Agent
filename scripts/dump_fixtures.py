"""
Dump one real result payload per FREE registry process into
`web/src/test/fixtures/<process_name>.json`.

The frontend renderer tests render these through `ResultCard`, so they use the
exact shapes the backend produces (including `api.encoding.dumps` handling of
NaN, numpy and dates) rather than hand-written approximations. The pipeline
mirrors a real session: profile the bundled churn dataset, confirm the target
`churned`, run the target audit (so model suggestions see class balance), then
run every FREE process with the confirmed `dco`. `profile.json` is the
`DatasetProfile` the sample endpoint returns for the same dataset (target not yet
confirmed), produced through the route's own profiling helper and response encoding.

Run from the repo root: `venv/Scripts/python scripts/dump_fixtures.py`
"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # `python scripts/...` puts scripts/ on the path, not the repo root

import src.bootstrap  # noqa: F401  (registers every built-in process)
from fastapi.encoders import jsonable_encoder

from api.encoding import dumps
from api.routes.dataset import SAMPLE_PATH, _profile_file
from api.sessions import SessionStore
from src.ingestion.profiler import get_class_counts, profile_dataset
from src.target_analysis.health_audit import audit_target_health
from src.tools.registry import REGISTRY, ProcessCost

DATASET = ROOT / "api" / "sample_data" / "churn.csv"
OUT_DIR = ROOT / "web" / "src" / "test" / "fixtures"
TARGET = "churned"


def dump_profile() -> None:
    """Write `profile.json`: what `GET /api/sessions/{sid}/dataset` returns after loading the sample."""
    # ignore_cleanup_errors: on Windows DuckDB may still hold the sample file open.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        session = SessionStore(root).create()
        dest = session.dir / f"dataset{SAMPLE_PATH.suffix}"
        shutil.copyfile(SAMPLE_PATH, dest)
        profile = _profile_file(session, dest, SAMPLE_PATH.name)
        path = OUT_DIR / "profile.json"
        path.write_text(dumps(jsonable_encoder(profile)), encoding="utf-8")
        print(f"profile: {profile.n_rows} rows x {profile.n_cols} cols -> {path.stat().st_size / 1024:.1f} KB")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_profile()
    with tempfile.TemporaryDirectory() as sample_dir:
        dco = profile_dataset(str(DATASET), sample_dir=sample_dir)
        dco.target.column = TARGET
        dco.target.confirmed_by_user = True
        counts = get_class_counts(str(DATASET), TARGET)
        dco.target.health = audit_target_health(dco, TARGET, {str(k): int(v) for k, v in counts.items()})

        for spec in REGISTRY.list():
            if spec.cost != ProcessCost.FREE:
                continue
            result = spec.fn(dco=dco)
            path = OUT_DIR / f"{spec.name}.json"
            path.write_text(dumps(result), encoding="utf-8")
            print(f"{spec.name}: {result.get('type') if isinstance(result, dict) else type(result).__name__}"
                  f" -> {path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
