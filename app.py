"""Vercel entrypoint: Vercel's FastAPI preset imports a module-level `app` from this file."""
import os
import tempfile

from api.main import create_app

# Import first (sys.path may hold the cwd), then leave the read-only code dir: DuckDB spills to ./.tmp.
os.chdir(tempfile.gettempdir())

app = create_app()
