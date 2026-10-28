"""
Dataset profile for the API: turns a session's DataContextObject into the
`DatasetProfile` response and holds the per-column optimization hint.

`optimization_hint` is the per-column dtype-downcast / datetime-conversion advice
shown in the Overview tab's column dictionary.
"""
import os
import warnings
from dataclasses import asdict

import numpy as np
import pandas as pd

from api.encoding import to_jsonable
from api.schemas import DatasetProfile
from api.sessions import Session
from src.ingestion.data_context import ColumnProfile

PREVIEW_ROWS = 10


def optimization_hint(prof: ColumnProfile, sample_series: pd.Series | None) -> str:
    """
    Evaluate a column profile against dtype bounds and formatting heuristics to
    recommend downcasting or a datetime conversion; "-" when nothing applies.
    """
    dtype = prof.dtype.upper()
    # Python floats, so comparing a huge value doesn't overflow-cast it to float16/32.
    f16, f32 = float(np.finfo(np.float16).max), float(np.finfo(np.float32).max)

    # 1. Float downcasting
    if dtype in ["DOUBLE", "FLOAT", "REAL"] and prof.min_val is not None and prof.max_val is not None:
        if prof.min_val >= -f16 and prof.max_val <= f16:
            return "Downcast to float16"
        elif prof.min_val >= -f32 and prof.max_val <= f32 and dtype == "DOUBLE":
            return "Downcast to float32"

    # 2. Integer downcasting
    elif dtype in ["BIGINT", "INTEGER", "HUGEINT", "SMALLINT", "TINYINT"] and prof.min_val is not None and prof.max_val is not None:
        if prof.min_val >= np.iinfo(np.uint8).min and prof.max_val <= np.iinfo(np.uint8).max:
            return "Downcast to uint8"
        elif prof.min_val >= np.iinfo(np.int8).min and prof.max_val <= np.iinfo(np.int8).max:
            return "Downcast to int8"
        elif prof.min_val >= np.iinfo(np.uint16).min and prof.max_val <= np.iinfo(np.uint16).max:
            return "Downcast to uint16"
        elif prof.min_val >= np.iinfo(np.int16).min and prof.max_val <= np.iinfo(np.int16).max:
            return "Downcast to int16"
        elif prof.min_val >= np.iinfo(np.uint32).min and prof.max_val <= np.iinfo(np.uint32).max:
            return "Downcast to uint32"
        elif prof.min_val >= np.iinfo(np.int32).min and prof.max_val <= np.iinfo(np.int32).max and dtype in ["BIGINT", "HUGEINT"]:
            return "Downcast to int32"

    # 3. Object to datetime (heuristic)
    elif dtype in ["VARCHAR", "TEXT", "OBJECT"] and sample_series is not None:
        s = sample_series.dropna().head(50)
        # Require typical date separators so raw numbers aren't falsely parsed.
        if len(s) > 0 and s.astype(str).str.contains(r"[-/:]").all():
            try:
                with warnings.catch_warnings():
                    # Format inference falls back to per-element parsing; that is fine here.
                    warnings.simplefilter("ignore", UserWarning)
                    pd.to_datetime(s, errors="raise")
                return "Convert to Datetime"
            except Exception:
                pass

    return "-"


def build_profile(session: Session) -> DatasetProfile:
    """Profile response for the session's loaded dataset (`session.dco` must be set)."""
    dco = session.dco
    sample_df = None
    if dco.reservoir_sample_path and os.path.exists(dco.reservoir_sample_path):
        sample_df = pd.read_parquet(dco.reservoir_sample_path)

    hints = {
        name: optimization_hint(
            prof,
            sample_df[name] if sample_df is not None and name in sample_df.columns else None,
        )
        for name, prof in dco.columns.items()
    }
    preview = sample_df.head(PREVIEW_ROWS).to_dict("records") if sample_df is not None else []

    return DatasetProfile(
        # Basename only: the stored source_name is a server-side path.
        source_name=os.path.basename(dco.source_name),
        n_rows=dco.n_rows,
        n_cols=dco.n_cols,
        # Through `to_jsonable`: Pydantic cannot serialize array (numpy) or binary
        # values, which JSON/Parquet columns can hold.
        columns=[to_jsonable(asdict(p)) for p in dco.columns.values()],
        flags=[asdict(f) for f in dco.flags],
        preview=to_jsonable(preview),
        optimization_hints=hints,
        target=asdict(dco.target),
    )
