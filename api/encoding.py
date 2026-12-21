"""
JSON-safe encoding for every API response and SSE event.

Tool artifacts and dataframe summaries carry numpy scalars/arrays, pandas
timestamps, bytes and NaN/inf floats, none of which are valid strict JSON (browsers'
JSON.parse rejects bare NaN/Infinity). `to_jsonable` normalizes them once, so
routes can return raw artifacts: non-finite floats and pandas missing markers
become null, numpy/datetime values become plain Python/ISO strings, bytes are
decoded leniently (invalid UTF-8 replaced), and unknown
objects fall back to `str()` rather than failing the whole response.
"""
import datetime
import json
import math
from typing import Any

import numpy as np
import pandas as pd
from fastapi.responses import JSONResponse


def to_jsonable(obj: Any) -> Any:
    """Recursively convert `obj` into values `json.dumps(allow_nan=False)` accepts."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        # Binary columns hold arbitrary bytes; never fail on non-UTF-8 content.
        return bytes(obj).decode("utf-8", "replace")
    # pd.NA / pd.NaT first: NaT is not a float and pd.isna() raises on non-scalars,
    # so identity checks are the safe test.
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, dict):
        return {k if isinstance(k, str) else str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int):
        return obj
    # pd.Timestamp subclasses datetime, which subclasses date.
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    return str(obj)


def dumps(obj: Any) -> str:
    """Strict JSON text (no NaN/Infinity) for any value `to_jsonable` handles."""
    return json.dumps(to_jsonable(obj), allow_nan=False)


class SafeJSONResponse(JSONResponse):
    """Default response class: renders via `dumps` so numpy/NaN never reach the wire."""

    def render(self, content: Any) -> bytes:
        return dumps(content).encode("utf-8")


def sse(event: str, payload: Any) -> dict:
    """Event dict for sse_starlette.EventSourceResponse with a strict-JSON data field."""
    return {"event": event, "data": dumps(payload)}
