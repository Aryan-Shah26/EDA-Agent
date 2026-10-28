"""Tests for api.encoding: strict-JSON-safe serialization and SSE framing."""
import datetime
import json

import numpy as np
import pandas as pd

from api.encoding import SafeJSONResponse, dumps, sse, to_jsonable
from src.config import CONFIG


def test_dumps_normalizes_non_json_values():
    payload = {
        "a": float("nan"),
        "b": float("inf"),
        "c": np.int64(3),
        "d": np.array([1.5, np.nan]),
        "e": pd.Timestamp("2026-01-02"),
        "f": datetime.date(2026, 1, 2),
        True: 1,
    }
    assert json.loads(dumps(payload)) == {
        "a": None,
        "b": None,
        "c": 3,
        "d": [1.5, None],
        "e": "2026-01-02T00:00:00",
        "f": "2026-01-02",
        "True": 1,
    }


def test_dumps_is_strict_json():
    # allow_nan=False would raise on a leaked NaN; the text must not contain one.
    assert "NaN" not in dumps({"x": [float("nan"), np.float64("nan")]})


def test_missing_markers_map_to_none():
    assert to_jsonable(pd.NA) is None
    assert to_jsonable(pd.NaT) is None
    assert to_jsonable({"k": [pd.NA, pd.NaT]}) == {"k": [None, None]}


def test_containers_and_scalars():
    assert to_jsonable((1, 2)) == [1, 2]
    assert to_jsonable({3}) == [3]
    assert to_jsonable(np.float32(2.5)) == 2.5
    assert to_jsonable(np.bool_(True)) is True
    assert to_jsonable(datetime.datetime(2026, 1, 2, 3, 4)) == "2026-01-02T03:04:00"
    assert to_jsonable(None) is None
    assert to_jsonable("s") == "s"


def test_bytes_decode_without_failing_on_invalid_utf8():
    assert to_jsonable(b"ok") == "ok"
    assert to_jsonable(b"\xff\x00") == "\ufffd\x00"


def test_unknown_objects_fall_back_to_str():
    class Thing:
        def __str__(self):
            return "thing!"

    assert to_jsonable(Thing()) == "thing!"


def test_safe_json_response_renders_strict_json():
    resp = SafeJSONResponse({"v": float("nan"), "n": np.int64(7)})
    assert json.loads(resp.body) == {"v": None, "n": 7}


def test_sse_frames_event_and_json_data():
    frame = sse("token", {"x": float("nan"), "y": 1})
    assert frame["event"] == "token"
    assert json.loads(frame["data"]) == {"x": None, "y": 1}


def test_api_config_defaults():
    assert CONFIG.api.max_upload_mb == 1024
    assert CONFIG.api.session_root.endswith("eda_agent_sessions")
