# -*- coding: utf-8 -*-
"""Shared fixtures for the EDA Agent test suite."""
import os
import sys
import pytest
import pandas as pd

# Ensure project root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.ingestion.data_context import DataContextObject, ColumnProfile, TargetStatus, Flag
from src.ingestion.profiler import profile_dataset


@pytest.fixture(autouse=True)
def _no_tracing(monkeypatch):
    """Keep tests from exporting traces: `create_app` calls `init_tracing`, which
    is a no-op without the key (load_dotenv already ran, so removing it suffices)."""
    monkeypatch.delenv("TRACCIA_API_KEY", raising=False)


@pytest.fixture
def sample_csv(tmp_path):
    """Creates a small CSV with mixed types (numeric, categorical, binary target)."""
    df = pd.DataFrame({
        "id": range(1, 101),
        "age": [25, 30, 35, 40, 45] * 20,
        "salary": [50000.0 + i * 100 for i in range(100)],
        "category": (["A", "B", "C", "D"] * 25),
        "country": [f"Country_{i % 50}" for i in range(100)],
        "is_fraud": ([0] * 96 + [1] * 4),  # 4% positive - sparse binary
        "target": (["yes", "no"] * 50),
    })
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def sample_dco(sample_csv, tmp_path):
    """Profiles the sample CSV and returns a DataContextObject."""
    return profile_dataset(sample_csv, sample_dir=str(tmp_path / "samples"))


@pytest.fixture
def minimal_dco():
    """Creates a minimal DCO from hand-built ColumnProfiles (no disk I/O)."""
    columns = {
        "user_id": ColumnProfile(name="user_id", dtype="BIGINT", null_count=0, null_pct=0.0, distinct_count=1000),
        "age": ColumnProfile(name="age", dtype="INTEGER", null_count=5, null_pct=0.05, distinct_count=50, mean=35.0, std=10.0, skew=0.3),
        "salary": ColumnProfile(name="salary", dtype="DOUBLE", null_count=0, null_pct=0.0, distinct_count=800, mean=60000.0, std=15000.0, skew=2.5),
        "category": ColumnProfile(name="category", dtype="VARCHAR", null_count=0, null_pct=0.0, distinct_count=4),
        "notes": ColumnProfile(name="notes", dtype="VARCHAR", null_count=900, null_pct=0.9, distinct_count=50),
        "is_fraud": ColumnProfile(name="is_fraud", dtype="INTEGER", null_count=0, null_pct=0.0, distinct_count=2),
        "target": ColumnProfile(name="target", dtype="VARCHAR", null_count=0, null_pct=0.0, distinct_count=2),
    }
    return DataContextObject(
        source_name="test_data.csv",
        n_rows=1000,
        n_cols=len(columns),
        columns=columns,
    )


@pytest.fixture
def mock_llm_fn():
    """Returns a lambda that returns canned text for LLM mocks."""
    return lambda prompt: "Mocked LLM response for testing."


@pytest.fixture
def mock_search_fn():
    """Returns a lambda that returns canned search results."""
    return lambda query: "Mocked search result: dataset from Kaggle competition."
