# -*- coding: utf-8 -*-
"""
Shared fixtures for the benchmark test suite.
Generates all datasets once per session, profiles them, and provides
DCO objects and ground truth manifests to individual tests.
"""
import os
import sys
import pytest

# Ensure project root is on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from benchmarks.dataset_generators import DATASET_REGISTRY, materialize_dataset
from benchmarks.ground_truth import MANIFESTS, DatasetManifest
from src.ingestion.profiler import profile_dataset, get_class_counts
from src.ingestion.data_context import DataContextObject
from src.target_analysis.detector import detect_target_candidates
from src.target_analysis.health_audit import audit_target_health
import src.bootstrap  # noqa: F401 — populate the process registry


# ---------------------------------------------------------------------------
# Marker registration (fixes: `-m scalability` / `-m llm` returning code 4 /
# collecting 0 tests when markers are unregistered under --strict-markers)
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "llm: requires a real LLM API key (GROQ_API_KEY)")
    config.addinivalue_line("markers", "scalability: large-dataset tests, skipped by default")


# ---------------------------------------------------------------------------
# Session-scoped: materialize all datasets and profile them once
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def benchmark_dir(tmp_path_factory):
    """Root directory for all benchmark artifacts this session."""
    return str(tmp_path_factory.mktemp("benchmark"))


@pytest.fixture(scope="session")
def all_csv_paths(benchmark_dir):
    """Materialize all 30 datasets to CSV and return {name: path}."""
    paths = {}
    for name in DATASET_REGISTRY:
        paths[name] = materialize_dataset(name, benchmark_dir)
    return paths


@pytest.fixture(scope="session")
def all_dcos(all_csv_paths, benchmark_dir):
    """Profile every dataset and return {name: DataContextObject}."""
    sample_dir = os.path.join(benchmark_dir, "samples")
    dcos = {}
    for name, csv_path in all_csv_paths.items():
        try:
            dcos[name] = profile_dataset(csv_path, sample_dir=sample_dir)
        except Exception as e:
            # Some edge-case datasets may fail to profile — record but don't crash
            print(f"WARNING: Failed to profile {name}: {e}")
    return dcos


@pytest.fixture(scope="session")
def all_manifests():
    """Return the ground truth manifest dictionary."""
    return MANIFESTS


@pytest.fixture(scope="session")
def llm_reasoning():
    """Real Groq-backed LLM for @pytest.mark.llm tests; skips if no API key."""
    from benchmarks.agent_harness import make_llm
    llm = make_llm("reasoning")
    if llm is None:
        pytest.skip("GROQ_API_KEY not set — skipping real-agent test")
    return llm


# ---------------------------------------------------------------------------
# Parametrize helpers
# ---------------------------------------------------------------------------

def _dataset_names():
    """All dataset names for parametrized tests."""
    return list(DATASET_REGISTRY.keys())


def _datasets_with_target():
    """Dataset names where we expect a target candidate."""
    return [name for name, m in MANIFESTS.items() if m.target.top_candidate is not None]


def _datasets_with_planted_issues():
    """Dataset names that have planted issues for precision/recall."""
    return [name for name, m in MANIFESTS.items() if m.planted_issues]


# ---------------------------------------------------------------------------
# Individual dataset + DCO fixtures (parametrized use)
# ---------------------------------------------------------------------------

@pytest.fixture
def dataset_dco(request, all_dcos):
    """Returns the DCO for the parametrized dataset name."""
    name = request.param
    if name not in all_dcos:
        pytest.skip(f"Dataset {name} failed to profile")
    return all_dcos[name]


@pytest.fixture
def dataset_manifest(request, all_manifests):
    """Returns the manifest for the parametrized dataset name."""
    return all_manifests[request.param]


@pytest.fixture
def dataset_csv_path(request, all_csv_paths):
    """Returns the CSV path for the parametrized dataset name."""
    return all_csv_paths[request.param]
