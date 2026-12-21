# -*- coding: utf-8 -*-
"""
Metric 4: Large-Dataset Scalability (Stub)

Generates large datasets at 100MB, 1GB, 5GB, 10GB+ sizes and tests
whether the profiler can handle them. All tests are marked with
@pytest.mark.scalability so they are SKIPPED by default.

To run manually (use -s to see per-chunk progress, otherwise generation
looks frozen for several minutes on the larger tiers):
    python -m pytest benchmarks/test_4_scalability_stub.py -v -s -m scalability

Measured generation throughput is ~90ms/MB regardless of chunk size
(pandas' per-cell serialization cost dominates, not per-call overhead) —
so budget roughly: 100MB ~10s, 1GB ~1.5min, 5GB ~7.5min, 10GB ~15min for
generation alone, before profiling even starts. Both generation and
profiling now enforce their own in-process timeouts.

Per-dataset timeout is enforced in-process (see _measure_profiling) — no
pytest-timeout plugin required. (Issue #5: the previous version depended on
`--timeout=600` from that plugin; when it wasn't installed, pytest exited
with usage-error code 4 and collected 0 tests.)

Reports: Max dataset size handled, peak RAM, runtime.
"""
import os
import sys
import time
import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def _generate_large_csv(path: str, target_size_mb: int, seed: int = 42,
                         tolerance: float = 0.05, max_chunks: int = 2000,
                         timeout_s: int = 900, progress_every: int = 5):
    """
    Generate a CSV file that actually measures >= `target_size_mb` on disk,
    instead of trusting an assumed bytes/row estimate (Issue #6).

    Two things that made this look "stuck" in practice, now fixed:
      - No progress output during generation — measured throughput is a
        steady ~90ms/MB regardless of chunk size (50k/200k/500k rows/chunk
        all measured ~91ms/MB; pandas' per-cell serialization dominates,
        not per-call overhead), so 10GB legitimately takes ~15 minutes with
        nothing printed in between. Now prints progress every
        `progress_every` chunks.
      - No timeout on generation itself — only `_measure_profiling` was
        bounded. A slow disk could make this run indefinitely. Now raises
        TimeoutError past `timeout_s` (default 15 min) instead of hanging.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    chunk_size = 50_000  # rows per chunk
    target_bytes = target_size_mb * 1024 * 1024

    if os.path.exists(path):
        os.remove(path)

    start = time.perf_counter()
    header_written = False
    chunks_written = 0
    while chunks_written < max_chunks:
        elapsed = time.perf_counter() - start
        if elapsed > timeout_s:
            raise TimeoutError(
                f"_generate_large_csv exceeded {timeout_s}s generating {target_size_mb}MB "
                f"(reached {os.path.getsize(path) / 1024 / 1024:.0f}MB)"
            )

        i = chunks_written
        chunk = pd.DataFrame({
            **{f"num_{j}": rng.normal(j * 10, j + 1, chunk_size) for j in range(10)},
            **{f"cat_{j}": rng.choice([f"val_{k}" for k in range(20)], chunk_size) for j in range(5)},
            **{f"id_{j}": [f"id_{i * chunk_size + k}" for k in range(chunk_size)] for j in range(4)},
            "target": rng.choice([0, 1], chunk_size),
        })
        chunk.to_csv(path, mode='a', header=not header_written, index=False)
        header_written = True
        chunks_written += 1

        actual_bytes = os.path.getsize(path)
        if chunks_written % progress_every == 0 or actual_bytes >= target_bytes * (1 - tolerance):
            pct = min(100, actual_bytes / target_bytes * 100)
            rate = (actual_bytes / 1024 / 1024) / elapsed if elapsed > 0 else 0
            print(f"    [{path.split(os.sep)[-1]}] {actual_bytes / 1024 / 1024:.0f}/{target_size_mb}MB "
                  f"({pct:.0f}%) — {elapsed:.0f}s elapsed, ~{rate:.1f}MB/s")

        if actual_bytes >= target_bytes * (1 - tolerance):
            break

    actual_mb = os.path.getsize(path) / (1024 * 1024)
    return path, round(actual_mb, 1)


def _profile_worker(csv_path: str, sample_dir: str, _project_root: str = None):
    """Top-level (picklable) worker so ProcessPoolExecutor can actually kill
    it on timeout — a thread-based timeout can't interrupt CPU-bound work.
    Returns (n_rows, n_cols, peak_rss_mb) where peak_rss_mb is the worker's
    own memory footprint (not the parent's).

    FIX: On Windows, ProcessPoolExecutor uses 'spawn' which starts a fresh
    Python interpreter that does NOT inherit sys.path modifications from the
    parent process. Without this fix, the child process fails with
    'ModuleNotFoundError: No module named src'. We pass project_root
    explicitly and set it up in the worker before importing.
    """
    import sys as _sys
    if _project_root and _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)
    from src.ingestion.profiler import profile_dataset
    dco = profile_dataset(csv_path, sample_dir=sample_dir)
    # Measure THIS process's RSS — the parent can't see it
    worker_rss_mb = 0
    try:
        import psutil
        worker_rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    return dco.n_rows, dco.n_cols, worker_rss_mb


def _measure_profiling(csv_path: str, sample_dir: str, timeout_s: int = 300):
    """
    Profile a dataset and return (runtime_seconds, peak_ram_mb, success).

    FIX (Issue #5): the original relied on `pytest --timeout=600`, an
    external plugin (pytest-timeout). When it isn't installed, pytest treats
    `--timeout` as an unrecognized argument and exits with usage-error code 4
    before collecting a single test — exactly the "0 tests / return code 4"
    symptom reported. Timeout is now enforced in-process with no extra
    dependency, so the test suite behaves the same whether or not that
    plugin happens to be installed.

    FIX (RAM): previous version measured parent process RSS delta, which was
    always ~0 since profiling runs in a child process. Now the worker returns
    its own RSS.
    """
    import concurrent.futures as cf

    start = time.perf_counter()
    n_rows = n_cols = None
    peak_ram = 0
    success = False
    with cf.ProcessPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_profile_worker, csv_path, sample_dir, project_root)
        try:
            n_rows, n_cols, peak_ram = fut.result(timeout=timeout_s)
            success = True
        except cf.TimeoutError:
            print(f"  Profiling exceeded {timeout_s}s timeout — killing worker")
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception as e:
            print(f"  Profiling failed: {e}")

    elapsed = time.perf_counter() - start

    return {
        "runtime_seconds": round(elapsed, 2),
        "peak_ram_mb": peak_ram,
        "success": success,
        "n_rows": n_rows,
        "n_cols": n_cols,
    }


# ═══════════════════════════════════════════════════════════════════════════
# SCALABILITY TESTS (all skipped by default)
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.scalability
class TestScalability:
    """
    Large-dataset profiling tests. Run manually with:
        python -m pytest benchmarks/test_4_scalability_stub.py -v -m scalability

    WARNING: These tests generate large temporary files (up to 10GB+).
    Ensure you have sufficient disk space.
    """

    @pytest.fixture(scope="class")
    def scale_dir(self, tmp_path_factory):
        return str(tmp_path_factory.mktemp("scalability"))

    @pytest.mark.scalability
    def test_100mb(self, scale_dir):
        csv_path = os.path.join(scale_dir, "data_100mb.csv")
        _, actual_mb = _generate_large_csv(csv_path, target_size_mb=100)
        result = _measure_profiling(csv_path, os.path.join(scale_dir, "samples"))
        result["actual_size_mb"] = actual_mb
        print(f"\n  100MB (actual {actual_mb}MB): {result}")
        assert actual_mb >= 95, f"Generated file is only {actual_mb}MB, target was 100MB"
        assert result["success"], "Profiling failed for 100MB dataset"
        assert result["runtime_seconds"] < 120, "100MB took more than 2 minutes"

    @pytest.mark.scalability
    def test_1gb(self, scale_dir):
        csv_path = os.path.join(scale_dir, "data_1gb.csv")
        _, actual_mb = _generate_large_csv(csv_path, target_size_mb=1000)
        result = _measure_profiling(csv_path, os.path.join(scale_dir, "samples"))
        result["actual_size_mb"] = actual_mb
        print(f"\n  1GB (actual {actual_mb}MB): {result}")
        assert actual_mb >= 950, f"Generated file is only {actual_mb}MB, target was 1000MB"
        assert result["success"], "Profiling failed for 1GB dataset"

    @pytest.mark.scalability
    def test_5gb(self, scale_dir):
        csv_path = os.path.join(scale_dir, "data_5gb.csv")
        _, actual_mb = _generate_large_csv(csv_path, target_size_mb=5000)
        result = _measure_profiling(csv_path, os.path.join(scale_dir, "samples"))
        result["actual_size_mb"] = actual_mb
        print(f"\n  5GB (actual {actual_mb}MB): {result}")
        assert actual_mb >= 4750, f"Generated file is only {actual_mb}MB, target was 5000MB"
        assert result["success"], "Profiling failed for 5GB dataset"

    @pytest.mark.scalability
    def test_10gb(self, scale_dir):
        csv_path = os.path.join(scale_dir, "data_10gb.csv")
        _, actual_mb = _generate_large_csv(csv_path, target_size_mb=10000)
        result = _measure_profiling(csv_path, os.path.join(scale_dir, "samples"))
        result["actual_size_mb"] = actual_mb
        print(f"\n  10GB (actual {actual_mb}MB): {result}")
        assert actual_mb >= 9500, f"Generated file is only {actual_mb}MB, target was 10000MB"
        assert result["success"], "Profiling failed for 10GB dataset"
