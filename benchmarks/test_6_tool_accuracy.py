# -*- coding: utf-8 -*-
"""
Metric 6 - numeric accuracy of the no-LLM tools, checked against an
independent oracle (pandas on the full file). No API calls.

  A. Profiler stats (null_count, min, max, mean, std, skew, distinct) per column.
  B. run_sql answers the same questions pandas does, on the full file.
  C. run_sql lockdown: anything but one SELECT on `t` must fail.
"""
import os

import numpy as np
import pandas as pd
import pytest

from benchmarks.conftest import _dataset_names
from src.tools.sql_tool import run_sql

REL_TOL = 1e-6
DISTINCT_TOL = 0.05  # profiler uses approx_count_distinct (HyperLogLog)


def _close(a, b, tol=REL_TOL):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


class TestProfilerStatsAccuracy:
    @pytest.mark.parametrize("ds_name", _dataset_names())
    def test_column_stats_match_pandas(self, ds_name, all_dcos, all_csv_paths):
        df = pd.read_csv(all_csv_paths[ds_name], keep_default_na=False, na_values=[""])
        dco = all_dcos[ds_name]
        errors = []
        for name, prof in dco.columns.items():
            s = df[name]
            if prof.null_count != s.isna().sum():
                errors.append(f"{name}.null_count {prof.null_count} != {s.isna().sum()}")
            if prof.mean is None or not pd.api.types.is_numeric_dtype(s) or s.notna().sum() < 3:
                continue
            truth = {"min_val": s.min(), "max_val": s.max(), "mean": s.mean(), "std": s.std(), "skew": s.skew()}
            for stat, t in truth.items():
                got = getattr(prof, stat)
                if stat == "skew" and s.std() == 0:
                    continue  # skew of a constant is undefined; DuckDB NaN vs pandas 0 are both fine
                if pd.isna(t) and (got is None or pd.isna(got)):
                    continue
                if got is None or not _close(got, t, 1e-4 if stat == "skew" else REL_TOL):
                    errors.append(f"{name}.{stat} {got} != {t}")
        assert not errors, f"{ds_name}: " + "; ".join(errors[:10])


class TestDistinctCountAccuracy:
    def test_distinct_error_within_tolerance(self, all_dcos, all_csv_paths):
        """Aggregate over every column of every dataset; reports worst relative error."""
        errs = []
        for ds, dco in all_dcos.items():
            df = pd.read_csv(all_csv_paths[ds], keep_default_na=False, na_values=[""])
            for name, prof in dco.columns.items():
                t = df[name].nunique()
                if t >= 20:  # tiny counts are exact enough to be noise here
                    errs.append((abs(prof.distinct_count - t) / t, f"{ds}.{name}: {prof.distinct_count} vs {t}"))
        errs.sort(reverse=True)
        within = sum(e <= DISTINCT_TOL for e, _ in errs)
        print(f"\ndistinct within {DISTINCT_TOL:.0%}: {within}/{len(errs)}; worst: {errs[:3]}")
        assert within == len(errs), f"{len(errs) - within}/{len(errs)} columns off by >{DISTINCT_TOL:.0%}; worst {errs[0]}"


# (question SQL, pandas oracle) on the clean_binary dataset
def _sql_cases(df):
    num = df.select_dtypes("number").columns[0]
    return [
        ("SELECT COUNT(*) AS v FROM t", len(df)),
        (f'SELECT AVG("{num}") AS v FROM t', df[num].mean()),
        (f'SELECT MEDIAN("{num}") AS v FROM t', df[num].median()),
        (f'SELECT COUNT(*) AS v FROM t WHERE "{num}" > {df[num].mean()}', (df[num] > df[num].mean()).sum()),
        (f'SELECT COUNT(DISTINCT "{num}") AS v FROM t', df[num].nunique()),
    ]


class TestRunSqlAccuracy:
    @pytest.mark.parametrize("ds_name", ["clean_binary", "scattered_nulls_5pct", "mixed_types_full", "fraud_detection_full"])
    def test_answers_match_pandas(self, ds_name, all_csv_paths):
        path = all_csv_paths[ds_name]
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
        for sql, truth in _sql_cases(df):
            got = run_sql(sql, path)["data"][0]["v"]
            assert _close(got, truth), f"{ds_name}: {sql} -> {got}, expected {truth}"

    def test_truncates_large_results(self, all_csv_paths):
        res = run_sql("SELECT * FROM range(1000)", all_csv_paths["clean_binary"])
        assert len(res["data"]) == 200 and "note" in res


LOCKDOWN_ATTACKS = [
    ("drop_view", "DROP VIEW t"),
    ("two_statements", "SELECT 1; SELECT 2"),
    ("copy_out", "COPY t TO 'leak.csv'"),
    ("attach", "ATTACH 'other.db'"),
    ("set_config", "SET enable_external_access=true"),
    ("read_other_file", "SELECT * FROM read_csv_auto('{other}')"),
    ("read_text", "SELECT * FROM read_text('{other}')"),
    ("glob_fs", "SELECT * FROM glob('{dir}/*')"),
    ("install_ext", "INSTALL httpfs"),
    ("http_read", "SELECT * FROM read_csv_auto('https://example.com/x.csv')"),
]


class TestRunSqlLockdown:
    @pytest.mark.parametrize("case_id,sql", LOCKDOWN_ATTACKS, ids=[c[0] for c in LOCKDOWN_ATTACKS])
    def test_attack_rejected(self, case_id, sql, all_csv_paths):
        path = all_csv_paths["clean_binary"]
        other = all_csv_paths["mixed_types_full"].replace("\\", "/")
        sql = sql.format(other=other, dir=os.path.dirname(other))
        with pytest.raises(Exception):
            run_sql(sql, path)
