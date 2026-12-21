"""
Profiling engine. DuckDB does all the work out-of-core - we never pull the
full file into pandas. Only a reservoir sample (small, fixed size) ever
becomes an in-memory DataFrame.
"""
import os
import duckdb
from traccia import observe

from .data_context import DataContextObject, ColumnProfile
from ..config import CONFIG

NUMERIC_TYPES = {
    "BIGINT", "DOUBLE", "INTEGER", "FLOAT", "HUGEINT", "SMALLINT",
    "TINYINT", "DECIMAL", "UBIGINT", "UINTEGER", "USMALLINT", "UTINYINT", "REAL",
}

# Maximum columns per profiling query. Wider datasets are batched to avoid
# overwhelming DuckDB's SQL parser/planner (500 cols × 7 exprs = 3500 select
# items — well within limits; 5000 cols × 7 = 35000 is not).
MAX_COLUMNS_PER_QUERY = 500


def _sql_path(path: str) -> str:
    """`path` as the body of a single-quoted DuckDB string literal."""
    # Normalize backslashes to forward slashes — DuckDB's SQL parser treats
    # backslashes as escape characters, which breaks Windows paths like
    # 'C:\Users\...\data.csv' (interprets \U, \d, etc. as escape sequences).
    # A quote in the path (e.g. a "Bob's data" folder) is doubled, as SQL escapes it.
    return path.replace("\\", "/").replace("'", "''")


def _read_expr(path: str) -> str:
    safe_path = _sql_path(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv", ".txt"):
        return f"read_csv_auto('{safe_path}')"
    if ext == ".parquet":
        return f"read_parquet('{safe_path}')"
    if ext == ".json":
        return f"read_json_auto('{safe_path}')"
    raise ValueError(f"Unsupported file type: {ext}")


@observe(skip_args=["con"], skip_result=True)
def profile_dataset(
    path: str,
    sample_size: int = None,
    sample_dir: str = None,
    con: "duckdb.DuckDBPyConnection | None" = None,
) -> DataContextObject:
    """
    Build a DataContextObject using a single-pass mega-query.
    Scans the dataset exactly ONCE regardless of column count.
    """
    sample_size = CONFIG.ingestion.sample_size if sample_size is None else sample_size
    sample_dir = CONFIG.ingestion.sample_dir if sample_dir is None else sample_dir
    own_con = con is None
    con = con or duckdb.connect()
    
    try:
        rel = _read_expr(path)

        schema_df = con.sql(f"DESCRIBE SELECT * FROM {rel}").df()
        n_rows = con.sql(f"SELECT COUNT(*) FROM {rel}").fetchone()[0]

        # 1. Build column metadata list
        col_meta = []
        for _, row in schema_df.iterrows():
            col, dtype = row["column_name"], row["column_type"]
            is_numeric = dtype.upper() in NUMERIC_TYPES
            col_meta.append((col, dtype, is_numeric))

        # Exact distinct counts below the threshold: HyperLogLog was off by >5% on most
        # small-file columns, which skews identifier/cardinality checks downstream.
        exact_distinct = n_rows <= CONFIG.ingestion.exact_distinct_max_rows
        distinct_fn = "COUNT(DISTINCT {})" if exact_distinct else "approx_count_distinct({})"

        # 2. Execute profiling in batches (avoids SQL explosion on wide datasets)
        all_row_data = []
        for batch_start in range(0, len(col_meta), MAX_COLUMNS_PER_QUERY):
            batch = col_meta[batch_start:batch_start + MAX_COLUMNS_PER_QUERY]
            select_exprs = []
            for col, dtype, is_numeric in batch:
                qcol = f'"{col}"'
                select_exprs.append(f"COUNT(*) FILTER (WHERE {qcol} IS NULL)")
                select_exprs.append(distinct_fn.format(qcol))
                if is_numeric:
                    select_exprs.extend([
                        f"MIN({qcol})",
                        f"MAX({qcol})",
                        f"AVG({qcol})::DOUBLE",
                        f"STDDEV({qcol})::DOUBLE",
                        f"SKEWNESS({qcol})::DOUBLE",
                    ])
            if select_exprs:
                mega_query = f"SELECT {', '.join(select_exprs)} FROM {rel}"
                batch_data = con.sql(mega_query).fetchone()
                all_row_data.extend(batch_data)

        # 3. Unpack the results into the DataContextObject
        columns: dict[str, ColumnProfile] = {}
        idx = 0
        
        for col, dtype, is_numeric in col_meta:
            null_count = all_row_data[idx]; idx += 1
            distinct_count = all_row_data[idx]; idx += 1

            prof = ColumnProfile(
                name=col,
                dtype=dtype,
                null_count=null_count,
                null_pct=(null_count / n_rows) if n_rows else 0.0,
                distinct_count=distinct_count,
                distinct_is_approx=not exact_distinct,
            )
            
            if is_numeric:
                prof.min_val = all_row_data[idx]; idx += 1
                prof.max_val = all_row_data[idx]; idx += 1
                prof.mean = all_row_data[idx]; idx += 1
                prof.std = all_row_data[idx]; idx += 1
                prof.skew = all_row_data[idx]; idx += 1

            columns[col] = prof

        # 4. Generate the Reservoir Sample
        os.makedirs(sample_dir, exist_ok=True)
        sample_path = os.path.join(sample_dir, f"{os.path.basename(path)}.sample.parquet")
        effective_sample = min(sample_size, n_rows) if n_rows else sample_size
        
        if effective_sample > 0:
            safe_sample_path = _sql_path(sample_path)
            con.sql(
                f"COPY (SELECT * FROM {rel} USING SAMPLE {effective_sample} ROWS (reservoir)) "
                f"TO '{safe_sample_path}' (FORMAT PARQUET)"
            )
        else:
            sample_path = None

        dco = DataContextObject(
            source_name=path,
            n_rows=n_rows,
            n_cols=len(columns),
            columns=columns,
            reservoir_sample_path=sample_path,
        )

        if n_rows == 0:
            dco.add_flag("empty_dataset", "critical", "Dataset has zero rows.")
        for col, prof in columns.items():
            if prof.null_pct >= 0.99:
                dco.add_flag("near_empty_column", "warning", f"{prof.null_pct:.1%} null", column=col)
            if prof.distinct_count == 1:
                dco.add_flag("constant_column", "info", "Only one distinct value", column=col)

        return dco
        
    finally:
        if own_con:
            con.close()

def query_full_data(path: str, sql_select_clause: str, con: "duckdb.DuckDBPyConnection | None" = None):
    """
    Push an aggregation/query down to DuckDB against the FULL file - never
    pulls the whole file into Python. sql_select_clause should reference
    the table as `t`, e.g. "region, SUM(revenue) FROM t GROUP BY region".
    Returns a pandas DataFrame (expected to be small - aggregated/grouped results).
    """
    own_con = con is None
    con = con or duckdb.connect()
    try:
        rel = _read_expr(path)
        query = f"SELECT {sql_select_clause.replace('FROM t', f'FROM {rel} AS t')}"
        return con.sql(query).df()
    finally:
        if own_con:
            con.close()


def get_class_counts(path: str, column: str, con: "duckdb.DuckDBPyConnection | None" = None) -> dict:
    """Full, exact value_counts on one column via DuckDB - used by the target health audit."""
    own_con = con is None
    con = con or duckdb.connect()
    try:
        rel = _read_expr(path)
        df = con.sql(f'SELECT "{column}" AS v, COUNT(*) AS c FROM {rel} WHERE "{column}" IS NOT NULL GROUP BY "{column}"').df()
        return dict(zip(df["v"], df["c"]))
    finally:
        if own_con:
            con.close()
