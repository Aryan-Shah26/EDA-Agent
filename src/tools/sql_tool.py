"""
Read-only SQL over the FULL dataset (not the reservoir sample). The file is
exposed as a view `t`; after that the connection is locked so a query can read
only that one file: no other paths, no COPY/ATTACH, no config changes.
"""
import threading

import duckdb
from traccia import observe

from ..ingestion.profiler import _read_expr, _sql_path

MAX_ROWS = 200
TIMEOUT_SECONDS = 15


@observe(name="run_sql", as_type="tool")
def run_sql(sql: str, path: str) -> dict:
    """Runs one SELECT against table `t` (the dataset file at `path`). Returns {"type": "table", "data": rows};
    raises ValueError for anything that is not a single SELECT."""
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW t AS SELECT * FROM {_read_expr(path)}")
        con.execute(f"SET allowed_paths=['{_sql_path(path)}']")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")

        statements = con.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only a single SELECT statement is allowed")

        timer = threading.Timer(TIMEOUT_SECONDS, con.interrupt)
        timer.start()
        try:
            df = con.sql(sql).limit(MAX_ROWS + 1).df()
        finally:
            timer.cancel()
    finally:
        con.close()

    truncated = len(df) > MAX_ROWS
    result = {"type": "table", "data": df.head(MAX_ROWS).to_dict("records"), "sql": sql}
    if truncated:
        result["note"] = f"Result truncated to the first {MAX_ROWS} rows - aggregate or add a LIMIT."
    return result
