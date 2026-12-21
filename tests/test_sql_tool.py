import pytest

from src.agent.tool_adapter import build_tools_for_session
from src.tools.sql_tool import MAX_ROWS, run_sql


def test_counts_every_row(sample_dco):
    out = run_sql("SELECT COUNT(*) AS n FROM t", sample_dco.source_name)
    assert out["type"] == "table"
    assert out["data"] == [{"n": sample_dco.n_rows}]


def test_result_is_capped_and_flagged(sample_dco):
    out = run_sql("SELECT * FROM range(1000)", sample_dco.source_name)
    assert len(out["data"]) == MAX_ROWS
    assert "truncated" in out["note"]


@pytest.mark.parametrize("sql", [
    "SELECT 1; SELECT 2",
    "COPY t TO 'x.csv'",
    "DROP VIEW t",
    "SELECT * FROM read_csv_auto('C:/Windows/win.ini')",
    "SET enable_external_access=true",
])
def test_rejects_anything_but_a_select_on_t(sql, sample_dco):
    with pytest.raises(Exception):
        run_sql(sql, sample_dco.source_name)


def test_tool_is_opt_in_and_returns_summary_plus_artifact(sample_dco):
    assert not any(t.name == "run_sql" for t in build_tools_for_session(sample_dco))
    tool = next(t for t in build_tools_for_session(sample_dco, sql_path=sample_dco.source_name) if t.name == "run_sql")
    msg = tool.invoke({"type": "tool_call", "id": "c1", "name": "run_sql", "args": {"sql": "SELECT COUNT(*) AS n FROM t"}})
    assert msg.artifact["data"] == [{"n": sample_dco.n_rows}]
    assert str(sample_dco.n_rows) in msg.content
