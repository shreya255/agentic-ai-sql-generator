import pytest

from database.engine import QueryTimeoutError, execute_read_only
from tools.execution_tools import check_schema_references, execute_query, validate_sql_syntax
from tools.registry import ToolRegistry
from tools.result_tools import check_results
from tools.schema_tools import describe_table, get_full_schema, get_sample_data, list_tables


def test_row_cap_marks_truncation() -> None:
    result = execute_read_only("SELECT * FROM orders", max_rows=10)
    assert len(result.rows) == 10
    assert result.truncated is True


def test_query_timeout() -> None:
    endless = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT max(n) FROM r"
    with pytest.raises(QueryTimeoutError):
        execute_read_only(endless, timeout_seconds=0.2)


def test_colons_in_string_literals_are_not_bind_params() -> None:
    assert execute_read_only("SELECT '10:30' AS t").rows == [{"t": "10:30"}]


def test_execute_query_tool_reports_errors_as_data() -> None:
    out = execute_query("SELECT no_such_column FROM employees")
    assert out.success is False
    assert "no_such_column" in (out.error or "")
    assert "[SQL:" not in (out.error or "")  # SQLAlchemy boilerplate stripped


def test_execute_query_tool_blocks_unsafe_sql() -> None:
    out = execute_query("DROP TABLE employees")
    assert not out.success and "Safety" in (out.error or "")


def test_schema_tools() -> None:
    tables = list_tables().data["tables"]
    assert set(tables) == {"customers", "departments", "employees", "order_items", "orders",
                           "products"}
    orders = describe_table("orders").data
    status = next(c for c in orders["columns"] if c["name"] == "status")
    assert status["values"] == ["cancelled", "delivered", "pending", "shipped"]
    assert any(fk["referred_table"] == "customers" for fk in orders["foreign_keys"])
    assert len(get_full_schema().data) == 6


def test_sample_data_rejects_unknown_table() -> None:
    assert get_sample_data("employees; DROP TABLE x").success is False
    assert len(get_sample_data("employees", limit=3).data["rows"]) == 3


def test_schema_reference_check() -> None:
    schema = get_full_schema().data
    assert check_schema_references("SELECT first_name FROM employees", schema) == []
    assert check_schema_references("SELECT e.dept FROM employees e", schema) == [
        "Unknown column: dept"
    ]
    assert check_schema_references("SELECT * FROM staff", schema) == ["Unknown table: staff"]
    # CTE names are not "unknown tables".
    cte = "WITH x AS (SELECT department_id FROM employees) SELECT * FROM x"
    assert check_schema_references(cte, schema) == []


def test_validate_sql_syntax_combines_checks() -> None:
    schema = get_full_schema().data
    assert validate_sql_syntax("SELECT salary FROM employees", schema).success
    bad = validate_sql_syntax("SELECT wage FROM employees", schema)
    assert not bad.success and "wage" in (bad.error or "")


def test_check_results_heuristics() -> None:
    rows = [{"name": f"c{i}", "n": i} for i in range(10)]
    out = check_results("top 5 customers", rows, ["name", "n"])
    assert not out.success and "5" in (out.error or "")
    null_col = check_results("x", [{"a": 1, "b": None}, {"a": 2, "b": None}], ["a", "b"])
    assert not null_col.success
    empty = check_results("x", [], [])
    assert empty.success and "no rows" in empty.data["warnings"][0]


def test_registry_lists_all_tools() -> None:
    import tools  # noqa: F401

    names = {t["name"] for t in ToolRegistry().describe()}
    assert {"execute_query", "validate_sql", "list_tables", "describe_table",
            "check_results"} <= names
