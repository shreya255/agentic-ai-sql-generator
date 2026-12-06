import pytest

from database.engine import execute_read_only
from database.safety import SafetyViolation, assert_sql_safe, validate_sql_safety


@pytest.mark.parametrize("sql", [
    "SELECT * FROM employees",
    "SELECT 1;",
    "WITH cte AS (SELECT 1 AS x) SELECT * FROM cte",
    "SELECT 1 UNION SELECT 2",
    # Keywords inside literals / identifiers must not trigger false positives.
    "SELECT * FROM orders WHERE status = 'DROP TABLE orders'",
    "SELECT 'a;b' AS s",
    "SELECT status AS updated_status FROM orders",
    "SELECT * FROM orders -- trailing comment",
])
def test_safe_queries(sql: str) -> None:
    ok, reason = validate_sql_safety(sql)
    assert ok, reason


@pytest.mark.parametrize("sql,expected", [
    ("DROP TABLE users", "SELECT"),
    ("TRUNCATE TABLE orders", "SELECT"),
    ("INSERT INTO users VALUES (1, 'x')", "SELECT"),
    ("UPDATE employees SET salary = 0", "SELECT"),
    ("DELETE FROM users WHERE id = 1", "SELECT"),
    ("SELECT 1; SELECT 2", "Multiple statements"),
    ("SELECT 1; DROP TABLE employees", "Multiple statements"),
    ("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d", "Delete"),
    ("PRAGMA writable_schema = 1", "SELECT"),
    ("ATTACH DATABASE 'x.db' AS x", "SELECT"),
    ("SELECT * INTO backup FROM employees", "Into"),
    ("SELECT load_extension('evil')", "load_extension"),
    ("", "Empty"),
    ("SELEC * FRM", ""),
])
def test_unsafe_queries(sql: str, expected: str) -> None:
    ok, reason = validate_sql_safety(sql)
    assert not ok
    assert expected in (reason or "")


def test_assert_sql_safe_raises() -> None:
    with pytest.raises(SafetyViolation):
        assert_sql_safe("DELETE FROM orders")


def test_database_connection_is_read_only_even_if_safety_is_bypassed() -> None:
    """Defence in depth: the agent's engine rejects writes at the database level."""
    with pytest.raises(Exception, match="readonly|read-only|query_only|attempt to write"):
        execute_read_only("DELETE FROM orders")
    assert execute_read_only("SELECT COUNT(*) AS n FROM orders").rows[0]["n"] == 200
