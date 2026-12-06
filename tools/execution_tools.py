"""SQL validation and execution tools."""

from __future__ import annotations

from typing import Any, Optional

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError
from sqlglot.optimizer.qualify import qualify

from config.settings import get_settings
from database.engine import execute_read_only, get_engine
from database.safety import validate_sql_safety
from tools.base_tool import ToolOutput, timed_tool
from tools.registry import ToolRegistry


@timed_tool("execute_query")
def _execute(sql: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    is_safe, reason = validate_sql_safety(sql)
    if not is_safe:
        raise PermissionError(f"Safety violation: {reason}")
    result = execute_read_only(sql, params)
    return {
        "rows": result.rows,
        "columns": result.columns,
        "row_count": len(result.rows),
        "truncated": result.truncated,
    }


def execute_query(sql: str, params: Optional[dict[str, Any]] = None) -> ToolOutput:
    """Run a read-only query (safety-checked, row-capped, time-limited)."""
    return _execute(sql, params)


def _schema_mapping(schema_context: dict[str, Any]) -> dict[str, dict[str, str]]:
    return {
        table: {c["name"]: c.get("type", "TEXT") for c in info.get("columns", [])}
        for table, info in schema_context.items()
    }


def check_schema_references(sql: str, schema_context: dict[str, Any]) -> list[str]:
    """Deterministically check that every table and column referenced exists.

    Catches the most common text-to-SQL failure (hallucinated identifiers) without spending
    an LLM call or a database round-trip.
    """
    if not schema_context:
        return []
    dialect = get_settings().dialect
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except ParseError as exc:
        return [f"Parse error: {str(exc).splitlines()[0]}"]

    known_tables = {t.lower() for t in schema_context}
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    issues = []
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in known_tables and name not in cte_names:
            issues.append(f"Unknown table: {table.name}")
    if issues:
        return sorted(set(issues))

    try:
        qualify(tree, schema=_schema_mapping(schema_context), dialect=dialect,
                validate_qualify_columns=True)
    except OptimizeError as exc:
        issues.append(str(exc).split(". Line:")[0])
    except Exception:  # noqa: BLE001 - optimizer edge cases must not block a valid query
        pass
    return issues


@timed_tool("validate_sql")
def _validate(sql: str, schema_context: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    is_safe, reason = validate_sql_safety(sql)
    if not is_safe:
        return {"syntax_ok": False, "safe": False, "errors": [f"Safety: {reason}"]}
    schema_errors = check_schema_references(sql, schema_context or {})
    return {"syntax_ok": True, "safe": True, "errors": schema_errors}


def validate_sql_syntax(sql: str, schema_context: Optional[dict[str, Any]] = None) -> ToolOutput:
    """Parse + safety + schema-reference check. ``success`` is False if any check fails."""
    out = _validate(sql, schema_context)
    if out.success and out.data and out.data["errors"]:
        out.success = False
        out.error = "; ".join(out.data["errors"])
    return out


@timed_tool("explain_query")
def explain_query(sql: str) -> dict[str, Any]:
    """Return the database's query plan without executing the query."""
    is_safe, reason = validate_sql_safety(sql)
    if not is_safe:
        raise PermissionError(f"Safety violation: {reason}")
    prefix = "EXPLAIN QUERY PLAN" if get_engine().dialect.name == "sqlite" else "EXPLAIN"
    result = execute_read_only(f"{prefix} {sql.rstrip().rstrip(';')}")
    return {"plan": result.rows}


registry = ToolRegistry()
registry.register("execute_query", execute_query, "Execute a read-only SQL query.")
registry.register("validate_sql", validate_sql_syntax, "Check syntax, safety and identifiers.")
registry.register("explain_query", explain_query, "Show the query plan without running it.")
