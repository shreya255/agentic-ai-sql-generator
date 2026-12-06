"""Schema introspection tools (read-only)."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import inspect

from database.engine import execute_read_only, get_engine
from database.semantic_layer import COLUMN_DESCRIPTIONS, TABLE_DESCRIPTIONS
from tools.base_tool import ToolOutput, timed_tool
from tools.registry import ToolRegistry

# Text columns with at most this many distinct values get their values listed in the schema
# context, so the model writes ``status = 'delivered'`` rather than guessing ``'complete'``.
LOW_CARDINALITY_LIMIT = 8
_TEXT_TYPES = ("CHAR", "TEXT", "STRING", "CLOB")


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@timed_tool("list_tables")
def list_tables() -> dict[str, Any]:
    return {"tables": sorted(inspect(get_engine()).get_table_names())}


@timed_tool("describe_table")
def describe_table(table_name: str, include_values: bool = True) -> dict[str, Any]:
    inspector = inspect(get_engine())
    if table_name not in inspector.get_table_names():
        raise ValueError(f"Unknown table: {table_name}")

    pk = inspector.get_pk_constraint(table_name).get("constrained_columns", [])
    col_docs = COLUMN_DESCRIPTIONS.get(table_name, {})
    columns = []
    for col in inspector.get_columns(table_name):
        info: dict[str, Any] = {
            "name": col["name"],
            "type": str(col["type"]),
            "nullable": col.get("nullable", True),
            "primary_key": col["name"] in pk,
        }
        if col["name"] in col_docs:
            info["description"] = col_docs[col["name"]]
        if include_values and any(t in info["type"].upper() for t in _TEXT_TYPES):
            values = _low_cardinality_values(table_name, col["name"])
            if values:
                info["values"] = values
        columns.append(info)

    foreign_keys = [
        {
            "columns": fk["constrained_columns"],
            "references": f"{fk['referred_table']}({', '.join(fk['referred_columns'])})",
            "referred_table": fk["referred_table"],
        }
        for fk in inspector.get_foreign_keys(table_name)
    ]
    return {
        "table": table_name,
        "description": TABLE_DESCRIPTIONS.get(table_name, ""),
        "columns": columns,
        "primary_key": pk,
        "foreign_keys": foreign_keys,
    }


def _low_cardinality_values(table: str, column: str) -> list[str]:
    sql = (
        f"SELECT DISTINCT {_quote(column)} AS v FROM {_quote(table)} "
        f"WHERE {_quote(column)} IS NOT NULL LIMIT {LOW_CARDINALITY_LIMIT + 1}"
    )
    try:
        rows = execute_read_only(sql, max_rows=LOW_CARDINALITY_LIMIT + 1).rows
    except Exception:
        return []
    if len(rows) > LOW_CARDINALITY_LIMIT:
        return []
    return sorted(str(r["v"]) for r in rows)


@timed_tool("get_sample_data")
def get_sample_data(table_name: str, limit: int = 5) -> dict[str, Any]:
    tables = inspect(get_engine()).get_table_names()
    if table_name not in tables:  # never interpolate an unvalidated identifier
        raise ValueError(f"Unknown table: {table_name}")
    limit = max(1, min(int(limit), 50))
    result = execute_read_only(f"SELECT * FROM {_quote(table_name)} LIMIT {limit}")
    return {"columns": result.columns, "rows": result.rows}


def get_full_schema() -> ToolOutput:
    start = time.perf_counter()
    tables = list_tables()
    if not tables.success or not tables.data:
        return tables
    schema: dict[str, Any] = {}
    for tbl in tables.data["tables"]:
        desc = describe_table(tbl)
        if desc.success and desc.data:
            schema[tbl] = desc.data
    return ToolOutput(
        tool_name="get_full_schema",
        success=True,
        data=schema,
        duration_ms=(time.perf_counter() - start) * 1000,
    )


registry = ToolRegistry()
registry.register("list_tables", list_tables, "List all tables in the database.")
registry.register("describe_table", describe_table, "Columns, keys and sample values of a table.")
registry.register("get_sample_data", get_sample_data, "First N rows of a table.")
registry.register("get_full_schema", get_full_schema, "Describe every table.")
