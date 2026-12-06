"""Deterministic checks on query results (run before asking the LLM to verify)."""

from __future__ import annotations

import re
from typing import Any

from tools.base_tool import ToolOutput, timed_tool
from tools.registry import ToolRegistry

_TOP_N_RE = re.compile(r"\b(?:top|first|best|bottom|worst)\s+(\d+)\b", re.IGNORECASE)


@timed_tool("check_results")
def _check(question: str, rows: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    # "Top 5 ..." should not return 50 rows.
    m = _TOP_N_RE.search(question)
    if m and len(rows) > int(m.group(1)):
        issues.append(f"Question asks for {m.group(1)} rows but query returned {len(rows)}")

    if rows:
        # A column that is NULL for every row usually means a bad join or wrong column.
        for col in columns:
            if all(r.get(col) is None for r in rows):
                issues.append(f"Column '{col}' is NULL in every row (possible bad join)")
        # Exact duplicate rows often indicate a join fan-out.
        if len(rows) > 1:
            unique = {tuple(sorted((k, str(v)) for k, v in r.items())) for r in rows}
            if len(unique) < len(rows):
                warnings.append(f"{len(rows) - len(unique)} duplicate rows (possible join fan-out)")
    else:
        warnings.append("Query returned no rows")

    return {"issues": issues, "warnings": warnings, "row_count": len(rows)}


def check_results(question: str, rows: list[dict[str, Any]], columns: list[str]) -> ToolOutput:
    out = _check(question, rows, columns)
    if out.success and out.data and out.data["issues"]:
        out.success = False
        out.error = "; ".join(out.data["issues"])
    return out


@timed_tool("format_results")
def format_results(rows: list[dict[str, Any]], max_display: int = 20) -> dict[str, Any]:
    return {
        "display_rows": rows[:max_display],
        "total_rows": len(rows),
        "truncated": len(rows) > max_display,
    }


registry = ToolRegistry()
registry.register("check_results", check_results, "Heuristic sanity checks on a result set.")
registry.register("format_results", format_results, "Truncate rows for display.")
