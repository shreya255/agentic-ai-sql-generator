"""Execution: run validated SQL through the read-only, time-limited executor tool."""

from __future__ import annotations

from typing import Any, Optional

from tools.base_tool import ToolOutput
from tools.execution_tools import execute_query


def execute_sql(sql: str, params: Optional[dict[str, Any]] = None) -> ToolOutput:
    return execute_query(sql, params)
