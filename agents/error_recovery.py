"""Error recovery: turn a concrete failure (DB error, unknown column...) into a fix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from agents.generator_agent import extract_sql
from agents.prompts import ERROR_RECOVERY_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json


@dataclass
class RecoveryResult:
    corrected_sql: Optional[str]
    root_cause: str


def classify_error(message: str) -> str:
    """Coarse error taxonomy, recorded in the trace and useful for analytics on failures."""
    m = message.lower()
    if "safety" in m or "forbidden" in m or "not allowed" in m:
        return "safety_violation"
    if "unknown table" in m or "no such table" in m:
        return "unknown_table"
    if "column" in m and ("unknown" in m or "could not be resolved" in m or "no such" in m):
        return "unknown_column"
    if "ambiguous" in m:
        return "ambiguous_column"
    if "syntax" in m or "parse" in m:
        return "syntax_error"
    if "timeout" in m or "interrupted" in m:
        return "timeout"
    return "other"


def recover_from_error(
    question: str,
    failed_sql: str,
    error_message: str,
    schema_text: str,
    llm: LLMProvider,
) -> RecoveryResult:
    prompt = (
        f"Question: {question}\n\nFailed SQL:\n{failed_sql}\n\n"
        f"Error ({classify_error(error_message)}): {error_message}\n\nSchema:\n{schema_text}"
    )
    response = llm.generate(
        prompt=prompt, system_prompt=ERROR_RECOVERY_SYSTEM_PROMPT, purpose="recover"
    )
    data = extract_json(response.content) or {}
    corrected = extract_sql(response.content, key="corrected_sql")
    if corrected and corrected.strip() == failed_sql.strip():
        corrected = None  # a "fix" identical to the failure is no fix
    return RecoveryResult(
        corrected_sql=corrected,
        root_cause=str(data.get("root_cause") or data.get("explanation") or "Unknown"),
    )
