"""Validation: cheap deterministic checks first, then an optional LLM logic review."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from agents.generator_agent import clean_sql
from agents.prompts import VALIDATOR_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json
from state.agent_state import ValidationCheck
from tools.execution_tools import validate_sql_syntax


@dataclass
class ValidationOutcome:
    is_valid: bool
    sql: str
    checks: list[ValidationCheck] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    revised_by_reviewer: bool = False


def _static_check(sql: str, schema: dict[str, Any]) -> tuple[bool, ValidationCheck, list[str]]:
    result = validate_sql_syntax(sql, schema)
    errors = (result.data or {}).get("errors", []) if result.data else [result.error or "invalid"]
    check = ValidationCheck(
        check_name="static_validation",
        passed=result.success,
        details=None if result.success else "; ".join(errors),
    )
    return result.success, check, list(errors)


def validate_sql(
    sql: str,
    question: str,
    schema: dict[str, Any],
    schema_text: str,
    llm: LLMProvider,
    use_llm_review: bool = True,
) -> ValidationOutcome:
    """Validate SQL. Deterministic checks (parse, safety, identifiers) gate the LLM review.

    If the reviewer proposes a correction, the correction must itself pass the static
    checks before it replaces the original - the LLM is never trusted blindly.
    """
    ok, check, errors = _static_check(sql, schema)
    outcome = ValidationOutcome(is_valid=ok, sql=sql, checks=[check], issues=errors)
    if not ok or not use_llm_review:
        return outcome

    prompt = f"Question: {question}\n\nSQL:\n{sql}\n\nSchema:\n{schema_text}"
    response = llm.generate(prompt=prompt, system_prompt=VALIDATOR_SYSTEM_PROMPT,
                            purpose="validate")
    data = extract_json(response.content)
    if data is None:  # reviewer unavailable/garbled: static checks already passed
        outcome.checks.append(ValidationCheck(check_name="llm_review", passed=True,
                                              details="Reviewer output unparseable; skipped"))
        return outcome

    if data.get("is_valid", True):
        outcome.checks.append(ValidationCheck(check_name="llm_review", passed=True))
        return outcome

    issues = [str(i) for i in data.get("issues", [])] or ["Reviewer flagged the query"]
    corrected: Optional[str] = None
    if isinstance(data.get("corrected_sql"), str) and data["corrected_sql"].strip():
        corrected = clean_sql(data["corrected_sql"])

    if corrected and corrected != sql:
        c_ok, c_check, c_errors = _static_check(corrected, schema)
        c_check.check_name = "llm_review_correction"
        outcome.checks.append(ValidationCheck(check_name="llm_review", passed=False,
                                              details="; ".join(issues)))
        outcome.checks.append(c_check)
        if c_ok:
            outcome.sql = corrected
            outcome.revised_by_reviewer = True
            return outcome
        outcome.is_valid = False
        outcome.issues = issues + c_errors
        return outcome

    outcome.is_valid = False
    outcome.issues = issues
    outcome.checks.append(ValidationCheck(check_name="llm_review", passed=False,
                                          details="; ".join(issues)))
    return outcome
