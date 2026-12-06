"""Result verification: does the result plausibly answer the question?"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agents.prompts import VERIFIER_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json
from state.agent_state import ValidationCheck
from tools.result_tools import check_results


@dataclass
class VerificationOutcome:
    is_verified: bool
    confidence: float
    checks: list[ValidationCheck] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def verify_results(
    question: str,
    sql: str,
    rows: list[dict[str, Any]],
    columns: list[str],
    llm: LLMProvider,
) -> VerificationOutcome:
    heuristic = check_results(question, rows, columns)
    h_data = heuristic.data or {}
    h_issues = list(h_data.get("issues", []))
    warnings = list(h_data.get("warnings", []))
    checks = [ValidationCheck(check_name="result_heuristics", passed=heuristic.success,
                              details="; ".join(h_issues) or None)]

    sample = json.dumps(rows[:10], default=str)
    prompt = (
        f"Question: {question}\n\nSQL:\n{sql}\n\n"
        f"Result: {len(rows)} rows, columns {columns}\nFirst rows: {sample}"
    )
    response = llm.generate(prompt=prompt, system_prompt=VERIFIER_SYSTEM_PROMPT, purpose="verify")
    data = extract_json(response.content)
    if data is None:
        llm_ok, confidence, llm_issues = True, 0.6, []
        warnings.append("Verifier output unparseable; relying on heuristic checks")
    else:
        llm_ok = bool(data.get("is_verified", True))
        try:
            confidence = max(0.0, min(1.0, float(data.get("confidence", 0.6))))
        except (TypeError, ValueError):
            confidence = 0.6
        llm_issues = [str(i) for i in data.get("issues", [])]
    checks.append(ValidationCheck(check_name="llm_verification", passed=llm_ok,
                                  details="; ".join(llm_issues) or None))

    if h_issues:  # hard heuristic failures cap confidence regardless of the LLM's opinion
        confidence = min(confidence, 0.4)
    return VerificationOutcome(
        is_verified=llm_ok and heuristic.success,
        confidence=confidence,
        checks=checks,
        issues=h_issues + llm_issues,
        warnings=warnings,
    )
