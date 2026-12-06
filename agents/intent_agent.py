"""Intent analysis: what is the user asking for, and is it answerable as asked?"""

from __future__ import annotations

from typing import Any

from agents.prompts import INTENT_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json
from state.agent_state import IntentAnalysis


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)] if value else []


def analyze_intent(
    question: str, llm: LLMProvider, history: list[dict[str, Any]] | None = None
) -> IntentAnalysis:
    prompt = f"Question: {question}"
    if history:
        prior = "\n".join(f"- {t['question']}" for t in history)
        prompt += f"\n\nEarlier questions in this conversation (for resolving follow-ups):\n{prior}"

    response = llm.generate(prompt=prompt, system_prompt=INTENT_SYSTEM_PROMPT, purpose="intent")
    data = extract_json(response.content) or {}

    return IntentAnalysis(
        original_question=question,
        entities=_as_list(data.get("entities")),
        metrics=_as_list(data.get("metrics")),
        filters=_as_list(data.get("filters")),
        aggregations=_as_list(data.get("aggregations")),
        time_constraints=_as_list(data.get("time_constraints")),
        join_hints=_as_list(data.get("join_hints")),
        # If the model's output was unparseable, don't block the user - proceed.
        is_ambiguous=bool(data.get("is_ambiguous", False)),
        ambiguity_reasons=_as_list(data.get("ambiguity_reasons")),
        clarification_questions=_as_list(data.get("clarification_questions")),
    )
