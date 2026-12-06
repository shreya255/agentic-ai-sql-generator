"""Query planning: decide how to answer before writing SQL (single query vs. multi-step)."""

from __future__ import annotations

import json
from typing import Any

from agents.prompts import PLANNER_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json
from state.agent_state import ExecutionPlan, SubPlan


def create_execution_plan(
    question: str,
    schema_text: str,
    intent: dict[str, Any],
    llm: LLMProvider,
) -> ExecutionPlan:
    prompt = (
        f"Question: {question}\n\nSchema:\n{schema_text}\n\n"
        f"Intent:\n{json.dumps(intent, default=str)}"
    )
    response = llm.generate(prompt=prompt, system_prompt=PLANNER_SYSTEM_PROMPT, purpose="plan")
    data = extract_json(response.content)
    if data is None:
        return ExecutionPlan(
            sub_plans=[SubPlan(description="Answer with a single query")],
            reasoning="Fallback plan: planner output could not be parsed",
        )

    sub_plans = [
        SubPlan(
            description=str(sp.get("description", "")),
            tables_involved=[str(t) for t in sp.get("tables_involved", [])],
            depends_on=[str(d) for d in sp.get("depends_on", [])],
        )
        for sp in data.get("sub_plans", [])
        if isinstance(sp, dict)
    ]
    return ExecutionPlan(
        strategy=str(data.get("strategy", "single_query")),
        sub_plans=sub_plans,
        reasoning=str(data.get("reasoning", "")),
        estimated_complexity=str(data.get("estimated_complexity", "low")),
    )


def render_plan(plan: ExecutionPlan | None) -> str:
    if plan is None:
        return "(no plan)"
    steps = "\n".join(
        f"{i + 1}. {sp.description}"
        + (f" [tables: {', '.join(sp.tables_involved)}]" if sp.tables_involved else "")
        for i, sp in enumerate(plan.sub_plans)
    )
    return f"Strategy: {plan.strategy}\n{steps}\nReasoning: {plan.reasoning}"
