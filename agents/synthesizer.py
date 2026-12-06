"""Answer synthesis: turn rows into a natural-language answer."""

from __future__ import annotations

import json
from typing import Any

from agents.prompts import SYNTHESIS_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json

MAX_ROWS_IN_PROMPT = 50


def synthesize_answer(
    question: str,
    sql: str,
    rows: list[dict[str, Any]],
    llm: LLMProvider,
    truncated: bool = False,
) -> dict[str, Any]:
    shown = rows[:MAX_ROWS_IN_PROMPT]
    note = ""
    if len(rows) > len(shown) or truncated:
        total = f"{'truncated at ' if truncated else ''}{len(rows)} rows"
        note = f" (showing first {len(shown)}; full result {total})"
    prompt = (
        f"Question: {question}\n\nSQL:\n{sql}\n\n"
        f"Results{note}: {json.dumps(shown, default=str)}"
    )
    response = llm.generate(prompt=prompt, system_prompt=SYNTHESIS_SYSTEM_PROMPT,
                            purpose="synthesize")
    data = extract_json(response.content)
    if data is None or not data.get("answer"):
        return {
            "answer": fallback_answer(rows),
            "confidence": 0.5,
            "caveats": ["Answer generated from raw results (synthesis output unparseable)"],
        }
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.7))))
    except (TypeError, ValueError):
        confidence = 0.7
    return {
        "answer": str(data["answer"]),
        "confidence": confidence,
        "caveats": [str(c) for c in data.get("caveats", [])],
    }


def fallback_answer(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "The query returned no matching rows."
    if len(rows) == 1 and len(rows[0]) == 1:
        (col, val), = rows[0].items()
        return f"{col.replace('_', ' ')}: {val}"
    return f"The query returned {len(rows)} rows."
