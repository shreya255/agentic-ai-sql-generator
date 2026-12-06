"""SQL generation, grounded in the linked schema, glossary, plan and prior failures."""

from __future__ import annotations

import json
import re
from typing import Any

from agents.prompts import GENERATOR_SYSTEM_PROMPT
from llm.base import LLMProvider, extract_json

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class SQLGenerationError(Exception):
    pass


def clean_sql(sql: str) -> str:
    sql = sql.strip()
    fence = _SQL_FENCE_RE.search(sql)
    if fence:
        sql = fence.group(1).strip()
    return sql.rstrip(";").strip()


def extract_sql(content: str, key: str = "sql") -> str | None:
    data = extract_json(content)
    if data is not None:
        value = data.get(key)
        return clean_sql(value) if isinstance(value, str) and value.strip() else None
    # Non-JSON reply: accept a bare/fenced SELECT or WITH statement.
    candidate = clean_sql(content)
    if re.match(r"^(select|with)\b", candidate, re.IGNORECASE):
        return candidate
    return None


def build_generation_prompt(
    question: str,
    schema_text: str,
    glossary_text: str,
    intent: dict[str, Any],
    plan_text: str,
    dialect: str,
    failed_attempts: list[dict[str, str]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    parts = [
        f"Dialect: {dialect}",
        f"Schema:\n{schema_text}",
        f"Business glossary:\n{glossary_text}",
    ]
    if history:
        turns = "\n".join(
            f"- Q: {t['question']}\n  SQL: {t.get('sql') or '(none)'}" for t in history
        )
        parts.append(f"Conversation so far (the question may be a follow-up):\n{turns}")
    parts.append(f"Intent: {json.dumps(intent, default=str)}")
    parts.append(f"Plan:\n{plan_text}")
    if failed_attempts:
        failures = "\n".join(
            f"- SQL: {a['sql']}\n  Problem: {a['error']}" for a in failed_attempts
        )
        parts.append(f"Previous attempts that FAILED (do not repeat them):\n{failures}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def generate_sql(
    question: str,
    schema_text: str,
    glossary_text: str,
    intent: dict[str, Any],
    plan_text: str,
    dialect: str,
    llm: LLMProvider,
    failed_attempts: list[dict[str, str]] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    prompt = build_generation_prompt(
        question, schema_text, glossary_text, intent, plan_text, dialect, failed_attempts, history
    )
    response = llm.generate(
        prompt=prompt, system_prompt=GENERATOR_SYSTEM_PROMPT, purpose="generate"
    )
    sql = extract_sql(response.content)
    if not sql:
        raise SQLGenerationError(f"Model did not return SQL: {response.content[:200]!r}")
    return sql
