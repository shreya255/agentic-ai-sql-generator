"""Schema discovery and schema linking.

* **Discovery** introspects the live database (cached with a TTL), so the model is grounded
  in the real schema rather than a hand-written description that drifts.
* **Linking** picks the tables relevant to the question. Sending every table to the model
  does not scale (hundreds of tables blow the context window and add distractors), so we
  rank tables lexically and then add foreign-key neighbours needed to join them. For small
  schemas (<= ``MAX_TABLES_IN_PROMPT``) every table is included.
* **Rendering** turns the schema into compact DDL-like text: far fewer tokens than JSON.
"""

from __future__ import annotations

import re
from typing import Any

from config.settings import get_settings
from database.semantic_layer import GLOSSARY
from state.memory import schema_cache
from tools.schema_tools import get_full_schema

_WORD_RE = re.compile(r"[a-z0-9]+")


def discover_schema() -> tuple[dict[str, Any], bool]:
    """Return ``(schema, cache_hit)``."""

    def _load() -> dict[str, Any]:
        result = get_full_schema()
        if not result.success:
            raise RuntimeError(f"Schema introspection failed: {result.error}")
        return result.data or {}

    return schema_cache.get_or_load(_load, get_settings().schema_cache_ttl_seconds)


def _stem(word: str) -> str:
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _tokens(text: str) -> set[str]:
    words = _WORD_RE.findall(text.lower().replace("_", " "))
    return {_stem(w) for w in words if len(w) > 2}


def link_schema(
    question: str, schema: dict[str, Any], extra_terms: list[str] | None = None,
    max_tables: int | None = None,
) -> list[str]:
    """Return the table names relevant to the question."""
    max_tables = max_tables or get_settings().max_tables_in_prompt
    if len(schema) <= max_tables:
        return sorted(schema)

    q_tokens = _tokens(question + " " + " ".join(extra_terms or []))
    scores: dict[str, float] = {}
    for table, info in schema.items():
        score = 0.0
        if _tokens(table) & q_tokens:
            score += 3
        for col in info.get("columns", []):
            if _tokens(col["name"]) & q_tokens:
                score += 1
            if any(_stem(v.lower()) in q_tokens for v in col.get("values", [])):
                score += 2
        if _tokens(info.get("description", "")) & q_tokens:
            score += 0.5
        scores[table] = score

    selected = [t for t, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0]
    selected = selected[:max_tables] or sorted(schema)[:max_tables]

    # Add FK neighbours so the selected tables can actually be joined.
    for table in list(selected):
        for fk in schema[table].get("foreign_keys", []):
            ref = fk.get("referred_table")
            if ref in schema and ref not in selected and len(selected) < max_tables:
                selected.append(ref)
    return sorted(selected)


def render_schema(schema: dict[str, Any], tables: list[str] | None = None) -> str:
    """Render tables as compact annotated DDL-ish text for prompts."""
    lines: list[str] = []
    for table in tables or sorted(schema):
        info = schema.get(table)
        if not info:
            continue
        header = f"TABLE {table}"
        if info.get("description"):
            header += f"  -- {info['description']}"
        lines.append(header)
        fk_map = {}
        for fk in info.get("foreign_keys", []):
            for col in fk.get("columns", []):
                fk_map[col] = fk.get("references", "")
        for col in info.get("columns", []):
            parts = [f"  {col['name']} {col['type']}"]
            if col.get("primary_key"):
                parts.append("PK")
            if col["name"] in fk_map:
                parts.append(f"-> {fk_map[col['name']]}")
            notes = []
            if col.get("description"):
                notes.append(col["description"])
            if col.get("values"):
                notes.append("values: " + ", ".join(repr(v) for v in col["values"]))
            line = " ".join(parts)
            if notes:
                line += "  -- " + " ".join(notes)
            lines.append(line)
        lines.append("")
    return "\n".join(lines).rstrip()


def render_glossary() -> str:
    return "\n".join(f"- {term}: {definition}" for term, definition in GLOSSARY.items())


def subset_schema(schema: dict[str, Any], tables: list[str]) -> dict[str, Any]:
    return {t: schema[t] for t in tables if t in schema}
