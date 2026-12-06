"""Shared fixtures. Tests run against an isolated, freshly seeded SQLite file."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Union

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="agentic_sql_tests_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["LLM_PROVIDER"] = "mock"
os.environ.pop("OPENAI_API_KEY", None)

from config.settings import reset_settings  # noqa: E402
from database.engine import reset_engines  # noqa: E402
from database.seed import seed_database  # noqa: E402
from llm.base import LLMProvider, LLMResponse  # noqa: E402
from llm.factory import set_llm_provider  # noqa: E402
from llm.mock_provider import MockLLMProvider  # noqa: E402
from state.memory import schema_cache, session_memory  # noqa: E402

reset_settings()
reset_engines()
seed_database()


@pytest.fixture(autouse=True)
def _isolate() -> Any:
    set_llm_provider(MockLLMProvider())
    schema_cache.invalidate()
    session_memory.clear()
    yield
    set_llm_provider(None)


Reply = Union[dict[str, Any], str, Callable[[str], Union[dict[str, Any], str]], Exception]


class ScriptedLLM(LLMProvider):
    """Test double: per-purpose scripted replies; falls back to the mock for the rest.

    ``replies[purpose]`` may be a single reply or a list consumed in order (the last one
    repeats). A reply is a dict (sent as JSON), a raw string, a callable(prompt) or an
    exception to raise.
    """

    def __init__(self, replies: Optional[dict[str, Union[Reply, list[Reply]]]] = None) -> None:
        self.replies = replies or {}
        self.fallback = MockLLMProvider()
        self.prompts: dict[str, list[str]] = {}

    def name(self) -> str:
        return "scripted"

    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: float = 0.0, max_tokens: int = 2048, **kwargs: Any) -> LLMResponse:
        purpose = kwargs.get("purpose", "")
        self.prompts.setdefault(purpose, []).append(prompt)
        if purpose not in self.replies:
            return self.fallback.generate(prompt, system_prompt, temperature, max_tokens, **kwargs)
        script = self.replies[purpose]
        if isinstance(script, list):
            reply = script.pop(0) if len(script) > 1 else script[0]
        else:
            reply = script
        if callable(reply) and not isinstance(reply, Exception):
            reply = reply(prompt)
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(content=content, model="scripted", prompt_tokens=10,
                           completion_tokens=5)

    def calls(self, purpose: str) -> int:
        return len(self.prompts.get(purpose, []))


@pytest.fixture
def scripted() -> Callable[..., ScriptedLLM]:
    return ScriptedLLM
