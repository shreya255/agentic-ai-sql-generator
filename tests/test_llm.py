import json

import pytest

from config.settings import reset_settings
from llm.base import LLMResponse, TrackedLLM, extract_json
from llm.factory import build_llm_provider
from llm.mock_provider import MockLLMProvider


@pytest.mark.parametrize("text", [
    '{"sql": "SELECT 1"}',
    '```json\n{"sql": "SELECT 1"}\n```',
    'Sure! Here is the query:\n{"sql": "SELECT 1"}\nHope that helps.',
    '```\n{"sql": "SELECT 1"}\n```',
])
def test_extract_json_handles_common_llm_formats(text: str) -> None:
    assert extract_json(text) == {"sql": "SELECT 1"}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2]", "{broken"])
def test_extract_json_returns_none_when_absent(text: str) -> None:
    assert extract_json(text) is None


def test_tracked_llm_records_usage_per_purpose() -> None:
    tracked = TrackedLLM(MockLLMProvider())
    tracked.generate("Question: how many orders?", purpose="intent")
    tracked.generate("Question: how many orders?", purpose="generate")
    usage = tracked.usage_summary()
    assert usage["llm_calls"] == 2
    assert usage["calls_by_purpose"] == {"intent": 1, "generate": 1}
    assert usage["total_tokens"] > 0


def test_tracked_llm_records_failures() -> None:
    class Boom(MockLLMProvider):
        def generate(self, *a, **k) -> LLMResponse:  # type: ignore[override]
            raise TimeoutError("upstream timeout")

    tracked = TrackedLLM(Boom())
    with pytest.raises(TimeoutError):
        tracked.generate("x", purpose="generate")
    assert tracked.calls[0].success is False


def test_mock_routes_by_purpose() -> None:
    mock = MockLLMProvider()
    intent = json.loads(mock.generate("Question: How many employees?", purpose="intent").content)
    assert "employees" in intent["entities"] and intent["is_ambiguous"] is False
    vague = json.loads(mock.generate("Question: show me the numbers", purpose="intent").content)
    assert vague["is_ambiguous"] is True
    sql = json.loads(mock.generate("Question: How many customers do we have?",
                                   purpose="generate").content)["sql"]
    assert sql == "SELECT COUNT(*) AS customer_count FROM customers"


def test_factory_rejects_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        build_llm_provider("nope")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reset_settings()
    try:
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            build_llm_provider()
    finally:
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        reset_settings()
