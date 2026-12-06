from __future__ import annotations

import threading
from typing import Optional

from config.settings import get_settings
from llm.base import LLMProvider

_provider: Optional[LLMProvider] = None
_lock = threading.Lock()


def build_llm_provider(provider_name: Optional[str] = None) -> LLMProvider:
    settings = get_settings()
    name = (provider_name or settings.llm_provider).lower()

    if name == "openai":
        from llm.openai_provider import OpenAIProvider

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    if name == "mock":
        from llm.mock_provider import MockLLMProvider

        return MockLLMProvider()
    raise ValueError(f"Unknown LLM_PROVIDER '{name}'. Expected 'mock' or 'openai'.")


def get_llm_provider() -> LLMProvider:
    global _provider
    with _lock:
        if _provider is None:
            _provider = build_llm_provider()
        return _provider


def set_llm_provider(provider: Optional[LLMProvider]) -> None:
    """Override the process-wide provider (``None`` resets to settings)."""
    global _provider
    with _lock:
        _provider = provider
