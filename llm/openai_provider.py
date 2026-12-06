"""OpenAI-compatible chat provider.

Works with OpenAI and with any OpenAI-compatible server (Ollama, vLLM, LM Studio, Azure
gateways...) through ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from llm.base import LLMProvider, LLMResponse


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Any = None
        self._json_mode_supported = True

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError('Install the OpenAI extra: pip install -e ".[openai]"') from exc
            kwargs: dict[str, Any] = {
                "api_key": self._api_key,
                "timeout": self._timeout,
                # The SDK retries 429/5xx/connection errors with exponential backoff.
                "max_retries": self._max_retries,
            }
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def name(self) -> str:
        return f"openai/{self._model}"

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        client = self._get_client()
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        request: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if kwargs.get("json_mode", True) and self._json_mode_supported:
            request["response_format"] = {"type": "json_object"}

        start = time.perf_counter()
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:
            # Some OpenAI-compatible servers reject response_format; retry once without it.
            if "response_format" in request and "response_format" in str(exc):
                self._json_mode_supported = False
                request.pop("response_format")
                response = client.chat.completions.create(**request)
            else:
                raise

        usage = response.usage
        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=self._model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
