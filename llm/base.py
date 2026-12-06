"""Provider-agnostic LLM interface plus helpers shared by every agent."""

from __future__ import annotations

import json
import re
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel


class LLMResponse(BaseModel):
    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw_response: Optional[Any] = None

    @property
    def tokens_used(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        """Return a completion. ``kwargs`` may include ``purpose`` (which agent is calling)."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable provider/model id."""


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Optional[dict[str, Any]]:
    """Best-effort extraction of a JSON object from an LLM reply.

    Real models often wrap JSON in markdown fences or add a sentence before it, which makes
    a bare ``json.loads`` fail and silently sends the agent down its fallback path.
    """
    if not text:
        return None
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE_RE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


class LLMCall(BaseModel):
    purpose: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None


class TrackedLLM(LLMProvider):
    """Wraps a provider and records every call (purpose, tokens, latency).

    One instance is created per agent run, so the trace shows exactly which agent spent
    which tokens - the basis for cost and latency budgeting.
    """

    def __init__(self, inner: LLMProvider) -> None:
        self.inner = inner
        self.calls: list[LLMCall] = []
        self._lock = threading.Lock()

    def name(self) -> str:
        return self.inner.name()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> LLMResponse:
        purpose = str(kwargs.get("purpose", "unknown"))
        start = time.perf_counter()
        try:
            resp = self.inner.generate(prompt, system_prompt, temperature, max_tokens, **kwargs)
        except Exception as exc:
            with self._lock:
                self.calls.append(LLMCall(
                    purpose=purpose, model=self.inner.name(), success=False, error=str(exc),
                    latency_ms=(time.perf_counter() - start) * 1000,
                ))
            raise
        latency = resp.latency_ms or (time.perf_counter() - start) * 1000
        with self._lock:
            self.calls.append(LLMCall(
                purpose=purpose, model=resp.model or self.inner.name(),
                prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                latency_ms=latency,
            ))
        return resp

    def usage_summary(self) -> dict[str, Any]:
        return {
            "llm_calls": len(self.calls),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "total_tokens": sum(c.prompt_tokens + c.completion_tokens for c in self.calls),
            "llm_latency_ms": round(sum(c.latency_ms for c in self.calls), 2),
            "calls_by_purpose": _count_by_purpose(self.calls),
        }


def _count_by_purpose(calls: list[LLMCall]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in calls:
        out[c.purpose] = out.get(c.purpose, 0) + 1
    return out



__all__ = ["LLMCall", "LLMProvider", "LLMResponse", "TrackedLLM", "extract_json"]
