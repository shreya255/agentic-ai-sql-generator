"""Common tool result type and a decorator that adds timing and error capture."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import Any, Optional, TypeVar

from pydantic import BaseModel

F = TypeVar("F", bound=Callable[..., Any])


class ToolOutput(BaseModel):
    tool_name: str
    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: float = 0.0


def timed_tool(name: str) -> Callable[[Callable[..., Any]], Callable[..., ToolOutput]]:
    """Turn a function returning data (or raising) into one returning ``ToolOutput``.

    Tools never raise into the agent loop: failures become data the agent can reason about,
    which is what lets the error-recovery step see the real database error message.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., ToolOutput]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> ToolOutput:
            start = time.perf_counter()
            try:
                data = func(*args, **kwargs)
                return ToolOutput(
                    tool_name=name, success=True, data=data,
                    duration_ms=(time.perf_counter() - start) * 1000,
                )
            except Exception as exc:
                return ToolOutput(
                    tool_name=name, success=False, error=_clean_error(exc),
                    duration_ms=(time.perf_counter() - start) * 1000,
                )

        return wrapper

    return decorator


def _clean_error(exc: Exception) -> str:
    """Keep the DB driver's message but drop SQLAlchemy's boilerplate suffix."""
    orig = getattr(exc, "orig", None)
    message = str(orig) if orig is not None else str(exc)
    return message.split("\n[SQL:")[0].split("\n(Background on this error")[0].strip()
