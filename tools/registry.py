"""Registry of the tools the agent can call.

Tools are plain functions registered with a name and description. The registry is what
the API's ``/tools`` endpoint exposes, and is the hook for turning these functions into
LLM function-calling schemas if the agent is moved to model-driven tool selection.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from typing import Any


class ToolRegistry:
    _instance: ToolRegistry | None = None
    _lock = threading.Lock()
    _tools: dict[str, Callable[..., Any]]
    _descriptions: dict[str, str]

    def __new__(cls) -> ToolRegistry:
        with cls._lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._tools = {}
                inst._descriptions = {}
                cls._instance = inst
        return cls._instance

    def register(self, name: str, func: Callable[..., Any], description: str = "") -> None:
        self._tools[name] = func
        self._descriptions[name] = description or (func.__doc__ or "").strip().split("\n")[0]

    def get(self, name: str) -> Callable[..., Any] | None:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def describe(self) -> list[dict[str, Any]]:
        out = []
        for name, func in self._tools.items():
            params = [
                p.name for p in inspect.signature(func).parameters.values()
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            ]
            out.append({"name": name, "description": self._descriptions.get(name, ""),
                        "parameters": params})
        return out

    def execute(self, name: str, **kwargs: Any) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ValueError(f"Unknown tool: {name}")
        return tool(**kwargs)
