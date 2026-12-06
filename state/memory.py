"""In-process memory: schema cache and per-session conversation history.

Both are thread-safe because FastAPI runs sync endpoints in a thread pool. In production
these would move to Redis (shared across workers) - the interface is kept small for that.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any, Optional


class SchemaCache:
    """Caches introspected schema for ``ttl_seconds`` to avoid re-reading the catalog per query."""

    def __init__(self) -> None:
        self._value: Optional[dict[str, Any]] = None
        self._loaded_at = 0.0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_or_load(
        self, loader: Callable[[], dict[str, Any]], ttl_seconds: float
    ) -> tuple[dict[str, Any], bool]:
        """Return ``(schema, cache_hit)``."""
        with self._lock:
            fresh = self._value is not None and (time.monotonic() - self._loaded_at) < ttl_seconds
            if fresh:
                self.hits += 1
                return self._value or {}, True
            self.misses += 1
            value = loader()
            if value:
                self._value = value
                self._loaded_at = time.monotonic()
            return value, False

    def invalidate(self) -> None:
        with self._lock:
            self._value = None


class SessionMemory:
    """Last N (question, sql, answer) turns per session, used for follow-up questions.

    Bounded both per session and in total number of sessions (LRU) so memory can't grow
    without limit on a long-running server.
    """

    def __init__(self, max_turns: int = 3, max_sessions: int = 1000) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(turns)

    def add_turn(self, session_id: str, question: str, sql: Optional[str], answer: Optional[str],
                 success: bool) -> None:
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                turns = deque(maxlen=self._max_turns)
                self._sessions[session_id] = turns
            self._sessions.move_to_end(session_id)
            turns.append({"question": question, "sql": sql, "answer": answer, "success": success})
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: Optional[str] = None) -> None:
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)


schema_cache = SchemaCache()
session_memory = SessionMemory()
