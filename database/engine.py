"""Database engines.

Two engines are kept on purpose:

* ``get_admin_engine()`` - read/write, used only for creating and seeding the demo schema.
* ``get_engine()`` - used for everything the agent touches. It is **read-only at the
  database level** (SQLite ``PRAGMA query_only``; PostgreSQL read-only transactions), so even
  if the SQL safety layer were bypassed, a generated statement could not modify data.

Query execution also enforces a wall-clock timeout and a row cap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from config.settings import get_settings

_engine: Optional[Engine] = None
_admin_engine: Optional[Engine] = None


class QueryTimeoutError(Exception):
    """Raised when a query exceeds ``QUERY_TIMEOUT_SECONDS``."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _is_sqlite(engine: Engine) -> bool:
    return engine.dialect.name == "sqlite"


def get_admin_engine() -> Engine:
    global _admin_engine
    if _admin_engine is None:
        _admin_engine = create_engine(get_settings().database_url, pool_pre_ping=True)
    return _admin_engine


def get_engine() -> Engine:
    """Return the read-only engine used by the agent."""
    global _engine
    if _engine is None:
        settings = get_settings()
        engine = create_engine(settings.database_url, pool_pre_ping=True)
        if _is_sqlite(engine):

            @event.listens_for(engine, "connect")
            def _sqlite_read_only(dbapi_conn: Any, _record: Any) -> None:
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA query_only = ON")
                cur.close()

        elif engine.dialect.name == "postgresql":

            @event.listens_for(engine, "connect")
            def _pg_read_only(dbapi_conn: Any, _record: Any) -> None:
                cur = dbapi_conn.cursor()
                cur.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
                cur.close()

        _engine = engine
    return _engine


def reset_engines() -> None:
    """Dispose engines (used by tests and when DATABASE_URL changes)."""
    global _engine, _admin_engine
    for eng in (_engine, _admin_engine):
        if eng is not None:
            eng.dispose()
    _engine = None
    _admin_engine = None


def execute_read_only(
    sql: str,
    params: Optional[dict[str, Any]] = None,
    max_rows: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
) -> QueryResult:
    """Execute a single read-only statement with a row cap and timeout."""
    settings = get_settings()
    max_rows = max_rows if max_rows is not None else settings.max_rows_returned
    timeout = timeout_seconds if timeout_seconds is not None else settings.query_timeout_seconds

    engine = get_engine()
    with engine.connect() as conn:
        raw = conn.connection.dbapi_connection
        deadline = time.monotonic() + timeout
        timed_out = False

        if _is_sqlite(engine):
            # SQLite has no statement timeout; a progress handler that returns non-zero
            # aborts the running statement.
            def _progress() -> int:
                nonlocal timed_out
                if time.monotonic() > deadline:
                    timed_out = True
                    return 1
                return 0

            raw.set_progress_handler(_progress, 10_000)
        elif engine.dialect.name == "postgresql":
            conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(timeout * 1000)}")

        try:
            # exec_driver_sql avoids SQLAlchemy reinterpreting ':' inside string literals as
            # bind parameters; bound params go through text().
            result = conn.execute(text(sql), params) if params else conn.exec_driver_sql(sql)
            columns = list(result.keys())
            fetched = result.fetchmany(max_rows + 1)
        except Exception as exc:
            if timed_out:
                raise QueryTimeoutError(f"Query exceeded timeout of {timeout:.1f}s") from exc
            raise
        finally:
            if _is_sqlite(engine):
                raw.set_progress_handler(None, 0)
            conn.rollback()

    truncated = len(fetched) > max_rows
    rows = [dict(zip(columns, row, strict=True)) for row in fetched[:max_rows]]
    return QueryResult(columns=columns, rows=rows, truncated=truncated)
