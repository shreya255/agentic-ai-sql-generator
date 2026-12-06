"""SQL safety validation.

Generated SQL is parsed into an AST with sqlglot and checked structurally, instead of
being matched against keyword regexes. That avoids both classic failure modes of regex
filters:

* false positives - ``WHERE status = 'DROP'`` or a column named ``updated_at`` is fine;
* false negatives - ``WITH d AS (DELETE ... RETURNING *) SELECT * FROM d`` starts with
  ``WITH`` but is a write, and is rejected because a ``Delete`` node appears in the tree.

This is the *first* line of defence. The second is the read-only database connection in
``database.engine`` - a statement that slipped through here still cannot write.
"""

from __future__ import annotations

from typing import Optional

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from config.settings import get_settings

# Statement / node types that must never appear anywhere in the tree.
_FORBIDDEN_NODE_NAMES = [
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable",
    "Command", "Pragma", "Set", "Transaction", "Commit", "Rollback", "Copy", "LoadData",
    "Attach", "Detach", "Grant", "Revoke", "Use", "Into", "Lock",
]
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NODE_NAMES if hasattr(exp, name)
)

# Functions with side effects or that can read the filesystem / stall the server.
FORBIDDEN_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",  # sqlite
    "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "dblink", "dblink_exec", "pg_terminate_backend",
    "pg_cancel_backend", "set_config", "pg_reload_conf", "copy",
}

ALLOWED_ROOTS: tuple[type[exp.Expression], ...] = (exp.Select, exp.SetOperation, exp.Subquery)


class SafetyViolation(Exception):
    pass


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return (node.sql_name() or "").lower()


def validate_sql_safety(sql: str, dialect: Optional[str] = None) -> tuple[bool, Optional[str]]:
    """Return ``(is_safe, reason)`` for a single SQL statement."""
    if not sql or not sql.strip():
        return False, "Empty SQL"

    dialect = dialect or get_settings().dialect
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as exc:
        first = str(exc).splitlines()[0]
        return False, f"Could not parse SQL: {first}"

    if not statements:
        return False, "Empty SQL"
    if len(statements) > 1:
        return False, "Multiple statements are not allowed"

    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOTS):
        return False, f"Only read-only SELECT queries are allowed (got {type(tree).__name__})"

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            return False, f"Forbidden operation in query: {type(node).__name__}"
        if isinstance(node, exp.Func) and _function_name(node) in FORBIDDEN_FUNCTIONS:
            return False, f"Forbidden function: {_function_name(node)}"

    return True, None


def assert_sql_safe(sql: str, dialect: Optional[str] = None) -> None:
    ok, reason = validate_sql_safety(sql, dialect)
    if not ok:
        raise SafetyViolation(reason)


def sanitize_for_logging(sql: str, limit: int = 500) -> str:
    return sql[:limit] + "..." if len(sql) > limit else sql
