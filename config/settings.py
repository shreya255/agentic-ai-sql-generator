"""Runtime configuration, read from environment variables.

Values are resolved when ``Settings()`` is instantiated (not at import time), so tests
and scripts can set environment variables and call :func:`reset_settings`.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Optional

from pydantic import BaseModel, Field


def _env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    # Database
    database_url: str = Field(
        default_factory=partial(_env_str, "DATABASE_URL", "sqlite:///agentic_sql_demo.db")
    )
    dialect: str = Field(default_factory=partial(_env_str, "SQL_DIALECT", "sqlite"))
    max_rows_returned: int = Field(default_factory=partial(_env_int, "MAX_ROWS_RETURNED", 1000))
    query_timeout_seconds: float = Field(
        default_factory=partial(_env_float, "QUERY_TIMEOUT_SECONDS", 10.0)
    )

    # LLM
    llm_provider: str = Field(default_factory=partial(_env_str, "LLM_PROVIDER", "mock"))
    openai_api_key: Optional[str] = Field(default_factory=partial(_env_str, "OPENAI_API_KEY"))
    openai_model: str = Field(default_factory=partial(_env_str, "OPENAI_MODEL", "gpt-4o-mini"))
    openai_base_url: Optional[str] = Field(default_factory=partial(_env_str, "OPENAI_BASE_URL"))
    llm_timeout_seconds: float = Field(
        default_factory=partial(_env_float, "LLM_TIMEOUT_SECONDS", 60.0)
    )
    llm_max_retries: int = Field(default_factory=partial(_env_int, "LLM_MAX_RETRIES", 2))

    # Agent behaviour
    max_agent_retries: int = Field(default_factory=partial(_env_int, "MAX_AGENT_RETRIES", 3))
    enable_llm_validation: bool = Field(
        default_factory=partial(_env_bool, "ENABLE_LLM_VALIDATION", True)
    )
    verification_threshold: float = Field(
        default_factory=partial(_env_float, "VERIFICATION_THRESHOLD", 0.6)
    )
    schema_cache_ttl_seconds: int = Field(
        default_factory=partial(_env_int, "SCHEMA_CACHE_TTL_SECONDS", 300)
    )
    max_tables_in_prompt: int = Field(
        default_factory=partial(_env_int, "MAX_TABLES_IN_PROMPT", 8)
    )
    session_history_turns: int = Field(
        default_factory=partial(_env_int, "SESSION_HISTORY_TURNS", 3)
    )

    # Server
    api_host: str = Field(default_factory=partial(_env_str, "API_HOST", "127.0.0.1"))
    api_port: int = Field(default_factory=partial(_env_int, "API_PORT", 8000))
    log_level: str = Field(default_factory=partial(_env_str, "LOG_LEVEL", "INFO"))


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Drop the cached settings so the next call re-reads the environment."""
    global _settings
    _settings = None
