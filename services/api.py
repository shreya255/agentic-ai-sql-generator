"""REST API.

    uvicorn services.api:app --reload       # or: python main.py --serve
    open http://127.0.0.1:8000/docs         # interactive OpenAPI docs
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import tools  # noqa: F401  (registers every tool)
from agents.schema_agent import discover_schema, render_schema
from config.settings import get_settings
from database.engine import execute_read_only
from database.seed import seed_database
from llm.factory import get_llm_provider
from services.query_service import QueryRequest, QueryResponse, process_query
from state.memory import schema_cache, session_memory
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    seed_database()
    logger.info("LLM provider: %s", get_llm_provider().name())
    yield


app = FastAPI(
    title="Agentic SQL Query Generator",
    description="Natural-language questions -> validated, read-only SQL with self-correction.",
    version="0.2.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.post("/query", response_model=QueryResponse)
def handle_query(request: QueryRequest) -> QueryResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so blocking LLM/DB calls don't
    # stall the event loop.
    return process_query(request)


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        execute_read_only("SELECT 1")
        db = "ok"
    except Exception as exc:  # pragma: no cover - only when the DB is down
        db = f"error: {exc}"
    return {
        "status": "healthy" if db == "ok" else "degraded",
        "database": db,
        "llm_provider": get_llm_provider().name(),
        "dialect": get_settings().dialect,
        "schema_cache": {"hits": schema_cache.hits, "misses": schema_cache.misses},
    }


@app.get("/schema")
def get_schema(format: str = "json") -> Any:
    try:
        schema, _ = discover_schema()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if format == "text":
        return {"schema": render_schema(schema)}
    return schema


@app.post("/schema/refresh")
def refresh_schema() -> dict[str, str]:
    schema_cache.invalidate()
    return {"status": "schema cache cleared"}


@app.get("/tools")
def list_tools() -> list[dict[str, Any]]:
    return ToolRegistry().describe()


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str) -> dict[str, str]:
    session_memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
