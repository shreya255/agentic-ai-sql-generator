"""Request/response models and the service function shared by the API and the UI."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from agents.orchestrator import OrchestratorAgent
from state.agent_state import AgentState

MAX_QUESTION_LENGTH = 1000


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH,
                          examples=["Top 5 customers by number of orders"])
    session_id: Optional[str] = Field(None, max_length=100,
                                      description="Reuse to ask follow-up questions")
    include_trace: bool = True

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class QueryResponse(BaseModel):
    session_id: str
    run_id: str
    status: str
    answer: Optional[str] = None
    sql: Optional[str] = None
    columns: list[str] = Field(default_factory=list)
    results: Optional[list[dict[str, Any]]] = None
    row_count: int = 0
    truncated: bool = False
    confidence: Optional[float] = None
    caveats: list[str] = Field(default_factory=list)
    attempts: int = 0
    corrections: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    llm_usage: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0


def process_query(request: QueryRequest, agent: Optional[OrchestratorAgent] = None
                  ) -> QueryResponse:
    agent = agent or OrchestratorAgent()
    state = agent.process(question=request.question, session_id=request.session_id)
    return state_to_response(state, include_trace=request.include_trace)


def state_to_response(state: AgentState, include_trace: bool = True) -> QueryResponse:
    trace = [
        {
            "step": tc.tool_name,
            "phase": tc.phase,
            "attempt": tc.attempt,
            "success": tc.success,
            "duration_ms": tc.duration_ms,
            "error": tc.error_message,
            "output": tc.output,
        }
        for tc in state.tool_call_log
    ] if include_trace else []
    return QueryResponse(
        session_id=state.session_id,
        run_id=state.run_id,
        status=state.status.value,
        answer=state.final_answer,
        sql=state.current_sql,
        columns=state.result_columns,
        results=state.query_results,
        row_count=state.row_count,
        truncated=state.results_truncated,
        confidence=(state.synthesized_response or {}).get("confidence"),
        caveats=state.caveats,
        attempts=state.attempts_made,
        corrections=[c.model_dump() for c in state.correction_attempts],
        errors=[e.model_dump(include={"phase", "error_type", "message", "attempt",
                                      "sql_attempted"}) for e in state.errors],
        trace=trace,
        llm_usage=state.llm_usage,
        duration_ms=state.total_duration_ms,
    )
