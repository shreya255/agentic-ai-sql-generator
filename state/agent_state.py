"""Typed state that flows through the orchestrator.

Every phase reads from and writes to one ``AgentState`` object. Keeping all state explicit
(instead of hidden in a framework) makes runs serialisable, replayable and easy to trace.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short_id() -> str:
    return uuid.uuid4().hex[:8]


class AgentStatus(str, Enum):
    IDLE = "idle"
    INTENT_ANALYSIS = "intent_analysis"
    SCHEMA_DISCOVERY = "schema_discovery"
    PLANNING = "planning"
    SQL_GENERATION = "sql_generation"
    VALIDATION = "validation"
    EXECUTION = "execution"
    ERROR_RECOVERY = "error_recovery"
    RESULT_VERIFICATION = "result_verification"
    ANSWER_SYNTHESIS = "answer_synthesis"
    CLARIFICATION_NEEDED = "clarification_needed"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_STATUSES = {AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CLARIFICATION_NEEDED}


class IntentAnalysis(BaseModel):
    original_question: str
    entities: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    filters: list[str] = Field(default_factory=list)
    aggregations: list[str] = Field(default_factory=list)
    time_constraints: list[str] = Field(default_factory=list)
    join_hints: list[str] = Field(default_factory=list)
    is_ambiguous: bool = False
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)


class SubPlan(BaseModel):
    step_id: str = Field(default_factory=_short_id)
    description: str
    tables_involved: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    plan_id: str = Field(default_factory=_short_id)
    strategy: str = "single_query"
    sub_plans: list[SubPlan] = Field(default_factory=list)
    reasoning: str = ""
    estimated_complexity: str = "low"


class ToolCallRecord(BaseModel):
    call_id: str = Field(default_factory=_short_id)
    tool_name: str
    phase: str = ""
    attempt: int = 0
    input_params: dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None
    success: bool = True
    error_message: Optional[str] = None
    duration_ms: float = 0.0
    timestamp: str = Field(default_factory=_now)


class ErrorRecord(BaseModel):
    error_id: str = Field(default_factory=_short_id)
    phase: str
    error_type: str
    message: str
    attempt: int = 0
    sql_attempted: Optional[str] = None
    timestamp: str = Field(default_factory=_now)


class CorrectionAttempt(BaseModel):
    attempt_number: int
    original_sql: Optional[str] = None
    corrected_sql: Optional[str] = None
    error_addressed: str
    strategy: str
    success: bool = False
    details: Optional[str] = None


class ValidationCheck(BaseModel):
    check_name: str
    passed: bool
    details: Optional[str] = None
    attempt: int = 0


class AgentState(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = Field(default_factory=_short_id)
    status: AgentStatus = AgentStatus.IDLE
    original_question: str = ""
    conversation_history: list[dict[str, Any]] = Field(default_factory=list)

    intent: Optional[IntentAnalysis] = None
    schema_context: dict[str, Any] = Field(default_factory=dict)
    relevant_tables: list[str] = Field(default_factory=list)
    execution_plan: Optional[ExecutionPlan] = None

    current_sql: Optional[str] = None
    generated_sql_history: list[str] = Field(default_factory=list)
    query_results: Optional[list[dict[str, Any]]] = None
    result_columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    results_truncated: bool = False

    tool_call_log: list[ToolCallRecord] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    correction_attempts: list[CorrectionAttempt] = Field(default_factory=list)
    validation_checks: list[ValidationCheck] = Field(default_factory=list)
    status_history: list[str] = Field(default_factory=list)

    max_retries: int = 3
    current_retry: int = 0
    verification_confidence: Optional[float] = None
    caveats: list[str] = Field(default_factory=list)

    final_answer: Optional[str] = None
    synthesized_response: Optional[dict[str, Any]] = None
    llm_usage: dict[str, Any] = Field(default_factory=dict)
    total_duration_ms: float = 0.0
    created_at: str = Field(default_factory=_now)
    updated_at: str = Field(default_factory=_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = _now()

    def transition(self, status: AgentStatus) -> None:
        """Move to a new state and remember the path taken (useful when debugging loops)."""
        self.status = status
        self.status_history.append(status.value)
        self.touch()

    def add_tool_call(self, record: ToolCallRecord) -> None:
        if not record.phase:
            record.phase = self.status.value
        record.attempt = self.current_retry
        self.tool_call_log.append(record)
        self.touch()

    def add_error(self, error: ErrorRecord) -> None:
        error.attempt = self.current_retry
        self.errors.append(error)
        self.touch()

    def add_correction(self, correction: CorrectionAttempt) -> None:
        self.correction_attempts.append(correction)
        self.touch()

    def add_checks(self, checks: list[ValidationCheck]) -> None:
        for c in checks:
            c.attempt = self.current_retry
        self.validation_checks.extend(checks)

    @property
    def attempts_made(self) -> int:
        return len(self.generated_sql_history)

    def can_retry(self) -> bool:
        return self.current_retry < self.max_retries

    def increment_retry(self) -> None:
        self.current_retry += 1
        self.touch()
