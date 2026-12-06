"""The orchestrator: an explicit state machine with a bounded self-correction loop.

    INTENT_ANALYSIS -> (ambiguous? -> CLARIFICATION_NEEDED)
    SCHEMA_DISCOVERY -> PLANNING
    loop (1 + max_retries attempts):
        SQL_GENERATION (or take the SQL proposed by ERROR_RECOVERY)
        VALIDATION      -- static checks, optional LLM review      -- fail -> ERROR_RECOVERY
        EXECUTION       -- read-only, timeout, row cap             -- fail -> ERROR_RECOVERY
        RESULT_VERIFICATION -- heuristics + LLM judge              -- low confidence -> regenerate
    ANSWER_SYNTHESIS -> COMPLETED            (or FAILED when every attempt failed)

Design choices worth calling out:

* The control flow is deterministic code; the LLM is used *inside* steps. That makes the
  agent predictable, testable with a mock model, and bounded in cost (worst case is a
  known number of LLM calls), at the price of less flexibility than a free-form agent
  that picks its own tools.
* Failures are fed back as context: every failed SQL and its error goes into the next
  generation prompt, so the model doesn't repeat a mistake.
* Two different recovery paths: *hard* failures (invalid identifier, DB error) go to the
  error-recovery agent which patches the SQL; *soft* failures (result doesn't look right)
  trigger a fresh generation with the verifier's feedback.
* If every attempt executes but none is verified with high confidence, the best result is
  returned with a low-confidence caveat instead of failing - graceful degradation.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Optional

from agents.error_recovery import classify_error, recover_from_error
from agents.executor_agent import execute_sql
from agents.generator_agent import generate_sql
from agents.intent_agent import analyze_intent
from agents.planner_agent import create_execution_plan, render_plan
from agents.schema_agent import (
    discover_schema,
    link_schema,
    render_glossary,
    render_schema,
    subset_schema,
)
from agents.synthesizer import fallback_answer, synthesize_answer
from agents.validator_agent import validate_sql
from agents.verifier_agent import VerificationOutcome, verify_results
from config.settings import get_settings
from llm.base import LLMProvider, TrackedLLM
from llm.factory import get_llm_provider
from state.agent_state import (
    AgentState,
    AgentStatus,
    CorrectionAttempt,
    ErrorRecord,
    ToolCallRecord,
)
from state.memory import SessionMemory, session_memory

logger = logging.getLogger(__name__)


class _Attempt:
    """A successfully executed attempt kept as a fallback if nothing verifies."""

    def __init__(self, sql: str, data: dict[str, Any], verification: VerificationOutcome) -> None:
        self.sql = sql
        self.data = data
        self.verification = verification


class OrchestratorAgent:
    def __init__(
        self,
        llm: Optional[LLMProvider] = None,
        max_retries: Optional[int] = None,
        use_llm_validation: Optional[bool] = None,
        memory: Optional[SessionMemory] = None,
    ) -> None:
        settings = get_settings()
        self.llm = llm
        self.max_retries = settings.max_agent_retries if max_retries is None else max_retries
        self.use_llm_validation = (
            settings.enable_llm_validation if use_llm_validation is None else use_llm_validation
        )
        self.memory = memory if memory is not None else session_memory

    # ------------------------------------------------------------------ public API

    def process(self, question: str, session_id: Optional[str] = None) -> AgentState:
        llm = TrackedLLM(self.llm or get_llm_provider())
        state = AgentState(original_question=(question or "").strip(),
                           max_retries=self.max_retries)
        if session_id:
            state.session_id = session_id
            state.conversation_history = self.memory.history(session_id)

        started = time.perf_counter()
        logger.info("[%s/%s] question=%r", state.session_id[:8], state.run_id,
                    state.original_question)
        try:
            self._run(state, llm)
        except Exception as exc:  # never let one bad request crash the caller
            logger.exception("[%s] unhandled error", state.run_id)
            state.add_error(ErrorRecord(phase=state.status.value, error_type="internal_error",
                                        message=str(exc)))
            state.transition(AgentStatus.FAILED)
            state.final_answer = f"Internal error while processing the question: {exc}"
        finally:
            state.llm_usage = llm.usage_summary()
            state.total_duration_ms = round((time.perf_counter() - started) * 1000, 2)
            self.memory.add_turn(
                state.session_id, state.original_question, state.current_sql,
                state.final_answer, state.status == AgentStatus.COMPLETED,
            )
            logger.info("[%s] status=%s attempts=%d llm_calls=%d duration_ms=%.0f",
                        state.run_id, state.status.value, state.attempts_made,
                        state.llm_usage.get("llm_calls", 0), state.total_duration_ms)
        return state

    # ------------------------------------------------------------------ phases

    def _run(self, state: AgentState, llm: LLMProvider) -> None:
        settings = get_settings()
        if not state.original_question:
            state.transition(AgentStatus.FAILED)
            state.final_answer = "Please ask a question."
            return

        # 1. Intent
        state.transition(AgentStatus.INTENT_ANALYSIS)
        with self._tool(state, "analyze_intent", {"question": state.original_question}) as rec:
            state.intent = analyze_intent(state.original_question, llm,
                                          state.conversation_history)
            rec.output = state.intent.model_dump(exclude={"original_question"})
        if state.intent.is_ambiguous:
            state.transition(AgentStatus.CLARIFICATION_NEEDED)
            questions = state.intent.clarification_questions or ["Could you be more specific?"]
            state.final_answer = "I need a bit more detail: " + " ".join(questions)
            return

        # 2. Schema discovery + linking
        state.transition(AgentStatus.SCHEMA_DISCOVERY)
        with self._tool(state, "discover_schema", {}) as rec:
            full_schema, cache_hit = discover_schema()
            terms = state.intent.entities + state.intent.metrics
            state.relevant_tables = link_schema(state.original_question, full_schema, terms)
            state.schema_context = subset_schema(full_schema, state.relevant_tables)
            rec.output = {"tables_total": len(full_schema), "tables_linked": state.relevant_tables,
                          "cache_hit": cache_hit}
        if not state.schema_context:
            state.transition(AgentStatus.FAILED)
            state.final_answer = "No tables were found in the database."
            return
        schema_text = render_schema(state.schema_context)
        glossary_text = render_glossary()

        # 3. Planning
        state.transition(AgentStatus.PLANNING)
        with self._tool(state, "create_plan", {}) as rec:
            state.execution_plan = create_execution_plan(
                state.original_question, schema_text,
                state.intent.model_dump(exclude={"original_question"}), llm,
            )
            rec.output = state.execution_plan.model_dump()

        # 4. Generate -> validate -> execute -> verify, with bounded retries
        accepted = self._sql_loop(state, llm, schema_text, glossary_text,
                                  settings.dialect, settings.verification_threshold)
        if not accepted:
            return

        # 5. Synthesis
        state.transition(AgentStatus.ANSWER_SYNTHESIS)
        self._synthesize(state, llm)
        state.transition(AgentStatus.COMPLETED)

    def _sql_loop(self, state: AgentState, llm: LLMProvider, schema_text: str,
                  glossary_text: str, dialect: str, threshold: float) -> bool:
        intent = state.intent.model_dump(exclude={"original_question"}) if state.intent else {}
        plan_text = render_plan(state.execution_plan)
        failed_attempts: list[dict[str, str]] = []
        candidate: Optional[str] = None
        active_correction: Optional[CorrectionAttempt] = None
        best: Optional[_Attempt] = None
        total_attempts = self.max_retries + 1

        for attempt in range(total_attempts):
            state.current_retry = attempt
            is_last = attempt == total_attempts - 1

            # --- get a SQL candidate
            if candidate is not None:
                sql, candidate = candidate, None
            else:
                active_correction = None
                state.transition(AgentStatus.SQL_GENERATION)
                try:
                    with self._tool(state, "generate_sql", {"attempt": attempt}) as rec:
                        sql = generate_sql(
                            state.original_question, schema_text, glossary_text, intent,
                            plan_text, dialect, llm, failed_attempts,
                            state.conversation_history,
                        )
                        rec.output = {"sql": sql}
                except Exception as exc:
                    self._record_failure(state, "sql_generation", "(no SQL)", str(exc),
                                         failed_attempts)
                    continue
            state.current_sql = sql
            state.generated_sql_history.append(sql)

            # --- validate
            state.transition(AgentStatus.VALIDATION)
            with self._tool(state, "validate_sql", {"sql": sql}) as rec:
                outcome = validate_sql(sql, state.original_question, state.schema_context,
                                       schema_text, llm, self.use_llm_validation)
                rec.success = outcome.is_valid
                rec.output = {"is_valid": outcome.is_valid, "issues": outcome.issues,
                              "revised_by_reviewer": outcome.revised_by_reviewer}
                if not outcome.is_valid:
                    rec.error_message = "; ".join(outcome.issues)
            state.add_checks(outcome.checks)
            if not outcome.is_valid:
                candidate, active_correction = self._fail_and_recover(
                    state, llm, "validation", sql, "; ".join(outcome.issues), schema_text,
                    failed_attempts, is_last,
                )
                continue
            sql = outcome.sql
            state.current_sql = sql

            # --- execute
            state.transition(AgentStatus.EXECUTION)
            result = execute_sql(sql)
            state.add_tool_call(ToolCallRecord(
                tool_name="execute_sql", input_params={"sql": sql}, success=result.success,
                output={"row_count": (result.data or {}).get("row_count", 0),
                        "truncated": (result.data or {}).get("truncated", False)},
                error_message=result.error, duration_ms=round(result.duration_ms, 2),
            ))
            if not result.success:
                candidate, active_correction = self._fail_and_recover(
                    state, llm, "execution", sql, result.error or "Unknown error", schema_text,
                    failed_attempts, is_last,
                )
                continue
            if active_correction is not None:
                active_correction.success = True  # the recovered query now runs
            data = result.data or {}

            # --- verify
            state.transition(AgentStatus.RESULT_VERIFICATION)
            with self._tool(state, "verify_results", {"row_count": data.get("row_count")}) as rec:
                ver = verify_results(state.original_question, sql, data.get("rows", []),
                                     data.get("columns", []), llm)
                rec.success = ver.is_verified
                rec.output = {"is_verified": ver.is_verified, "confidence": ver.confidence,
                              "issues": ver.issues}
            state.add_checks(ver.checks)

            current = _Attempt(sql, data, ver)
            if best is None or ver.confidence > best.verification.confidence:
                best = current
            if ver.is_verified and ver.confidence >= threshold:
                self._accept(state, current)
                return True
            failed_attempts.append({
                "sql": sql,
                "error": "Executed, but the result does not look right: "
                         + ("; ".join(ver.issues) or f"low confidence {ver.confidence:.2f}"),
            })

        if best is not None:
            self._accept(state, best)
            state.caveats.append(
                f"Low confidence: no attempt was fully verified "
                f"(best confidence {best.verification.confidence:.2f})."
            )
            return True

        state.transition(AgentStatus.FAILED)
        last = state.errors[-1].message if state.errors else "unknown error"
        state.final_answer = (
            f"I couldn't produce a working query after {state.attempts_made} attempt(s). "
            f"Last error: {last}"
        )
        return False

    def _accept(self, state: AgentState, attempt: _Attempt) -> None:
        state.current_sql = attempt.sql
        state.query_results = attempt.data.get("rows", [])
        state.result_columns = attempt.data.get("columns", [])
        state.row_count = attempt.data.get("row_count", 0)
        state.results_truncated = bool(attempt.data.get("truncated"))
        state.verification_confidence = attempt.verification.confidence
        state.caveats.extend(attempt.verification.warnings)
        if state.results_truncated:
            state.caveats.append(
                f"Results truncated to the first {state.row_count} rows (MAX_ROWS_RETURNED)."
            )

    def _record_failure(self, state: AgentState, phase: str, sql: str, message: str,
                        failed_attempts: list[dict[str, str]]) -> None:
        state.add_error(ErrorRecord(phase=phase, error_type=classify_error(message),
                                    message=message, sql_attempted=sql))
        failed_attempts.append({"sql": sql, "error": message})

    def _fail_and_recover(
        self, state: AgentState, llm: LLMProvider, phase: str, sql: str, message: str,
        schema_text: str, failed_attempts: list[dict[str, str]], is_last: bool,
    ) -> tuple[Optional[str], Optional[CorrectionAttempt]]:
        """Record a hard failure and, unless out of attempts, ask for a targeted fix."""
        self._record_failure(state, phase, sql, message, failed_attempts)
        if is_last:
            return None, None
        state.transition(AgentStatus.ERROR_RECOVERY)
        try:
            with self._tool(state, "recover_from_error", {"error": message}) as rec:
                fix = recover_from_error(state.original_question, sql, message, schema_text, llm)
                rec.output = {"root_cause": fix.root_cause, "corrected_sql": fix.corrected_sql}
                rec.success = fix.corrected_sql is not None
        except Exception as exc:
            logger.warning("[%s] recovery failed: %s", state.run_id, exc)
            return None, None
        correction = CorrectionAttempt(
            attempt_number=state.current_retry + 1,
            original_sql=sql,
            corrected_sql=fix.corrected_sql,
            error_addressed=message,
            strategy=f"llm_error_recovery:{classify_error(message)}",
            details=fix.root_cause,
        )
        state.add_correction(correction)
        # No usable fix -> next attempt regenerates from scratch with the failure as context.
        return fix.corrected_sql, (correction if fix.corrected_sql else None)

    def _synthesize(self, state: AgentState, llm: LLMProvider) -> None:
        rows = state.query_results or []
        confidence = state.verification_confidence if state.verification_confidence is not None \
            else 0.5
        if not rows:
            answer, caveats = fallback_answer(rows), []
        else:
            with self._tool(state, "synthesize_answer", {"rows": len(rows)}) as rec:
                synth = synthesize_answer(state.original_question, state.current_sql or "",
                                          rows, llm, state.results_truncated)
                rec.output = synth
            answer, caveats = synth["answer"], synth["caveats"]
            confidence = min(confidence, synth["confidence"])
        state.caveats.extend(c for c in caveats if c not in state.caveats)
        state.final_answer = answer
        state.synthesized_response = {
            "answer": answer,
            "confidence": round(confidence, 3),
            "caveats": state.caveats,
            "sql_executed": state.current_sql,
            "row_count": state.row_count,
        }

    # ------------------------------------------------------------------ helpers

    @contextmanager
    def _tool(self, state: AgentState, name: str, params: dict[str, Any]
              ) -> Iterator[ToolCallRecord]:
        """Time a step and append it to the trace, recording exceptions as failures."""
        rec = ToolCallRecord(tool_name=name, input_params=params)
        start = time.perf_counter()
        try:
            yield rec
        except Exception as exc:
            rec.success = False
            rec.error_message = str(exc)
            raise
        finally:
            rec.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            state.add_tool_call(rec)
