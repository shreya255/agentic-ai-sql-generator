from agents.orchestrator import OrchestratorAgent
from llm.mock_provider import MockLLMProvider
from state.agent_state import AgentStatus
from state.memory import SessionMemory


def _agent(llm=None, **kw) -> OrchestratorAgent:
    return OrchestratorAgent(llm=llm or MockLLMProvider(), memory=SessionMemory(), **kw)


def test_happy_path_runs_every_phase_once() -> None:
    state = _agent().process("How many employees are in each department?")
    assert state.status == AgentStatus.COMPLETED
    assert state.status_history == [
        "intent_analysis", "schema_discovery", "planning", "sql_generation", "validation",
        "execution", "result_verification", "answer_synthesis", "completed",
    ]
    assert state.row_count == 5
    assert sum(r["employee_count"] for r in state.query_results) == 50
    assert state.final_answer and state.errors == []
    assert state.llm_usage["llm_calls"] == 6


def test_self_correction_fixes_unknown_column() -> None:
    state = _agent().process("Total revenue by product category")
    assert state.status == AgentStatus.COMPLETED
    assert state.attempts_made == 2
    assert "category_name" in state.generated_sql_history[0]
    assert "category_name" not in state.current_sql
    assert state.errors[0].error_type == "unknown_column"
    assert state.correction_attempts[0].success is True
    assert "error_recovery" in state.status_history


def test_ambiguous_question_asks_for_clarification() -> None:
    state = _agent().process("Show me the numbers")
    assert state.status == AgentStatus.CLARIFICATION_NEEDED
    assert state.current_sql is None and "detail" in state.final_answer


def test_blank_question_fails_fast() -> None:
    state = _agent().process("   ")
    assert state.status == AgentStatus.FAILED
    assert state.llm_usage["llm_calls"] == 0


def test_retries_are_bounded_and_failure_is_reported(scripted) -> None:
    llm = scripted({
        "generate": {"sql": "SELECT nonexistent FROM employees"},
        "recover": {"root_cause": "?", "corrected_sql": "SELECT still_missing FROM employees"},
    })
    state = _agent(llm, max_retries=2).process("How many employees?")
    assert state.status == AgentStatus.FAILED
    assert state.attempts_made == 3  # 1 + max_retries
    assert llm.calls("recover") == 2  # no wasted recovery call after the last attempt
    assert "nonexistent" in state.final_answer or "still_missing" in state.final_answer


def test_failed_attempts_are_fed_back_into_generation(scripted) -> None:
    llm = scripted({
        "generate": [{"sql": "SELECT wage FROM employees"},
                     {"sql": "SELECT AVG(salary) AS avg_salary FROM employees"}],
        "recover": {"root_cause": "unknown", "corrected_sql": None},
    })
    state = _agent(llm).process("What is the average salary?")
    assert state.status == AgentStatus.COMPLETED
    second_prompt = llm.prompts["generate"][1]
    assert "Previous attempts that FAILED" in second_prompt and "wage" in second_prompt


def test_unsafe_sql_from_model_is_never_executed(scripted) -> None:
    llm = scripted({"generate": {"sql": "DELETE FROM orders"},
                    "recover": {"root_cause": "x", "corrected_sql": None}})
    state = _agent(llm, max_retries=1).process("How many orders?")
    assert state.status == AgentStatus.FAILED
    assert all(tc.tool_name != "execute_sql" for tc in state.tool_call_log)
    assert state.errors[0].error_type == "safety_violation"


def test_low_confidence_result_is_returned_with_caveat(scripted) -> None:
    llm = scripted({"verify": {"is_verified": False, "confidence": 0.3, "issues": ["hmm"]}})
    state = _agent(llm, max_retries=1).process("How many customers do we have?")
    assert state.status == AgentStatus.COMPLETED
    assert state.attempts_made == 2
    assert any("Low confidence" in c for c in state.caveats)
    assert state.synthesized_response["confidence"] <= 0.3


def test_reviewer_correction_must_pass_static_checks(scripted) -> None:
    llm = scripted({"validate": {"is_valid": False, "issues": ["x"],
                                 "corrected_sql": "SELECT made_up FROM employees"}})
    state = _agent(llm, max_retries=0).process("How many employees?")
    assert state.status == AgentStatus.FAILED
    assert all(tc.tool_name != "execute_sql" for tc in state.tool_call_log)


def test_llm_outage_degrades_gracefully(scripted) -> None:
    llm = scripted({"intent": ConnectionError("LLM unavailable")})
    state = _agent(llm).process("How many employees?")
    assert state.status == AgentStatus.FAILED
    assert state.errors[-1].error_type == "internal_error"
    assert "LLM unavailable" in state.final_answer


def test_unparseable_llm_output_uses_fallbacks(scripted) -> None:
    llm = scripted({"plan": "not json", "validate": "???", "verify": "???",
                    "synthesize": "???"})
    state = _agent(llm).process("How many customers do we have?")
    assert state.status == AgentStatus.COMPLETED
    assert state.final_answer == "customer count: 100"


def test_session_history_reaches_the_generator(scripted) -> None:
    memory = SessionMemory()
    llm = scripted()
    agent = OrchestratorAgent(llm=llm, memory=memory)
    agent.process("How many customers do we have?", session_id="s1")
    agent.process("Which country has the most customers?", session_id="s1")
    assert "Conversation so far" in llm.prompts["generate"][-1]
    assert len(memory.history("s1")) == 2


def test_llm_validation_can_be_disabled() -> None:
    state = _agent(use_llm_validation=False).process("How many customers do we have?")
    assert state.status == AgentStatus.COMPLETED
    assert "validate" not in state.llm_usage["calls_by_purpose"]
