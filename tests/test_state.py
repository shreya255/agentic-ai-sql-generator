from state.agent_state import AgentState, AgentStatus, IntentAnalysis, ToolCallRecord
from state.memory import SchemaCache, SessionMemory


def test_agent_state_defaults() -> None:
    state = AgentState(original_question="test")
    assert state.status == AgentStatus.IDLE
    assert state.current_retry == 0 and state.can_retry()


def test_retry_limit() -> None:
    state = AgentState(original_question="test", max_retries=2)
    state.increment_retry()
    state.increment_retry()
    assert state.can_retry() is False


def test_transition_records_history() -> None:
    state = AgentState()
    state.transition(AgentStatus.INTENT_ANALYSIS)
    state.transition(AgentStatus.COMPLETED)
    assert state.status_history == ["intent_analysis", "completed"]


def test_tool_call_gets_phase_and_attempt() -> None:
    state = AgentState()
    state.transition(AgentStatus.EXECUTION)
    state.current_retry = 2
    state.add_tool_call(ToolCallRecord(tool_name="execute_sql"))
    rec = state.tool_call_log[0]
    assert (rec.phase, rec.attempt) == ("execution", 2)


def test_state_is_json_serialisable() -> None:
    state = AgentState(original_question="q", intent=IntentAnalysis(original_question="q"))
    restored = AgentState.model_validate_json(state.model_dump_json())
    assert restored.intent.original_question == "q"


def test_session_memory_is_bounded() -> None:
    mem = SessionMemory(max_turns=2, max_sessions=2)
    for i in range(3):
        mem.add_turn("a", f"q{i}", None, None, True)
    assert [t["question"] for t in mem.history("a")] == ["q1", "q2"]
    mem.add_turn("b", "x", None, None, True)
    mem.add_turn("c", "y", None, None, True)  # evicts least-recently-used session "a"
    assert mem.history("a") == []


def test_schema_cache_ttl() -> None:
    cache = SchemaCache()
    calls = []

    def loader() -> dict:
        calls.append(1)
        return {"t": {}}

    cache.get_or_load(loader, ttl_seconds=60)
    cache.get_or_load(loader, ttl_seconds=60)
    assert len(calls) == 1
    cache.get_or_load(loader, ttl_seconds=0)
    assert len(calls) == 2
