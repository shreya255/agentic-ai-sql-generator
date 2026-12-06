# Architecture and design decisions

## 1. Request lifecycle

| # | Phase (`AgentStatus`) | Module | LLM? | What happens |
|---|---|---|---|---|
| 1 | `INTENT_ANALYSIS` | `agents/intent_agent.py` | yes | Extract entities, metrics, filters, time ranges. If the question is unanswerable as asked → `CLARIFICATION_NEEDED` and stop (no SQL is guessed). |
| 2 | `SCHEMA_DISCOVERY` | `agents/schema_agent.py` | no | Introspect the DB (TTL cache), link relevant tables, render compact annotated schema + glossary. |
| 3 | `PLANNING` | `agents/planner_agent.py` | yes | Single query vs. multi-step, tables involved, complexity. |
| 4 | `SQL_GENERATION` | `agents/generator_agent.py` | yes | Prompt = dialect + schema + glossary + conversation history + intent + plan + **all failed attempts so far**. |
| 5 | `VALIDATION` | `agents/validator_agent.py` | optional | Static: parse, safety AST check, every table/column exists (sqlglot `qualify`). Then optional LLM logic review; any correction it proposes must pass the static checks too. |
| 6 | `EXECUTION` | `tools/execution_tools.py` | no | Safety re-checked, run on read-only connection with timeout and row cap. Errors become data, not exceptions. |
| 7 | `ERROR_RECOVERY` | `agents/error_recovery.py` | yes | On validation/execution failure: classify the error, ask for a targeted fix; the fix re-enters at step 5. |
| 8 | `RESULT_VERIFICATION` | `agents/verifier_agent.py` | yes | Heuristics (top-N row count, all-NULL columns, duplicate rows) + LLM judge → confidence. Low confidence → back to step 4 with feedback. |
| 9 | `ANSWER_SYNTHESIS` | `agents/synthesizer.py` | yes | Natural-language answer + caveats. Empty results skip the LLM. |

Steps 4-8 repeat at most `1 + MAX_AGENT_RETRIES` times. If every attempt executed but none
verified, the highest-confidence result is returned with a *low confidence* caveat. If none
executed, the run is `FAILED` with the last error.

**LLM cost is bounded.** Happy path: 6 calls (intent, plan, generate, validate, verify,
synthesize). Worst case with defaults is 15: 2 + 4 attempts × 3 calls (generate, review,
then *either* verify *or* recover) + 1 synthesis. No recovery call
is made after the final attempt.

## 2. Key decisions

### Workflow with LLM steps, not a free-form tool-calling agent
The control flow is code; the model decides *content* (SQL, fixes, judgements), not *which
step comes next*. For a task this well-structured that gives predictability, testability
(the whole loop runs against a scripted fake LLM), and bounded cost/latency. The trade-off
is flexibility - e.g. the agent won't spontaneously decide to sample a table. Tools are
registered in `ToolRegistry`, so moving to model-driven tool selection (function calling)
for exploratory questions is an incremental change, not a rewrite.

### Deterministic checks before LLM checks
The most common text-to-SQL failure is a hallucinated table/column. Checking identifiers
against the introspected schema with sqlglot is free, instant and exact, so it runs first
and gates the (paid, fuzzy) LLM review. Similarly, result heuristics cap the verifier's
confidence when they find a hard problem, whatever the LLM says.

### Two recovery paths
- **Hard failure** (invalid SQL, DB error): there is a concrete error message, so a targeted
  patch by the recovery agent is cheapest and most reliable.
- **Soft failure** (runs, but the verifier doubts it): there is no error to patch, so the
  generator starts over with the verifier's feedback.

Both paths append to `failed_attempts`, so later prompts list every earlier mistake.

### Safety: three independent layers
1. **AST check** (`database/safety.py`): exactly one statement; root must be
   SELECT/UNION/...; no Insert/Update/Delete/Merge/DDL/PRAGMA/ATTACH/SELECT INTO/locking
   node *anywhere* (catches `WITH d AS (DELETE ... RETURNING *) SELECT ...`); no dangerous
   functions (`load_extension`, `pg_sleep`, `pg_read_file`, ...). Unlike keyword regexes it
   doesn't reject `WHERE note = 'DROP'`.
2. **Read-only connection** (`database/engine.py`): `PRAGMA query_only=ON` (SQLite) or
   `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` (PostgreSQL). Seeding uses a
   separate admin engine. A test proves a `DELETE` fails even when the safety check is skipped.
3. **Resource limits**: per-query timeout (SQLite progress handler / PG `statement_timeout`)
   and a row cap with truncation reported to the user.

In production add a fourth: a database role that can only `SELECT` the tables the caller
may see (row-level security), because the LLM must never be the access-control layer.

### Schema grounding
- **Live introspection** rather than a hand-written schema description that drifts.
- **Compact rendering** (`TABLE orders -- ...` / `  status VARCHAR(20) -- values: 'cancelled', ...`)
  costs far fewer tokens than JSON.
- **Low-cardinality values** are listed so filters use real values.
- **Semantic layer** (`database/semantic_layer.py`): table/column descriptions and a glossary,
  e.g. *revenue excludes cancelled orders*. This is where business definitions belong - not
  in the model's head.
- **Schema linking**: above `MAX_TABLES_IN_PROMPT` tables, rank tables lexically against the
  question (names, columns, values, descriptions) and add FK neighbours so joins remain
  possible. Embedding-based retrieval would be the next step for very large warehouses.

### Explicit, serialisable state
`AgentState` (pydantic) carries everything: intent, linked tables, plan, every SQL attempt,
errors with a taxonomy (`unknown_column`, `safety_violation`, `timeout`, ...), corrections,
checks, status history, LLM usage. It round-trips through JSON, so a run can be stored,
diffed or replayed.

### Observability
`TrackedLLM` wraps the provider per run and records purpose, tokens and latency of every
call; the orchestrator times every step. Both surface in the API response. In production,
export these as OpenTelemetry spans / metrics.

### Testability
- `MockLLMProvider` routes on the call's `purpose` and returns deterministic output, so the
  demo, CI and the evaluation harness run offline.
- `tests/conftest.py::ScriptedLLM` scripts specific replies per purpose (always-wrong SQL,
  outages, garbage JSON, low confidence) to drive every branch of the loop.
- Tests run against an isolated temp database.

## 3. Evaluation methodology

Execution accuracy (EX): run predicted and gold SQL, compare result multisets after
normalisation (numbers to 2 dp, column order/names ignored). Additional metrics:
first-attempt accuracy, number of questions rescued by self-correction, completion rate,
average attempts / LLM calls / tokens, p50/p95 latency, accuracy by difficulty. The
`--ablation` flag runs the same set with `max_retries=0` and `3` to quantify what the loop
buys in accuracy vs. cost.

Caveats: EX can give false positives when a wrong query happens to return the same rows
(mitigated with questions whose answers are discriminative), and 18 questions is a smoke
test, not a benchmark - in production you'd grow the set from real user questions and
failures.

## 4. Scaling to production

| Concern | Now | Production |
|---|---|---|
| Memory / cache | in-process, thread-safe | Redis (shared across workers) |
| Concurrency | sync endpoints in FastAPI's thread pool | same, or async provider + async driver; horizontal scaling behind a load balancer |
| Large schemas | lexical linking | embeddings over table/column docs; per-domain sub-schemas |
| Repeated questions | none | cache (question, schema-version) → SQL; few-shot examples retrieved from past successful queries |
| Security | read-only connection, AST check | + authN/Z, DB role per tenant, row-level security, PII column masking, audit log of executed SQL |
| Observability | trace in response, logs | OpenTelemetry traces, dashboards on accuracy/latency/cost, alerting on failure-rate |
| Quality | offline benchmark | continuous eval on sampled production traffic, user feedback (thumbs up/down) into the dataset |
