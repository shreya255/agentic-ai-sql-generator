# Agentic SQL Query Generator

Ask a database a question in plain English; get back **validated, read-only SQL**, the
result rows, a natural-language answer and a full trace of how the agent got there.

The agent grounds itself in the live schema, checks every query **deterministically before
it runs** (parse, safety, every table/column exists), executes on a **read-only, time-limited
connection**, verifies the result, and **repairs its own mistakes** within a bounded retry
budget.

```text
$ python main.py -q "Total revenue by product category" --show-trace

Status:   completed
SQL:      SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue
          FROM order_items oi JOIN products p ON ... JOIN orders o ON ... WHERE o.status <> 'cancelled' ...
Trace:
  [ok ] attempt 0  generate_sql
  [ERR] attempt 0  validate_sql        -> Unknown column: category_name
  [ok ] attempt 0  recover_from_error
  [ok ] attempt 1  validate_sql
  [ok ] attempt 1  execute_sql
  [ok ] attempt 1  verify_results
  correction: Column 'category_name' does not exist; closest is 'category'
```

## Highlights

| | |
|---|---|
| **Explicit state machine** | `intent → schema → plan → [generate → validate → execute → verify]×N → synthesize`. Deterministic control flow, LLM inside each step; every transition is recorded. |
| **Self-correction** | Hard failures (bad identifier, DB error) go to an error-recovery agent that patches the SQL; soft failures (result looks wrong) trigger regeneration with the verifier's feedback. All failed attempts are fed back into the next prompt. |
| **Static validation first** | sqlglot parses the SQL and checks that every table and column exists *before* any LLM review or DB round-trip. Catches hallucinated identifiers for free. |
| **Defence in depth** | (1) AST-based safety check (no regex keyword lists); (2) database-level read-only connection (`PRAGMA query_only` / read-only transactions); (3) query timeout; (4) row cap. |
| **Schema grounding** | Live introspection (TTL-cached), low-cardinality column values (`status ∈ {'cancelled', 'delivered', …}`), a business glossary ("revenue excludes cancelled orders"), and lexical schema linking + FK expansion for large schemas. |
| **Measured** | `eval/` scores **execution accuracy** against gold SQL (the Spider/BIRD metric), plus first-attempt accuracy, rescues by self-correction, p50/p95 latency and tokens. Ablation: with vs. without self-correction. |
| **Observable** | Per-step trace with timings and attempt numbers; LLM calls, tokens and latency per agent role. |
| **Provider-agnostic** | `mock` (offline, deterministic, used in tests/CI) or any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, Azure…). |
| **Interfaces** | CLI (+ interactive REPL with conversation memory), FastAPI REST API, Streamlit UI. |

## Architecture

```mermaid
flowchart TD
    Q[Question] --> I[Intent analysis]
    I -->|ambiguous| C[Ask for clarification]
    I --> S[Schema discovery<br/>cache + linking + glossary]
    S --> P[Planning]
    P --> G[SQL generation]
    G --> V{Validation<br/>parse · safety · identifiers · LLM review}
    V -->|invalid| R[Error recovery]
    V -->|valid| E{Execute<br/>read-only · timeout · row cap}
    E -->|DB error| R
    R -->|patched SQL| V
    E -->|rows| VR{Verify result<br/>heuristics + LLM judge}
    VR -->|low confidence| G
    VR -->|verified| A[Answer synthesis]
    A --> OUT[Answer + SQL + rows + trace]
    R -.->|retry budget exhausted| F[Fail with diagnostics<br/>or best result + caveat]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design rationale and trade-offs.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui,openai]"

python main.py --demo                                   # 5 scenarios incl. self-correction & clarification
python main.py -q "Which products have never been ordered?" --show-trace
python main.py --interactive                            # REPL with session memory
python main.py --serve                                  # REST API -> http://127.0.0.1:8000/docs
streamlit run ui/streamlit_app.py                       # UI
python -m eval.benchmark                                # evaluation
pytest                                                  # 84 tests
```

The default `LLM_PROVIDER=mock` needs no API key. To use a real model:

```bash
export LLM_PROVIDER=openai OPENAI_API_KEY=sk-...        # PowerShell: $env:LLM_PROVIDER="openai"
python main.py -q "What is the average order value per customer country?"
```

Docker: `cp .env.example .env && docker compose up` (API on :8000, UI on :8501).

## REST API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/query` | `{"question": "...", "session_id": "optional", "include_trace": true}` |
| `GET` | `/health` | DB connectivity, provider, schema-cache stats |
| `GET` | `/schema?format=json\|text` | Introspected schema (what the model sees with `text`) |
| `POST` | `/schema/refresh` | Invalidate the schema cache after a migration |
| `GET` | `/tools` | Registered tools |
| `DELETE` | `/sessions/{id}` | Forget a conversation |

Response (abridged):

```json
{
  "status": "completed",
  "answer": "Country India, customer count 23.",
  "sql": "SELECT country, COUNT(*) AS customer_count FROM customers GROUP BY country ORDER BY customer_count DESC, country LIMIT 1",
  "columns": ["country", "customer_count"],
  "results": [{"country": "India", "customer_count": 23}],
  "confidence": 0.85, "caveats": [], "attempts": 1, "corrections": [],
  "trace": [{"step": "analyze_intent", "attempt": 0, "success": true, "duration_ms": 0.2}, "..."],
  "llm_usage": {"llm_calls": 6, "total_tokens": 2980, "calls_by_purpose": {"intent": 1, "generate": 1, "...": 1}}
}
```

Full example traces: [examples/traces.json](examples/traces.json) (regenerate with `python scripts/generate_traces.py`).

## Evaluation

`eval/dataset.json` holds 18 questions (easy → hard) with hand-written gold SQL. A
prediction counts as correct when its **result set** equals the gold result set
(order-, alias- and column-order-insensitive; numbers rounded to 2 dp), so differently
written but equivalent SQL is not penalised.

```bash
python -m eval.benchmark                         # report
python -m eval.benchmark --ablation              # max_retries=0 vs 3
python -m eval.benchmark --provider openai --output results.json
```

> **Important:** with the default `mock` provider the numbers (100% EX; 94.4% first-attempt,
> one question rescued by self-correction) only show that the harness and the correction
> loop work - the mock's rules were written for these questions. Run with a real model
> to measure model quality.

## Configuration

All settings are environment variables - see [.env.example](.env.example). The important ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` or `openai` (any OpenAI-compatible server via `OPENAI_BASE_URL`) |
| `DATABASE_URL` | `sqlite:///agentic_sql_demo.db` | SQLAlchemy URL (PostgreSQL supported by the engine layer) |
| `MAX_AGENT_RETRIES` | `3` | Extra attempts after the first (so 4 attempts max) |
| `ENABLE_LLM_VALIDATION` | `true` | LLM logic review after static checks (turn off to save one call/attempt) |
| `VERIFICATION_THRESHOLD` | `0.6` | Min verifier confidence to accept a result without a caveat |
| `QUERY_TIMEOUT_SECONDS` | `10` | Per-query wall-clock limit |
| `MAX_ROWS_RETURNED` | `1000` | Row cap; truncation is reported as a caveat |
| `MAX_TABLES_IN_PROMPT` | `8` | Above this, schema linking selects the relevant tables |

## Project layout

```
agents/          orchestrator (state machine) + one module per step, prompts.py
database/        engines (read-only + admin), AST safety check, models, seed, semantic layer
tools/           tool functions (schema, validation, execution, result checks) + registry
llm/             provider interface, OpenAI-compatible provider, deterministic mock, usage tracking
state/           typed AgentState, schema cache, session memory
services/        FastAPI app + shared request/response models
ui/              Streamlit app
eval/            gold dataset + execution-accuracy benchmark
tests/           84 tests (safety, engine, tools, orchestrator paths, API, eval)
docs/            ARCHITECTURE.md, INTERVIEW_GUIDE.md
```

## Demo database

Six tables seeded deterministically (`random.Random(42)`): `departments` (5), `employees` (50),
`customers` (100), `products` (29), `orders` (200), `order_items` (~600). Three products are
never ordered and orders span 2023-2024, so every benchmark question has a real answer.

## Limitations

- The mock provider is rule-based; real accuracy depends on the configured model.
- Schema linking is lexical (no embeddings); fine for tens of tables, not thousands.
- Session memory and the schema cache are in-process (move to Redis for multiple workers).
- No authentication or row-level security on the API - put it behind a gateway and use a
  database role that only sees permitted tables.
- Tested on SQLite; the engine has PostgreSQL read-only/timeout support but the gold SQL and
  mock rules are SQLite-flavoured.

## License

MIT
