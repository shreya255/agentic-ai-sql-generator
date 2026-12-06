# Interview guide

How to present this project, what to demo, and answers to the questions you will
probably get. Read [ARCHITECTURE.md](ARCHITECTURE.md) first.

---

## 1. The pitch

**30 seconds.**
"It's a text-to-SQL agent. You ask a question in English and it returns validated,
read-only SQL, the rows, a plain-English answer and a full trace. The interesting part is
reliability: it grounds the model in the live schema, checks every query deterministically
before it runs, executes on a read-only connection with a timeout, verifies the result, and
fixes its own mistakes within a bounded retry budget. I evaluate it with execution accuracy
against gold SQL, the same metric Spider and BIRD use."

**2 minutes: go through the state machine.**
1. *Intent*: what's being asked. If it can't be answered as asked, it asks for clarification instead of guessing.
2. *Schema*: live introspection, cached, rendered compactly with real column values and a business glossary. Large schemas go through schema linking.
3. *Plan → generate*: the prompt includes every failed attempt so far.
4. *Validate*: sqlglot parses the query, a safety check runs on the AST, and every table and column must exist. Only then does an optional LLM review run.
5. *Execute*: read-only connection, timeout, row cap.
6. *Verify*: heuristics plus an LLM judge give a confidence score.
7. Hard failures go to an error-recovery agent that patches the SQL. Soft failures go back to generation with the verifier's feedback. The number of attempts is bounded.
8. *Synthesize* the answer. All steps are traced, with token usage per agent role.

---

## 2. Live demo script (about 5 minutes)

```bash
python main.py --demo
```
Point out:
1. **Q1 (happy path)**: 8 steps, 6 LLM calls. The trace shows each step with timings.
2. **Q2 "Total revenue by product category" (self-correction)**: the first SQL uses
   `p.category_name`. Static validation catches `Unknown column: category_name` *before
   the database is touched*. Recovery fixes it and attempt 1 succeeds. Also note the
   `status <> 'cancelled'` filter, which comes from the glossary, not the question.
3. **"Show me the numbers"**: clarification instead of a guess.

Then:
```bash
python main.py -q "Which products have never been ordered?" --json   # full state object
python -m eval.benchmark --ablation                                    # accuracy vs. cost
streamlit run ui/streamlit_app.py                                      # UI: chart, trace, correction box
```
Safety demo (in a Python shell):
```python
from database.safety import validate_sql_safety
validate_sql_safety("WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d")
# (False, 'Forbidden operation in query: Delete')
validate_sql_safety("SELECT * FROM orders WHERE status = 'DROP'")   # (True, None): no false positive
from database.engine import execute_read_only
execute_read_only("DELETE FROM orders")   # fails at the DB layer: attempt to write a readonly database
```

**Be upfront about the mock.** "The demo runs on a deterministic mock so it works offline
and in CI. Its rules were written for the demo schema, so the 100% only shows that the
harness and the loop work. For model quality I run the same benchmark with
`--provider openai`." Before the interview, run it with a real key and memorise the numbers:
```bash
$env:LLM_PROVIDER="openai"; $env:OPENAI_API_KEY="sk-..."   # PowerShell
python -m eval.benchmark --ablation
```

---

## 3. Questions you should expect

**Is this really an "agent", or a pipeline?**
It's a *workflow* agent: the control flow is a deterministic state machine and the LLM
runs inside each step. It is still agentic in the parts that matter: it reacts to tool
feedback (DB errors, validation errors, verification results), corrects itself, keeps
state across attempts, and decides when to ask for clarification. I picked this over a
free-form tool-calling loop on purpose, because text-to-SQL has a known structure.
Fixed steps give predictable latency, bounded cost (at most 15 LLM calls, 6 on the happy
path) and testable behaviour. Tools are already in a registry, so model-driven tool
selection could be added for exploratory questions.

**How do you stop it from running destructive SQL?**
There are three independent layers. (1) A check on the parsed AST: exactly one statement,
the root must be a SELECT or set operation, and no write/DDL/PRAGMA/ATTACH/SELECT INTO node
may appear anywhere, so `WITH ... DELETE ... RETURNING` is caught. Dangerous functions are
also blocked. (2) The connection itself is read-only (`PRAGMA query_only`, or read-only
transactions on Postgres). A test shows a DELETE fails even when layer 1 is bypassed.
(3) A timeout and a row cap. In production I'd add a DB role that can only SELECT the
tables the user is allowed to see. The LLM must never be the access-control layer.

**Why not regexes for safety?** They fail both ways. They block legitimate queries
(`WHERE note = 'DROP'`) and miss writes hidden in CTEs or behind comments. An AST knows
what each token means.

**What about prompt injection, e.g. a malicious value in the data?**
The model only sees data in the verify and synthesize steps, and by then the SQL has
already run. Whatever the model is tricked into, the worst outcome is a read-only SELECT
on tables the connection can see, inside the time and row limits. Wrong answers are the
residual risk, not data damage. Mitigations: least-privilege DB role, delimit data in
prompts, and don't give the synthesizer any tools.

**How do you handle hallucinated tables and columns?**
Deterministically. sqlglot's `qualify` resolves every column against the introspected
schema. An unknown identifier fails validation with a precise message such as `Unknown
column: category_name`. That message goes to the recovery step, and no DB round-trip or
LLM review is spent on it.

**How does it scale to a warehouse with 500 tables?**
Schema linking. Tables are ranked against the question (names, columns, sample values,
descriptions), the top N are kept, and FK neighbours are added so joins still work. It's
lexical today. The next steps are embeddings over table and column docs, and per-domain
sub-schemas. The schema is also cached with a TTL, and `/schema/refresh` clears the cache
after a migration.

**How do you evaluate it?**
With execution accuracy: run the predicted SQL and the gold SQL, then compare the
normalised result multisets. That rewards equivalent SQL written differently, which
exact-match scoring would penalise. I also report first-attempt accuracy, questions
rescued by self-correction, completion rate, attempts, tokens and p50/p95 latency. The
ablation compares accuracy with and without the retry loop against what the loop costs.
EX can give false positives when a wrong query happens to return the right rows, so
questions need discriminative answers. 18 questions is a smoke test. In production I'd
grow the set from real traffic and failures.

**How do you test something that calls an LLM?**
I separate it from the LLM. The `LLMProvider` interface lets tests inject a scripted
fake that answers per agent role. It can return always-broken SQL, garbage JSON, a low
confidence score, an outage or an unsafe query. Each test then asserts on the state
machine: attempts are bounded, no recovery call happens after the last attempt, unsafe
SQL never reaches `execute_sql`, and a reviewer's "correction" must still pass the static
checks. There are 84 tests and they run in about a second.

**What happens when the LLM returns malformed output?**
`extract_json` handles code fences and surrounding prose. Every step has a safe fallback.
An unparseable plan becomes a single-query plan. An unparseable review falls back to the
static checks that already passed. An unparseable answer is built directly from the rows.
If the provider is down, the run ends `FAILED` with a clear error and never a 500.

**Why have both a recovery agent and regeneration?**
A hard failure comes with an error message, so a targeted patch is cheap and precise.
A soft failure ("this result looks wrong") has nothing to patch, so the generator starts
over with the verifier's feedback. Both add to the failed-attempts list in the next prompt.

**How do you control latency and cost?**
The happy path makes 6 calls and the worst case is capped at 15. Usage is tracked per
role, so I can see where tokens go. Levers: turn off the LLM review
(`ENABLE_LLM_VALIDATION=false`, since the static checks cover most errors), use a cheaper
model for intent, verify and synthesize and a stronger one for generate and recover, skip
synthesis for single-value results, and cache SQL by question and schema version.

**Why not LangChain or LangGraph?**
The core is about 300 lines of explicit state machine with typed state, and I can read
and test every transition. LangGraph would be a reasonable fit, since this already is a
graph with typed state. Mapping it over would be mechanical if we wanted its
checkpointing and tracing. I didn't want framework abstractions hiding the logic I
needed to debug.

**How does multi-turn conversation work?**
`session_id` keys a bounded LRU store of the last N turns (question and SQL). The history
goes into the intent and generation prompts, so "now only for 2024" can build on the
previous SQL. It's in-process today and would move to Redis with multiple workers.

**How would you add Postgres or Snowflake?**
`DATABASE_URL` and `SQL_DIALECT` change. sqlglot already parses and validates many
dialects, and the engine already handles read-only mode and the timeout for Postgres.
The gold set and the glossary hints (e.g. `strftime`) are SQLite-specific and would need
dialect variants.

**What are the weaknesses?**
(Say these unprompted; it builds credibility.) The LLM-as-judge verifier shares the
generator's blind spots, which is why hard heuristics cap its confidence. Linking is
lexical. The benchmark is small. The mock isn't a model. There's no auth on the API. And
a query that's plausible but semantically wrong (e.g. counting the wrong thing) can still
get through. The real fix for that is better gold data and a semantic layer, not more LLM
calls.

**What would you do next?**
1. Real-model benchmark plus a larger eval set built from production questions.
2. Retrieve few-shot examples from past successful (question, SQL) pairs.
3. Embedding-based schema linking.
4. A SQL cache keyed on question and schema version.
5. OpenTelemetry tracing and an accuracy, cost and latency dashboard.
6. AuthN/Z with per-tenant DB roles.

---

## 4. Numbers to know

| | |
|---|---|
| LLM calls | 6 on the happy path, at most 15 with `MAX_AGENT_RETRIES=3` |
| Attempts | 1 + `MAX_AGENT_RETRIES` (default 4) |
| Safety layers | AST check, read-only connection, timeout, row cap |
| Tests | 84 (pytest, about 1 s, isolated temp DB) |
| Eval | 18 gold questions (easy/medium/hard), execution accuracy |
| Demo DB | 6 tables, deterministic seed (42), 200 orders, 613 line items |

## 5. Bugs found and fixed while hardening the project (good "tell me about a bug" stories)

- **Every query returned `SELECT 1`.** The original mock matched keywords anywhere in the
  prompt. The generator prompt contains the word "schema", so the "describe schema" branch
  answered every SQL request. The tests passed anyway because they only checked the shape
  of the output, not correctness. Fix: route the mock on the *purpose* of the call, and
  test real results (e.g. employee counts summing to 50). Lesson: tests that only check
  shape give false confidence.
- **Recovered SQL was thrown away.** The recovery agent's corrected query was computed,
  logged and then ignored. The next loop iteration regenerated from scratch. Fix: the
  correction becomes the next attempt's candidate, and a test asserts the correction
  succeeds.
- **"Read-only" wasn't.** The README claimed DB-level read-only execution, but the
  connection could write. Fix: separate admin and read-only engines, plus a test that
  proves it.
- **The safety regexes both over- and under-blocked.** Any semicolon anywhere (even in a
  string) was treated as "multiple statements". Meanwhile `WITH ... DELETE` would have
  passed because only the first keyword was checked. Fix: an AST-based check.
- **`MAX_AGENT_RETRIES=0` meant zero attempts**, which made the "single-shot" baseline
  in the old architecture comparison fail every question. Fix: attempts = 1 + retries, so
  the ablation is now meaningful.
- **The CLI ignored `LLM_PROVIDER`**: it hard-coded the mock, so `openai` never ran.
