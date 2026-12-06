"""Command-line entry points.

    python main.py -q "Top 5 customers by number of orders"
    python main.py -q "..." --show-trace --json
    python main.py --demo
    python main.py                        # interactive REPL (same as --interactive)
    python main.py --serve                # FastAPI on API_HOST:API_PORT
    python -m eval.benchmark              # evaluation
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from typing import Optional

from config.settings import get_settings, reset_settings
from database.seed import seed_database
from state.agent_state import AgentState

DEMO_QUESTIONS = [
    "How many employees are in each department?",
    "Total revenue by product category",  # shows self-correction (mock makes a deliberate mistake)
    "List the top 5 customers by number of orders.",
    "Which products have never been ordered?",
    "Show me the numbers",  # ambiguous -> clarification
]


def setup_logging(level: str = "WARNING") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.WARNING),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _configure(provider: Optional[str], log_level: str) -> None:
    import os

    if provider:
        os.environ["LLM_PROVIDER"] = provider
        reset_settings()
    setup_logging(log_level)
    seed_database()


def print_state(state: AgentState, show_trace: bool = False, max_rows: int = 10) -> None:
    print(f"\nStatus:   {state.status.value}")
    print(f"Answer:   {state.final_answer}")
    if state.current_sql:
        print(f"SQL:      {state.current_sql}")
    if state.query_results:
        cols = state.result_columns
        trunc = ", truncated" if state.results_truncated else ""
        print(f"\nResults ({state.row_count} rows{trunc}):")
        print("  " + " | ".join(cols))
        for row in state.query_results[:max_rows]:
            print("  " + " | ".join(str(row.get(c)) for c in cols))
        if state.row_count > max_rows:
            print(f"  ... {state.row_count - max_rows} more")
    if state.caveats:
        print("\nCaveats: " + "; ".join(state.caveats))
    usage = state.llm_usage
    print(f"\nAttempts: {state.attempts_made}  Corrections: {len(state.correction_attempts)}  "
          f"LLM calls: {usage.get('llm_calls', 0)}  Tokens: {usage.get('total_tokens', 0)}  "
          f"Time: {state.total_duration_ms:.0f} ms")
    if show_trace:
        print("\nTrace:")
        for tc in state.tool_call_log:
            mark = "ok " if tc.success else "ERR"
            line = f"  [{mark}] attempt {tc.attempt}  {tc.tool_name:<20} {tc.duration_ms:>8.1f} ms"
            if tc.error_message:
                line += f"  -> {tc.error_message}"
            print(line)
        for c in state.correction_attempts:
            print(f"  correction: {c.details}")
            print(f"    before: {c.original_sql}\n    after:  {c.corrected_sql}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Agentic text-to-SQL")
    parser.add_argument("--question", "-q", help="Natural-language question")
    parser.add_argument("--session", help="Session id (enables follow-up questions)")
    parser.add_argument("--provider", choices=["mock", "openai"], help="Override LLM_PROVIDER")
    parser.add_argument("--show-trace", action="store_true", help="Print the step-by-step trace")
    parser.add_argument("--json", action="store_true", help="Print the full agent state as JSON")
    parser.add_argument("--demo", action="store_true", help="Run the demo questions")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL")
    parser.add_argument("--serve", action="store_true", help="Start the REST API")
    parser.add_argument("--reset-db", action="store_true", help="Recreate the demo database")
    parser.add_argument("--log-level", default="WARNING",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    if args.reset_db:
        seed_database(reset=True)
    _configure(args.provider, args.log_level)

    if args.serve:
        run_server()
        return 0

    from agents.orchestrator import OrchestratorAgent

    agent = OrchestratorAgent()
    if args.demo:
        for q in DEMO_QUESTIONS:
            print("\n" + "=" * 78 + f"\nQ: {q}")
            print_state(agent.process(q), show_trace=True, max_rows=5)
        return 0

    # With no question, default to the REPL when run from a terminal (e.g. an editor's Run
    # button); when stdin is piped/redirected, fall through to the help text instead.
    interactive = args.interactive or (not args.question and sys.stdin.isatty())
    if interactive:
        session = args.session or str(uuid.uuid4())
        print(f"Agentic SQL - session {session[:8]}. Ask a question about the demo database,")
        print("e.g. 'Total revenue by product category'. Type 'exit' to quit, "
              "or run with --help for other modes.")
        while True:
            try:
                q = input("\n? ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                print_state(agent.process(q, session_id=session), show_trace=args.show_trace)
        return 0

    if args.question:
        state = agent.process(args.question, session_id=args.session)
        if args.json:
            print(state.model_dump_json(indent=2))
        else:
            print_state(state, show_trace=args.show_trace)
        return 0 if state.status.value != "failed" else 1

    parser.print_help()
    return 0


def run_demo() -> None:
    main(["--demo"])


def run_benchmark() -> None:
    from eval.benchmark import main as bench_main

    bench_main([])


def run_server() -> None:
    # pyrefly: ignore[missing-import]
    import uvicorn

    settings = get_settings()
    uvicorn.run("services.api:app", host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    sys.exit(main())
