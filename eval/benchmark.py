"""Evaluation harness: execution accuracy against gold SQL.

Metric: **execution accuracy (EX)** - the standard text-to-SQL metric used by Spider and
BIRD. A prediction is correct when its result set equals the gold query's result set
(order-insensitive, column-name-insensitive, numbers rounded to 2 dp). This rewards
semantically equivalent SQL that is written differently from the gold query.

Also reported: first-attempt accuracy (no self-correction), how often self-correction
rescued a question, latency percentiles and LLM calls/tokens per question.

    python -m eval.benchmark                      # mock provider (tests the harness)
    python -m eval.benchmark --ablation           # with vs. without self-correction
    LLM_PROVIDER=openai python -m eval.benchmark  # real model evaluation
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from agents.orchestrator import OrchestratorAgent
from database.engine import execute_read_only
from database.seed import seed_database
from llm.base import LLMProvider
from llm.factory import build_llm_provider
from state.agent_state import AgentStatus
from state.memory import SessionMemory

DATASET_PATH = Path(__file__).with_name("dataset.json")


def load_dataset(path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    return "" if v is None else str(v).strip()


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    # Sort by repr so mixed types (str/float) are orderable; ignores column names/order.
    return tuple(sorted((_normalize_value(v) for v in row.values()), key=repr))


def results_match(pred: list[dict[str, Any]], gold: list[dict[str, Any]]) -> bool:
    return Counter(map(_row_key, pred)) == Counter(map(_row_key, gold))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def evaluate(
    llm: Optional[LLMProvider] = None,
    max_retries: int = 3,
    dataset: Optional[list[dict[str, Any]]] = None,
    use_llm_validation: bool = True,
) -> dict[str, Any]:
    dataset = dataset or load_dataset()
    llm = llm or build_llm_provider()
    agent = OrchestratorAgent(llm=llm, max_retries=max_retries,
                              use_llm_validation=use_llm_validation, memory=SessionMemory())
    rows: list[dict[str, Any]] = []
    for item in dataset:
        gold = execute_read_only(item["gold_sql"]).rows
        start = time.perf_counter()
        state = agent.process(item["question"])
        latency = (time.perf_counter() - start) * 1000

        completed = state.status == AgentStatus.COMPLETED
        correct = completed and results_match(state.query_results or [], gold)
        first_sql = state.generated_sql_history[0] if state.generated_sql_history else None
        first_correct = False
        if first_sql:
            try:
                first_correct = results_match(execute_read_only(first_sql).rows, gold)
            except Exception:
                first_correct = False

        rows.append({
            "id": item["id"],
            "difficulty": item.get("difficulty", ""),
            "question": item["question"],
            "status": state.status.value,
            "correct": correct,
            "first_attempt_correct": first_correct,
            "attempts": state.attempts_made,
            "corrections": len(state.correction_attempts),
            "llm_calls": state.llm_usage.get("llm_calls", 0),
            "tokens": state.llm_usage.get("total_tokens", 0),
            "latency_ms": round(latency, 1),
            "sql": state.current_sql,
            "error": state.errors[-1].message if (state.errors and not correct) else None,
        })

    n = len(rows)
    latencies = [r["latency_ms"] for r in rows]
    by_difficulty: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = by_difficulty.setdefault(r["difficulty"] or "n/a", {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += int(r["correct"])
    for d in by_difficulty.values():
        d["accuracy"] = round(d["correct"] / d["n"], 3)

    return {
        "provider": llm.name(),
        "max_retries": max_retries,
        "questions": n,
        "execution_accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "first_attempt_accuracy": round(sum(r["first_attempt_correct"] for r in rows) / n, 3),
        "rescued_by_self_correction": sum(
            1 for r in rows if r["correct"] and not r["first_attempt_correct"]
        ),
        "completion_rate": round(sum(r["status"] == "completed" for r in rows) / n, 3),
        "avg_attempts": round(statistics.mean(r["attempts"] for r in rows), 2),
        "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 2),
        "avg_tokens": round(statistics.mean(r["tokens"] for r in rows), 1),
        "latency_ms_p50": round(_percentile(latencies, 50), 1),
        "latency_ms_p95": round(_percentile(latencies, 95), 1),
        "by_difficulty": by_difficulty,
        "results": rows,
    }


def ablation(llm: Optional[LLMProvider] = None) -> dict[str, Any]:
    """Same questions with and without the self-correction loop."""
    llm = llm or build_llm_provider()
    out = {}
    for label, retries in (("single_shot (max_retries=0)", 0), ("agent (max_retries=3)", 3)):
        report = evaluate(llm, max_retries=retries)
        out[label] = {k: report[k] for k in (
            "execution_accuracy", "completion_rate", "avg_llm_calls", "avg_tokens",
            "latency_ms_p50",
        )}
    return out


def print_report(report: dict[str, Any]) -> None:
    print(f"\nProvider: {report['provider']}   max_retries: {report['max_retries']}")
    print(f"Execution accuracy:      {report['execution_accuracy']:.1%}  "
          f"({report['questions']} questions)")
    print(f"First-attempt accuracy:  {report['first_attempt_accuracy']:.1%}")
    print(f"Rescued by correction:   {report['rescued_by_self_correction']}")
    print(f"Avg attempts / LLM calls / tokens: {report['avg_attempts']} / "
          f"{report['avg_llm_calls']} / {report['avg_tokens']}")
    print(f"Latency p50 / p95:       {report['latency_ms_p50']} ms / {report['latency_ms_p95']} ms")
    print("\n| id | difficulty | correct | attempts | question |")
    print("|----|------------|---------|----------|----------|")
    for r in report["results"]:
        mark = "yes" if r["correct"] else "NO"
        print(f"| {r['id']} | {r['difficulty']} | {mark} | {r['attempts']} | {r['question']} |")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the text-to-SQL agent")
    parser.add_argument("--provider", choices=["mock", "openai"], default=None,
                        help="Override LLM_PROVIDER")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--ablation", action="store_true",
                        help="Compare single-shot vs. self-correcting agent")
    parser.add_argument("--output", type=Path, help="Write the full JSON report here")
    args = parser.parse_args(argv)

    seed_database()
    llm = build_llm_provider(args.provider)
    if args.ablation:
        result = ablation(llm)
        print(json.dumps(result, indent=2))
    else:
        result = evaluate(llm, max_retries=args.max_retries)
        print_report(result)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
