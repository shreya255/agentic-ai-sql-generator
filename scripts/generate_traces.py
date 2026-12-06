"""Regenerate examples/traces.json from real (mock-provider) runs of the agent.

    python scripts/generate_traces.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.orchestrator import OrchestratorAgent  # noqa: E402
from database.seed import seed_database  # noqa: E402
from llm.mock_provider import MockLLMProvider  # noqa: E402
from services.query_service import state_to_response  # noqa: E402

SCENARIOS = {
    "successful_query": "How many employees are in each department?",
    "self_correction": "Total revenue by product category",
    "clarification_needed": "Show me the numbers",
    "time_series": "What is the monthly revenue for 2024?",
}


def main() -> None:
    seed_database()
    agent = OrchestratorAgent(llm=MockLLMProvider())
    out = []
    for scenario, question in SCENARIOS.items():
        resp = state_to_response(agent.process(question)).model_dump()
        resp["results"] = (resp["results"] or [])[:5]
        for key in ("session_id", "run_id", "duration_ms"):
            resp.pop(key)
        for step in resp["trace"]:
            step.pop("duration_ms")
        resp["llm_usage"].pop("llm_latency_ms", None)
        out.append({"scenario": scenario, "question": question, **resp})
    path = ROOT / "examples" / "traces.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
