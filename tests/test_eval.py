from eval.benchmark import evaluate, load_dataset, results_match
from llm.mock_provider import MockLLMProvider


def test_results_match_ignores_order_and_column_names() -> None:
    a = [{"x": "A", "n": 1}, {"x": "B", "n": 2.004}]
    b = [{"count": 2.0, "name": "B"}, {"name": "A", "count": 1}]
    assert results_match(a, b)


def test_results_match_respects_multiplicity_and_values() -> None:
    assert not results_match([{"n": 1}], [{"n": 1}, {"n": 1}])
    assert not results_match([{"n": 1.5}], [{"n": 1.6}])


def test_every_gold_query_runs() -> None:
    from database.engine import execute_read_only

    for item in load_dataset():
        assert execute_read_only(item["gold_sql"]).rows is not None, item["id"]


def test_evaluate_reports_metrics() -> None:
    subset = load_dataset()[:3] + [q for q in load_dataset() if q["id"] == "q11"]
    report = evaluate(MockLLMProvider(), max_retries=3, dataset=subset)
    assert report["questions"] == 4
    assert report["execution_accuracy"] == 1.0
    assert report["rescued_by_self_correction"] == 1  # q11 needs the recovery loop
    assert {"latency_ms_p50", "avg_tokens", "by_difficulty"} <= report.keys()
