import pytest
from fastapi.testclient import TestClient

from services.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["database"] == "ok"


def test_query_end_to_end(client: TestClient) -> None:
    resp = client.post("/query", json={"question": "How many customers do we have?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["results"] == [{"customer_count": 100}]
    assert body["columns"] == ["customer_count"]
    assert [t["step"] for t in body["trace"]][:3] == ["analyze_intent", "discover_schema",
                                                       "create_plan"]
    assert body["llm_usage"]["llm_calls"] >= 5


def test_query_without_trace(client: TestClient) -> None:
    body = client.post("/query", json={"question": "How many customers do we have?",
                                       "include_trace": False}).json()
    assert body["trace"] == []


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {},
                                     {"question": "x" * 1001}])
def test_invalid_requests_are_rejected(client: TestClient, payload: dict) -> None:
    assert client.post("/query", json=payload).status_code == 422


def test_session_id_is_returned_and_reusable(client: TestClient) -> None:
    first = client.post("/query", json={"question": "How many orders are there in each status?",
                                        "session_id": "abc"}).json()
    assert first["session_id"] == "abc"
    assert client.delete("/sessions/abc").json()["status"] == "cleared"


def test_schema_and_tools(client: TestClient) -> None:
    assert "orders" in client.get("/schema").json()
    assert client.get("/schema", params={"format": "text"}).json()["schema"].startswith("TABLE")
    assert client.post("/schema/refresh").status_code == 200
    names = {t["name"] for t in client.get("/tools").json()}
    assert "execute_query" in names
