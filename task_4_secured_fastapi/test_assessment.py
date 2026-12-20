from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app, get_llm_client, sessions
from app.memory import Conversation
from app.reliability import call_with_retry
from app.tools import execute_tool


class FakeLLM:
    async def chat_completion(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello from the test model"))])


class FakeCompletions:
    async def create(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hello from the test model"))])


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=FakeCompletions())


@pytest.fixture
def client():
    app.dependency_overrides[get_settings] = lambda: Settings(api_key="test-secret", openai_api_key="fake")
    app.dependency_overrides[get_llm_client] = lambda: FakeClient()
    sessions.clear()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def headers(key="test-secret"):
    return {"X-API-Key": key} if key is not None else {}


def test_health_is_public(client):
    assert client.get("/health").status_code == 200


def test_missing_key_returns_401(client):
    assert client.post("/sessions", json={}, headers=headers(None)).status_code == 401


def test_invalid_key_returns_403(client):
    assert client.post("/sessions", json={}, headers=headers("wrong")).status_code == 403


def test_create_session(client):
    response = client.post("/sessions", json={"title": "Support"}, headers=headers())
    assert response.status_code == 200
    assert response.json()["title"] == "Support"


def test_empty_message_returns_422(client):
    response = client.post("/sessions", json={}, headers=headers())
    session_id = response.json()["session_id"]
    result = client.post(f"/sessions/{session_id}/chat", json={"message": ""}, headers=headers())
    assert result.status_code == 422


def test_long_message_returns_413(client):
    response = client.post("/sessions", json={}, headers=headers())
    session_id = response.json()["session_id"]
    result = client.post(f"/sessions/{session_id}/chat", json={"message": "x" * 2001}, headers=headers())
    assert result.status_code == 413


def test_chat_and_message_history(client):
    created = client.post("/sessions", json={}, headers=headers()).json()
    session_id = created["session_id"]
    result = client.post(f"/sessions/{session_id}/chat", json={"message": "Hi"}, headers=headers())
    assert result.status_code == 200
    history = client.get(f"/sessions/{session_id}/messages", headers=headers()).json()
    assert history["messages"][-1]["content"] == "Hello from the test model"


def test_unknown_session_returns_404(client):
    result = client.get("/sessions/missing/messages", headers=headers())
    assert result.status_code == 404


def test_order_tool_returns_error_for_missing_order():
    assert execute_tool("get_order_status", {"order_id": "9999"}) == {"error": "Order 9999 not found"}


def test_tool_argument_and_unknown_tool_errors():
    assert "error" in execute_tool("calculate_discount", {"amount": -2, "customer_tier": "gold"})
    assert "error" in execute_tool("missing_tool", {})
    assert "error" in execute_tool("get_order_status", "not-json")


def test_conversation_keeps_early_fact_in_summary():
    conversation = Conversation()
    conversation.add("system", "You are a helpful assistant.")
    conversation.add("user", "My project codename is Bluebird.")
    for number in range(14):
        conversation.add("user", f"Please remember detail {number}. " + "extra context " * 80)
        conversation.add("assistant", f"I have noted detail {number}. " + "response context " * 80)
    trimmed = conversation.fit_budget(history_budget=300, output_budget=100)
    assert "Bluebird" in conversation.summary
    assert trimmed


def test_retry_succeeds_after_two_transient_failures():
    attempts = {"count": 0}

    class TransientError(Exception):
        status_code = 429

    def retryable_call():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientError("temporary rate limit")
        return "ok"

    assert call_with_retry(retryable_call) == "ok"
    assert attempts["count"] == 3


def test_401_is_not_retryable():
    class UnauthorizedError(Exception):
        status_code = 401
    from app.reliability import is_retryable_llm_error
    assert not is_retryable_llm_error(UnauthorizedError())
