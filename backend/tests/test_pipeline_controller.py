"""
Behavior tests for the ATLAS-facing POST /pipeline controller.

Boundaries mocked the same way as the engine controller tests:
graph, run persistence, and webhooks. Auth uses CORE_API_KEY.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth as legacy_auth
from app.controllers import engine, pipeline
from app.models.core_state import COREState

TEST_KEY = "pipeline-test-master-key"
SECRET = "private-vault-excerpt-do-not-log"


@pytest.fixture
def active_runs(monkeypatch):
    runs: dict = {}
    monkeypatch.setattr(engine, "_active_runs", runs)
    return runs


@pytest.fixture
def repo(monkeypatch):
    mock = MagicMock()
    mock.save_run = AsyncMock(return_value=None)
    mock.get_run = AsyncMock(return_value=None)
    monkeypatch.setattr(engine, "run_repository", mock)
    return mock


@pytest.fixture
def webhooks(monkeypatch):
    svc = MagicMock()
    svc.fire = AsyncMock(return_value=None)
    monkeypatch.setattr(engine, "get_webhook_service", lambda: svc)
    return svc


@pytest.fixture
def graph(monkeypatch):
    g = MagicMock()
    monkeypatch.setattr(engine, "get_core_graph", lambda: g)
    return g


@pytest.fixture
def client(monkeypatch, active_runs, repo, webhooks, graph):
    monkeypatch.delenv("CORE_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("CORE_API_KEY", TEST_KEY)
    added = TEST_KEY not in legacy_auth.VALID_API_KEYS
    legacy_auth.VALID_API_KEYS.add(TEST_KEY)

    app = FastAPI()
    app.include_router(pipeline.router)
    with TestClient(app) as c:
        c.headers.update({"X-API-Key": TEST_KEY})
        yield c

    if added:
        legacy_auth.VALID_API_KEYS.discard(TEST_KEY)


def _completing_invoke(response="Grounded answer"):
    def _invoke(state):
        data = state.model_dump()
        data.update(
            response=response,
            current_node="END",
            execution_history=["comprehension", "conversation"],
            intent={
                "type": "question",
                "description": "note question",
                "confidence": 0.88,
            },
            eval_result={
                "overall_status": "success",
                "confidence": 0.8,
                "meets_requirements": True,
                "quality_score": 0.8,
                "next_action": "finalize",
            },
        )
        return data

    return _invoke


class TestPipelineRun:
    def test_success_returns_atlas_pipeline_shape(self, client, graph):
        graph.get_graph.return_value.invoke.side_effect = _completing_invoke("Hi!")

        resp = client.post("/pipeline", json={"message": "hello"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["result"] == "Hi!"
        assert body["confidence"] == 0.8
        assert body["next_action"] == "finalize"
        assert body["intent_type"] == "question"
        assert body["run_id"]
        assert body["execution_history"] == ["comprehension", "conversation"]

    def test_selected_sources_reach_the_graph_and_are_redacted_on_persist(
        self, client, graph, repo, webhooks
    ):
        graph.get_graph.return_value.invoke.side_effect = _completing_invoke()

        resp = client.post(
            "/pipeline",
            json={
                "message": "Explain this note",
                "context": {
                    "digital_brain_sources": [
                        {"path": "Plan.md", "content": SECRET, "truncated": False}
                    ],
                    "conversation": {
                        "history": [{"role": "user", "content": "Earlier question"}]
                    },
                },
                "tools_available": [],
                "constraints": {"source_attribution": "cite exact path"},
            },
        )

        assert resp.status_code == 200
        invoked = graph.get_graph.return_value.invoke.call_args.args[0]
        assert isinstance(invoked, COREState)
        assert SECRET in invoked.user_input
        assert "Plan.md" in invoked.user_input
        assert "Earlier question" in invoked.user_input
        assert invoked.config["enable_tools"] is False

        persisted = [call.args[0] for call in repo.save_run.await_args_list]
        assert persisted
        for snapshot in persisted:
            dumped = str(snapshot)
            assert SECRET not in dumped
            assert "Plan.md" in dumped or snapshot["user_input"] == "Explain this note"

        started = webhooks.fire.await_args_list[0].kwargs
        assert SECRET not in str(started.get("payload", started))

    def test_listed_tools_enable_core_tools(self, client, graph):
        graph.get_graph.return_value.invoke.side_effect = _completing_invoke()
        resp = client.post(
            "/pipeline",
            json={"message": "use a tool", "tools_available": ["file_ops"]},
        )
        assert resp.status_code == 200
        invoked = graph.get_graph.return_value.invoke.call_args.args[0]
        assert invoked.config["enable_tools"] is True

    def test_missing_api_key_is_401(self, client, graph):
        client.headers.pop("X-API-Key", None)
        resp = client.post("/pipeline", json={"message": "hello"})
        assert resp.status_code == 401

    def test_empty_message_is_rejected(self, client, graph):
        resp = client.post("/pipeline", json={"message": ""})
        assert resp.status_code == 422
