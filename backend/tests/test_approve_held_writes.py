"""
Approving held writes over the engine API (POST /engine/runs/{id}/approve).

Real: the engine controller, COREGraph, ReasoningAgent, ActionGuard and the file
tool (on a temporary workspace). Stubbed: the LLM agents and persistence.

Sentinel-value contract:
- Ignore config["approved_actions"] -> a new plan writes a file the user never
  saw -> test_bound_approval_holds_a_different_target_or_content fails
- Re-plan on approval -> test_approve_runs_exactly_what_was_shown fails
- Run every waiting step as approved -> a write the user was not shown runs
  -> test_write_behind_an_approved_write_is_asked_about fails
- Re-run the whole plan -> an earlier approved write repeats -> same test fails
- Allow a second approval -> test_approval_is_single_use fails
- Keep approvals on the stored state -> streaming the run again writes without
  asking -> test_streaming_an_approved_run_again_asks_again fails
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.core.langgraph.core_graph_v2 as cg
from app.auth import require_api_key
from app.controllers import engine
from app.core import security
from app.core.security import get_api_key
from app.core.agents.action_guard import ActionGuard, action_id
from app.core.agents.reasoning_agent import ReasoningAgent
from app.core.tools.dispatcher import ToolDispatcher
from app.models.core_state import (
    EvaluationResult,
    ExecutionPlan,
    PlanStep,
    UserIntent,
)

KEY = "approve-test-key"


def _write(id_, path, content="x", deps=None):
    return PlanStep(
        id=id_,
        name=f"write {path}",
        description=f"the agent says it writes {path}",
        tool="file_operations",
        params={"action": "write", "path": path, "content": content},
        dependencies=deps or [],
    )


def _plan(*steps):
    return ExecutionPlan(goal="g", steps=list(steps))


@pytest.fixture
def graph(monkeypatch, tmp_path):
    monkeypatch.delenv("CORE_CONFIRM_WRITES", raising=False)
    monkeypatch.setenv("CORE_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(cg, "record_pipeline_run", MagicMock())
    with patch.multiple(
        cg,
        ComprehensionAgent=MagicMock(),
        OrchestrationAgent=MagicMock(),
        EvaluationAgent=MagicMock(),
    ):
        g = cg.COREGraph()
    agent = ReasoningAgent.__new__(ReasoningAgent)
    agent.model = "test"
    agent.tool_dispatcher = ToolDispatcher(workspace_dir=str(tmp_path))
    g.reasoning_agent = agent
    g.comprehension_agent.detect_ambiguities.return_value = []
    g.comprehension_agent.analyze_intent.return_value = UserIntent(
        type="task", description="t", confidence=0.95
    )
    g.evaluation_agent.evaluate_execution.side_effect = lambda **kw: EvaluationResult(
        overall_status="success",
        confidence=0.9,
        meets_requirements=True,
        quality_score=0.8,
    )
    return g


@pytest.fixture
def client(monkeypatch, graph):
    monkeypatch.delenv("CORE_AUTH_DISABLED", raising=False)
    monkeypatch.setenv("CORE_API_KEY", KEY)
    repo = MagicMock(
        save_run=AsyncMock(return_value=None), get_run=AsyncMock(return_value=None)
    )
    monkeypatch.setattr(engine, "run_repository", repo)
    monkeypatch.setattr(engine, "_active_runs", {})
    monkeypatch.setattr(engine, "get_core_graph", lambda: graph)
    monkeypatch.setattr(
        engine, "get_webhook_service", lambda: MagicMock(fire=AsyncMock())
    )
    app = FastAPI()
    app.include_router(engine.router)
    app.dependency_overrides[require_api_key] = lambda: KEY
    with TestClient(app) as c:
        c.headers.update({"X-API-Key": KEY})
        c.repo = repo
        yield c


def _events(resp):
    assert resp.status_code == 200, resp.text
    return [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]


def _held(events):
    found = [e for e in events if e["event"] == "confirmation_required"]
    return found[0] if found else None


def _run(client, run_id="run-1"):
    return _events(client.get(f"/engine/runs/{run_id}/stream?user_input=save+it"))


def _approve(client, held):
    return client.post(
        f"/engine/runs/{held['run_id']}/approve",
        json={"approved_actions": [s["action_id"] for s in held["steps"]]},
    )


# ---------------------------------------------------------------------------
# What the UI is told
# ---------------------------------------------------------------------------


def test_stream_reports_held_steps_with_full_params(client, graph, tmp_path):
    long_path = "d/" + "a" * 150 + ".txt"
    graph.orchestration_agent.create_plan.return_value = _plan(
        _write("w", long_path, "secret plan"), _write("w2", "b.txt", deps=["w"])
    )
    events = _run(client)

    held = _held(events)
    assert held["run_id"] == "run-1"
    [step] = held["steps"]
    assert step["capability_id"] == "file_operations.write"
    assert step["side_effect"] == "write"
    assert step["effect"].startswith("Write or create a file")  # registry text
    assert step["params"]["path"] == long_path
    assert step["params"]["content"] == "secret plan"
    assert step["target"].endswith("…")  # a cut target says so
    assert held["waiting_steps"] == ["write b.txt"]
    # Last thing before the end, so the run is ready to be approved.
    assert [e["event"] for e in events][-2:] == ["confirmation_required", "complete"]
    assert list(tmp_path.iterdir()) == []


def test_run_stream_and_run_report_held_steps(client, graph):
    graph.orchestration_agent.create_plan.side_effect = lambda **kw: _plan(
        _write("w", "a.txt")
    )
    events = _events(client.post("/engine/run/stream", json={"input": "save it"}))
    assert [e["event"] for e in events][-2:] == ["confirmation_required", "result"]
    assert _held(events)["run_id"] == events[0]["run_id"]

    body = client.post("/engine/run", json={"input": "save it"}).json()
    assert [p["target"] for p in body["pending_confirmations"]] == ["a.txt"]


# ---------------------------------------------------------------------------
# Approving
# ---------------------------------------------------------------------------


def test_approve_runs_exactly_what_was_shown(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.side_effect = [
        _plan(_write("w", "shown.txt", "shown")),
        _plan(_write("w", "other.txt", "other")),  # what a re-plan would do
    ]
    held = _held(_run(client))
    events = _events(_approve(client, held))

    assert [p.name for p in tmp_path.iterdir()] == ["shown.txt"]
    assert (tmp_path / "shown.txt").read_text() == "shown"
    assert graph.orchestration_agent.create_plan.call_count == 1
    assert _held(events) is None
    assert events[-1]["response"].startswith("Wrote 5 chars")

    new = engine._active_runs[events[0]["run_id"]]
    assert new.run_id != "run-1" and new.resumed_from == "run-1"
    assert new.config["approved_capabilities"] == ["file_operations.write"]
    assert new.pending_confirmations == []
    # Both the approval and its outcome are stored.
    assert {c.args[0]["run_id"] for c in client.repo.save_run.call_args_list} == {
        "run-1",
        new.run_id,
    }


def test_write_behind_an_approved_write_is_asked_about(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.return_value = _plan(
        _write("a", "a.txt"), _write("b", "b.txt", deps=["a"])
    )
    first = _held(_run(client))
    assert [s["target"] for s in first["steps"]] == ["a.txt"]

    second = _held(_events(_approve(client, first)))
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]
    assert [s["target"] for s in second["steps"]] == ["b.txt"]

    (tmp_path / "a.txt").write_text("edited by the user")
    assert _held(_events(_approve(client, second))) is None
    assert (tmp_path / "b.txt").exists()
    # The first write was already done: approving the second does not repeat it.
    assert (tmp_path / "a.txt").read_text() == "edited by the user"


def test_approving_some_steps_holds_the_others(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.return_value = _plan(
        _write("a", "a.txt"), _write("b", "b.txt")
    )
    held = _held(_run(client))
    held["steps"] = held["steps"][:1]
    again = _held(_events(_approve(client, held)))
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]
    assert [s["target"] for s in again["steps"]] == ["b.txt"]


def test_failed_approved_step_blocks_dependents_as_failed(client, graph):
    graph.orchestration_agent.create_plan.return_value = _plan(
        _write("a", "../outside.txt"), _write("b", "b.txt", deps=["a"])
    )
    events = _events(_approve(client, _held(_run(client))))
    assert _held(events) is None
    state = engine._active_runs[events[0]["run_id"]]
    assert [(b.step_id, b.kind) for b in state.blocked_actions] == [
        ("b", "dependency_failed")
    ]


def test_approval_is_single_use(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    held = _held(_run(client))
    _events(_approve(client, held))
    (tmp_path / "a.txt").unlink()
    assert _approve(client, held).status_code == 409
    assert not (tmp_path / "a.txt").exists()


def test_streaming_an_approved_run_again_asks_again(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.side_effect = lambda **kw: _plan(
        _write("a", "a.txt")
    )
    events = _events(_approve(client, _held(_run(client))))
    (tmp_path / "a.txt").unlink()
    assert _held(_run(client, events[0]["run_id"])) is not None
    assert not (tmp_path / "a.txt").exists()


def test_approve_works_after_a_restart(client, graph, tmp_path, monkeypatch):
    """The held run then comes from the database, not from memory."""
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    held = _held(_run(client))
    stored = engine._active_runs.pop("run-1").model_dump(mode="json")
    monkeypatch.setattr(
        engine.run_repository,
        "get_run",
        AsyncMock(return_value={"run_id": "run-1", "state": stored}),
    )
    assert _approve(client, held).status_code == 200
    assert (tmp_path / "a.txt").exists()


@pytest.mark.parametrize("actions", [["*"], ["file_operations.write"], ["0" * 64]])
def test_approve_accepts_only_shown_actions(client, graph, tmp_path, actions):
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    _run(client)
    resp = client.post("/engine/runs/run-1/approve", json={"approved_actions": actions})
    assert resp.status_code == 409
    assert list(tmp_path.iterdir()) == []


def test_approve_rejects_empty_unknown_and_unfinished(client, graph):
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    held = _held(_run(client))
    url = "/engine/runs/run-1/approve"
    assert client.post(url, json={"approved_actions": []}).status_code == 422
    assert _approve(client, {**held, "run_id": "nope"}).status_code == 404
    engine._active_runs["run-1"].completed_at = None
    assert _approve(client, held).status_code == 409


@pytest.mark.parametrize(
    "permission,allowed", [("role:viewer", False), ("role:agent", True)]
)
def test_approve_needs_the_agent_role(client, graph, tmp_path, permission, allowed):
    """The same role as starting a run: a key that can only watch can't approve."""
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    held = _held(_run(client))
    client.app.dependency_overrides[get_api_key] = lambda: {"permissions": [permission]}
    assert _approve(client, held).status_code == (200 if allowed else 403)
    assert (tmp_path / "a.txt").exists() is allowed


# ---------------------------------------------------------------------------
# Binding for callers that send config themselves
# ---------------------------------------------------------------------------


def _post_run(client, **config):
    return client.post(
        "/engine/run", json={"input": "save it", "config": config}
    ).json()


def test_capability_only_approval_still_works(client, graph, tmp_path):
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    body = _post_run(client, approved_capabilities=["file_operations.write"])
    assert body["pending_confirmations"] == []
    assert (tmp_path / "a.txt").exists()


@pytest.mark.parametrize(
    "planned,runs",
    [
        (_write("new-id", "a.txt", "x"), True),
        (_write("a", "other.txt", "x"), False),
        (_write("a", "a.txt", "different"), False),
    ],
)
def test_bound_approval_holds_a_different_target_or_content(
    client, graph, tmp_path, planned, runs
):
    shown = action_id(_write("a", "a.txt", "x"))
    graph.orchestration_agent.create_plan.return_value = _plan(planned)
    body = _post_run(
        client,
        approved_capabilities=["file_operations.write"],
        approved_actions=[shown],
    )
    assert bool(list(tmp_path.iterdir())) is runs
    assert bool(body["pending_confirmations"]) is not runs


@pytest.mark.parametrize("actions", [None, [], ["*"]])
def test_approved_actions_never_widen_approval(client, graph, tmp_path, actions):
    """Present but empty (or "*") approves nothing: only leaving it out is unbound."""
    graph.orchestration_agent.create_plan.return_value = _plan(_write("a", "a.txt"))
    body = _post_run(client, approved_capabilities=["*"], approved_actions=actions)
    assert len(body["pending_confirmations"]) == 1
    assert list(tmp_path.iterdir()) == []


def test_action_without_its_capability_is_held():
    step = _write("a", "a.txt")
    guard = ActionGuard(approved=[], approved_actions=[action_id(step)])
    assert guard.check_confirmation(step) is not None
