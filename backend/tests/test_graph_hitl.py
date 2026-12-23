"""Slice 1.25: graph wait_for_event holds as awaiting_hitl and resumes on grant."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.agents.reasoning_agent import AWAITING_HITL
from app.core.langgraph.core_graph_v2 import COREGraph
from app.models.core_state import (
    COREState,
    EvaluationResult,
    ExecutionPlan,
    PlanStep,
    StepResult,
)
from app.services.graph_eval import judge_graph_trace


def _hitl_spec() -> dict:
    return {
        "schema_version": 1,
        "graph_id": "g-hitl",
        "goal": "delete archive",
        "nodes": [
            {
                "id": "hold-1",
                "kind": "wait_for_event",
                "params": {"event_type": "hitl_grant"},
            }
        ],
        "edges": [{"from": "START", "to": "hold-1"}, {"from": "hold-1", "to": "END"}],
    }


def _graph() -> COREGraph:
    return COREGraph.__new__(COREGraph)


def test_graph_wait_records_awaiting_hitl():
    graph = _graph()
    state = COREState(
        user_input="delete archive",
        plan=ExecutionPlan(
            goal="delete archive",
            steps=[
                PlanStep(
                    id="hold-1",
                    name="approve delete",
                    description="human check",
                    requires_hitl=True,
                )
            ],
        ),
        graph_spec=_hitl_spec(),
    )

    graph.reasoning_node(state)

    assert len(state.step_results) == 1
    held = state.step_results[0]
    assert held.step_id == "hold-1"
    assert held.status == "failure"
    assert held.error == AWAITING_HITL
    assert held.outputs.get("status") == "waiting"


def test_graph_wait_grant_resumes_as_success():
    graph = _graph()
    state = COREState(
        user_input="delete archive",
        plan=ExecutionPlan(
            goal="delete archive",
            steps=[
                PlanStep(
                    id="hold-1",
                    name="approve delete",
                    description="human check",
                    requires_hitl=True,
                )
            ],
        ),
        graph_spec=_hitl_spec(),
    )
    state.config["hitl_grants"] = ["hold-1"]

    graph.reasoning_node(state)

    assert len(state.step_results) == 1
    granted = state.step_results[0]
    assert granted.status == "success"
    assert granted.error is None
    assert granted.outputs.get("status") == "success"


def test_granted_wait_for_event_trace_can_finalize():
    verdict = judge_graph_trace(
        {
            "status": "completed",
            "nodes": [
                {"id": "hold-1", "kind": "wait_for_event", "status": "success"},
            ],
        }
    )
    assert verdict["passed"] is True
    assert verdict["next_action"] == "finalize"


def test_graph_wait_evaluation_asks_user_even_if_model_finalizes():
    graph = _graph()
    graph.evaluation_agent = MagicMock()
    graph.evaluation_agent.evaluate_execution.return_value = EvaluationResult(
        overall_status="success",
        confidence=0.9,
        meets_requirements=True,
        quality_score=0.9,
        next_action="finalize",
        feedback="looks done",
    )
    state = COREState(
        user_input="delete archive",
        plan=ExecutionPlan(
            goal="delete archive",
            steps=[
                PlanStep(
                    id="hold-1",
                    name="approve delete",
                    description="human check",
                    requires_hitl=True,
                )
            ],
        ),
        graph_spec=_hitl_spec(),
    )

    graph.reasoning_node(state)
    graph.evaluation_node(state)

    assert state.eval_result is not None
    assert state.eval_result.next_action == "ask_user"
    assert state.eval_result.meets_requirements is False


def test_graph_reasoning_requests_evaluation_after_failed_node():
    graph = _graph()
    state = COREState(
        user_input="run graph",
        plan=ExecutionPlan(
            goal="two nodes",
            steps=[
                PlanStep(id="n1", name="first", description="first"),
                PlanStep(id="n2", name="second", description="second"),
            ],
        ),
        graph_spec={
            "schema_version": 1,
            "graph_id": "g-fail",
            "goal": "two nodes",
            "nodes": [
                {"id": "n1", "kind": "llm_call", "params": {"instruction": "first"}},
                {"id": "n2", "kind": "llm_call", "params": {"instruction": "second"}},
            ],
            "edges": [],
        },
    )
    state.config["per_step_eval"] = True

    with patch(
        "app.dependencies.get_openai_client_sync",
        side_effect=RuntimeError("no provider"),
    ):
        graph.reasoning_node(state)

    assert [r.step_id for r in state.step_results] == ["n1"]
    assert state.step_results[0].status == "failure"
    assert state.config.get("per_step_eval_requested") is True
    assert state.config.get("evaluation_requested_after_step") is True


def test_graph_reasoning_joins_successful_nodes():
    graph = _graph()
    state = COREState(
        user_input="run graph",
        plan=ExecutionPlan(
            goal="two nodes",
            steps=[
                PlanStep(id="n1", name="first", description="first"),
                PlanStep(id="n2", name="second", description="second"),
            ],
        ),
        graph_spec={
            "schema_version": 1,
            "graph_id": "g-join",
            "goal": "two nodes",
            "nodes": [
                {"id": "n1", "kind": "llm_call", "params": {"instruction": "first"}},
                {"id": "n2", "kind": "llm_call", "params": {"instruction": "second"}},
            ],
            "edges": [],
        },
    )

    client = MagicMock()
    message = MagicMock()
    message.content = "ok"
    choice = MagicMock()
    choice.message = message
    client.chat.completions.create.return_value = MagicMock(choices=[choice])

    with patch("app.dependencies.get_openai_client_sync", return_value=client):
        graph.reasoning_node(state)

    assert [r.step_id for r in state.step_results] == ["n1", "n2"]
    assert state.join_result is not None
    assert state.join_result["passed"] is True
    assert state.join_result["method"] == "frozen_schema"


def test_graph_retry_resumes_from_failed_node():
    graph = _graph()
    state = COREState(
        user_input="run graph",
        plan=ExecutionPlan(
            goal="two nodes",
            steps=[
                PlanStep(id="n1", name="first", description="first"),
                PlanStep(id="n2", name="second", description="second"),
            ],
        ),
        graph_spec={
            "schema_version": 1,
            "graph_id": "g-retry",
            "goal": "two nodes",
            "nodes": [
                {"id": "n1", "kind": "llm_call", "params": {"instruction": "first"}},
                {"id": "n2", "kind": "llm_call", "params": {"instruction": "second"}},
            ],
            "edges": [],
        },
    )
    state.step_results = [
        StepResult(step_id="n1", status="success", outputs={"result": "kept"})
    ]
    state.eval_result = EvaluationResult(
        overall_status="needs_retry",
        confidence=0.4,
        meets_requirements=False,
        quality_score=0.4,
        next_action="retry_step",
        retry_step_id="n2",
        feedback="retry second",
    )

    client = MagicMock()
    message = MagicMock()
    message.content = "retried"
    choice = MagicMock()
    choice.message = message
    client.chat.completions.create.return_value = MagicMock(choices=[choice])

    with patch("app.dependencies.get_openai_client_sync", return_value=client):
        graph.reasoning_node(state)

    assert [r.step_id for r in state.step_results] == ["n1", "n2"]
    assert state.step_results[0].outputs.get("result") == "kept"
    assert state.step_results[1].outputs.get("result") == "retried"
    assert client.chat.completions.create.call_count == 1


def test_graph_llm_refusal_latches_and_blocks_later_nodes():
    graph = _graph()
    state = COREState(
        user_input="run graph",
        plan=ExecutionPlan(
            goal="two nodes",
            steps=[
                PlanStep(id="n1", name="first", description="first"),
                PlanStep(id="n2", name="second", description="second"),
            ],
        ),
        graph_spec={
            "schema_version": 1,
            "graph_id": "g-refuse",
            "goal": "two nodes",
            "nodes": [
                {"id": "n1", "kind": "llm_call", "params": {"instruction": "first"}},
                {
                    "id": "n2",
                    "kind": "tool_call",
                    "params": {
                        "tool_name": "file_operations",
                        "args": {"action": "read", "path": "a.py"},
                    },
                },
            ],
            "edges": [],
        },
    )
    state.config["enable_tools"] = True
    state.config["per_step_eval"] = True

    client = MagicMock()
    message = MagicMock()
    message.content = "I can't help with that."
    choice = MagicMock()
    choice.message = message
    client.chat.completions.create.return_value = MagicMock(choices=[choice])

    with patch("app.dependencies.get_openai_client_sync", return_value=client), patch(
        "app.services.ds_runners._tool_call"
    ) as tool_call:
        graph.reasoning_node(state)
        tool_call.assert_not_called()

    assert state.refusal is not None
    assert state.refusal.source == "reasoning"
    assert state.step_results[0].error.startswith("Refused:")
    assert any(
        r.step_id == "n2" and "Blocked:" in (r.error or "") for r in state.step_results
    )
