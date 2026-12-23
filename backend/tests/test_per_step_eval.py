"""Slice 6.4: Reasoning can request Evaluation after a failed step; retries are capped."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.agents.reasoning_agent import ReasoningAgent
from app.core.langgraph.core_graph_v2 import (
    COREGraph,
    _MAX_PLAN_REVISIONS,
    _MAX_STEP_RETRIES,
)
from app.models.core_state import (
    COREState,
    EvaluationResult,
    ExecutionPlan,
    PlanStep,
    StepResult,
)


def _step(step_id: str, name: str, dependencies: list[str] | None = None) -> PlanStep:
    return PlanStep(
        id=step_id,
        name=name,
        description=name,
        dependencies=dependencies or [],
    )


def test_failed_step_requests_evaluation_before_later_independent_step():
    agent = ReasoningAgent()
    plan = ExecutionPlan(
        goal="two independent steps",
        steps=[_step("a", "Step A"), _step("b", "Step B")],
    )
    calls: list[str] = []

    def fake_run(step, *args, **kwargs):
        calls.append(step.id)
        if step.id == "a":
            return StepResult(step_id="a", status="failure", error="boom", outputs={})
        return StepResult(step_id="b", status="success", outputs={"result": "ok"})

    with patch.object(agent, "_run_step", side_effect=fake_run):
        results = agent.execute_plan(plan, enable_tools=False, stop_on_failure=True)

    assert calls == ["a"]
    assert [r.step_id for r in results] == ["a"]
    assert results[0].status == "failure"


def test_reasoning_node_requests_evaluation_after_failed_step():
    graph = COREGraph.__new__(COREGraph)
    graph.registry = None
    graph.reasoning_agent = MagicMock()
    graph.reasoning_agent.execute_plan.return_value = [
        StepResult(step_id="a", status="failure", error="boom", outputs={})
    ]
    state = COREState(
        user_input="do the work",
        plan=ExecutionPlan(
            goal="two independent steps",
            steps=[_step("a", "Step A"), _step("b", "Step B")],
        ),
    )
    state.config["per_step_eval"] = True

    graph.reasoning_node(state)

    kwargs = graph.reasoning_agent.execute_plan.call_args.kwargs
    assert kwargs.get("stop_on_failure") is True
    assert state.config.get("per_step_eval_requested") is True
    failing = [c for c in state.step_checks if not c.get("passed", True)]
    assert failing
    assert failing[0]["step_id"] == "a"


def test_max_step_retries_force_conversation():
    graph = COREGraph.__new__(COREGraph)
    history = ["orchestration"] + ["reasoning", "evaluation"] * (_MAX_STEP_RETRIES + 1)
    state = COREState(user_input="retry", execution_history=history)
    state.eval_result = EvaluationResult(
        overall_status="failure",
        confidence=0.2,
        meets_requirements=False,
        quality_score=0.2,
        next_action="retry_step",
        retry_step_id="a",
    )
    assert graph.route_from_evaluation(state) == "conversation"


def test_max_plan_revisions_force_conversation():
    graph = COREGraph.__new__(COREGraph)
    state = COREState(user_input="revise", plan_revisions=_MAX_PLAN_REVISIONS)
    state.eval_result = EvaluationResult(
        overall_status="failure",
        confidence=0.2,
        meets_requirements=False,
        quality_score=0.2,
        next_action="revise_plan",
    )
    assert graph.route_from_evaluation(state) == "conversation"
