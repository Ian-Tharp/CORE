"""Slice 1: HITL holds, tool allowlists, and fail-closed loop routing."""

from __future__ import annotations

from unittest.mock import MagicMock

from app.core.agents.action_guard import ActionGuard
from app.core.agents.reasoning_agent import AWAITING_HITL, ReasoningAgent
from app.models.core_state import ExecutionPlan, PlanStep


def _agent() -> ReasoningAgent:
    agent = ReasoningAgent.__new__(ReasoningAgent)
    agent.model = "gpt-oss:20b"
    dispatcher = MagicMock()
    dispatcher.available_tools = ["file_operations", "git"]
    dispatcher.dispatch.return_value = {"status": "success", "result": "ok"}
    dispatcher.get_artifacts.return_value = []
    agent.tool_dispatcher = dispatcher
    agent._active_allowlist = None
    return agent


def test_requires_hitl_without_grant_does_not_dispatch():
    agent = _agent()
    step = PlanStep(
        id="hold-1",
        name="write file",
        description="write",
        tool="file_operations",
        requires_hitl=True,
    )
    plan = ExecutionPlan(goal="write", steps=[step])

    results = agent.execute_plan(plan, enable_tools=True)

    assert results[0].error == AWAITING_HITL
    assert step.status == "pending"
    agent.tool_dispatcher.dispatch.assert_not_called()


def test_requires_hitl_with_grant_dispatches():
    agent = _agent()
    step = PlanStep(
        id="hold-1",
        name="write file",
        description="write",
        tool="file_operations",
        requires_hitl=True,
    )
    plan = ExecutionPlan(goal="write", steps=[step])

    results = agent.execute_plan(plan, enable_tools=True, hitl_grants={"hold-1"})

    assert results[0].status == "success"
    agent.tool_dispatcher.dispatch.assert_called_once()


def test_allowlist_blocks_unlisted_tool():
    agent = _agent()
    step = PlanStep(
        id="git-1",
        name="commit",
        description="commit",
        tool="git",
    )
    plan = ExecutionPlan(goal="commit", steps=[step])

    results = agent.execute_plan(plan, enable_tools=True, allowed_tools=["file_ops"])

    assert results[0].status == "failure"
    assert "allowlist" in (results[0].error or "")
    agent.tool_dispatcher.dispatch.assert_not_called()


def test_file_ops_alias_is_allowed():
    agent = _agent()
    step = PlanStep(
        id="file-1",
        name="write",
        description="write",
        tool="file_ops",
    )
    plan = ExecutionPlan(goal="write", steps=[step])

    results = agent.execute_plan(plan, enable_tools=True, allowed_tools=["file_ops"])

    assert results[0].status == "success"
    agent.tool_dispatcher.dispatch.assert_called_once_with(
        "file_operations", step.params
    )


def test_alias_and_step_grant_cannot_get_a_write_past_the_guard():
    agent = _agent()
    step = PlanStep(
        id="w",
        name="write",
        description="write",
        tool="file_ops",
        params={"action": "write", "path": "a"},
        requires_hitl=True,
    )
    guard = ActionGuard()

    results = agent.execute_plan(
        ExecutionPlan(goal="write", steps=[step]),
        action_guard=guard,
        hitl_grants={"w"},
        stop_on_failure=True,
    )

    assert results[0].error.startswith("Awaiting confirmation")
    assert [p.capability_id for p in guard.pending] == ["file_operations.write"]
    agent.tool_dispatcher.dispatch.assert_not_called()


def test_no_tools_run_still_answers_and_does_not_simulate():
    agent = _agent()
    agent._execute_with_llm = MagicMock(return_value={"result": "a real answer"})
    plan = ExecutionPlan(
        goal="answer", steps=[PlanStep(id="a", name="answer", description="answer")]
    )

    results = agent.execute_plan(plan, enable_tools=False, allowed_tools=[])

    assert results[0].outputs == {"result": "a real answer"}


def test_allowlist_is_per_run_not_stored_on_the_shared_agent():
    agent = _agent()
    agent.execute_plan(ExecutionPlan(goal="none", steps=[]), allowed_tools=["git"])
    assert agent._active_allowlist is None


def test_retry_runs_the_steps_that_the_halt_left_out():
    agent = _agent()
    agent.tool_dispatcher.dispatch.return_value = {"status": "error", "result": "no"}
    steps = [
        PlanStep(id=i, name=i, description=i, tool="git", params={"n": i})
        for i in ("a", "b")
    ]
    plan = ExecutionPlan(goal="two", steps=steps)
    first = agent.execute_plan(plan, stop_on_failure=True)
    assert [r.step_id for r in first] == ["a"]

    agent.tool_dispatcher.dispatch.return_value = {"status": "success", "result": "ok"}
    second = agent.execute_plan(
        plan, start_from_step="a", prior_results=first, stop_on_failure=True
    )
    assert [(r.step_id, r.status) for r in second] == [
        ("a", "success"),
        ("b", "success"),
    ]
