"""Slice 4.2: default steps mode; graph mode emits a GraphSpec when shape matters."""

from __future__ import annotations

from app.models.core_state import ExecutionPlan, PlanStep
from app.services.orchestration_mode import (
    emit_graph_spec,
    orchestration_mode,
    shape_matters,
)


def test_default_orchestration_mode_is_steps(monkeypatch):
    monkeypatch.delenv("CORE_ORCHESTRATION_MODE", raising=False)
    assert orchestration_mode() == "steps"


def test_graph_mode_is_opt_in(monkeypatch):
    monkeypatch.setenv("CORE_ORCHESTRATION_MODE", "graph")
    assert orchestration_mode() == "graph"


def test_linear_plan_does_not_need_graph_shape():
    plan = ExecutionPlan(
        goal="read a file",
        steps=[PlanStep(name="read", description="read main.py")],
    )
    assert shape_matters(plan) is False


def test_parallel_or_hitl_plan_needs_graph_shape():
    first = PlanStep(name="left", description="branch a")
    second = PlanStep(name="right", description="branch b")
    plan = ExecutionPlan(goal="compare branches", steps=[first, second])
    assert shape_matters(plan) is True

    held = ExecutionPlan(
        goal="delete archive",
        steps=[
            PlanStep(
                name="delete",
                description="irreversible",
                requires_hitl=True,
            )
        ],
    )
    assert shape_matters(held) is True


def test_graph_spec_uses_ds_kinds_without_mutating_registry():
    plan = ExecutionPlan(
        goal="read then wait",
        steps=[
            PlanStep(
                name="read",
                description="read file",
                tool="file_operations",
                params={"action": "read", "path": "main.py"},
            ),
            PlanStep(
                name="approve",
                description="human check",
                requires_hitl=True,
            ),
        ],
    )
    spec = emit_graph_spec(plan)
    kinds = [node["kind"] for node in spec["nodes"]]
    assert "tool_call" in kinds
    assert "wait_for_event" in kinds
    assert spec["schema_version"] == 1
    assert spec["goal"] == "read then wait"
