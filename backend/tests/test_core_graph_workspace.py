"""Tests for ATLAS workspace dispatch in CORE reasoning."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.models.core_state import COREState, ExecutionPlan, PlanStep


@pytest.fixture(autouse=True)
def owner_allows_tmp_path(monkeypatch, tmp_path):
    monkeypatch.setenv("CORE_ATLAS_WORKSPACE_ROOTS", str(tmp_path))


def _graph():
    with patch.multiple(
        "app.core.langgraph.core_graph_v2",
        ComprehensionAgent=MagicMock(),
        OrchestrationAgent=MagicMock(),
        EvaluationAgent=MagicMock(),
    ):
        from app.core.langgraph.core_graph_v2 import COREGraph

        return COREGraph()


def _state(workspace_path: str, root_path: str) -> COREState:
    return COREState(
        user_input="write a file",
        plan=ExecutionPlan(
            goal="write",
            steps=[
                PlanStep(
                    name="write",
                    description="write file",
                    tool="file_operations",
                    params={"action": "write", "path": "out.md", "content": "ok"},
                )
            ],
        ),
        config={
            "enable_tools": True,
            "approved_capabilities": ["file_operations.write"],
            "atlas_context": {
                "scheduler": {"job_id": "job-1", "action_type": "agent_turn"},
                "workspace": {"path": workspace_path},
                "workspace_bridge": {
                    "roots": [
                        {"name": "job_workspaces", "path": root_path, "writable": True}
                    ]
                },
            },
        },
    )


def test_reasoning_node_uses_atlas_workspace_dispatcher(tmp_path):
    graph = _graph()
    workspace = tmp_path / "job"
    state = _state(str(workspace), str(tmp_path))

    graph.reasoning_agent.execute_plan = MagicMock(return_value=[])

    graph.reasoning_node(state)

    kwargs = graph.reasoning_agent.execute_plan.call_args.kwargs
    dispatcher = kwargs["tool_dispatcher"]
    assert dispatcher is not None
    assert dispatcher.workspace_dir == str(workspace.resolve())


def test_reasoning_node_rejects_workspace_outside_bridge_roots(tmp_path):
    graph = _graph()
    outside = tmp_path.parent / "outside-workspace"
    state = _state(str(outside), str(tmp_path))

    graph.reasoning_agent.execute_plan = MagicMock(return_value=[])

    graph.reasoning_node(state)

    kwargs = graph.reasoning_agent.execute_plan.call_args.kwargs
    assert kwargs["tool_dispatcher"] is None
    assert any("workspace rejected" in warning for warning in state.warnings)


def _graph_state(workspace_path: str, root_path: str) -> COREState:
    state = _state(workspace_path, root_path)
    state.graph_spec = {
        "schema_version": 1,
        "graph_id": "g-workspace",
        "goal": "write",
        "nodes": [
            {
                "id": "write-1",
                "kind": "tool_call",
                "params": {
                    "tool_name": "file_operations",
                    "args": {"action": "write", "path": "out.md", "content": "ok"},
                },
            }
        ],
        "edges": [],
    }
    return state


def test_graph_reasoning_uses_atlas_workspace_dispatcher(tmp_path):
    from app.core.langgraph.core_graph_v2 import COREGraph

    graph = COREGraph.__new__(COREGraph)
    workspace = tmp_path / "job"
    state = _graph_state(str(workspace), str(tmp_path))
    captured: dict[str, object] = {}

    def fake_run_kind(kind, params, **kwargs):
        captured["workspace"] = kwargs["dispatcher"].workspace_dir
        captured["enable_tools"] = kwargs.get("enable_tools")
        return {"status": "success", "result": "ok", "kind": kind}

    with patch("app.services.ds_runners.run_kind", side_effect=fake_run_kind):
        graph.reasoning_node(state)

    assert captured["workspace"] == str(workspace.resolve())
    assert captured["enable_tools"] is True


def test_graph_reasoning_rejects_workspace_outside_bridge_roots(tmp_path):
    from app.core.langgraph.core_graph_v2 import COREGraph

    graph = COREGraph.__new__(COREGraph)
    outside = tmp_path.parent / "outside-workspace"
    state = _graph_state(str(outside), str(tmp_path))
    captured: dict[str, object] = {}

    def fake_run_kind(kind, params, **kwargs):
        captured["dispatcher"] = kwargs.get("dispatcher")
        captured["enable_tools"] = kwargs.get("enable_tools")
        return {
            "status": "success",
            "result": "Simulated execution of: file_operations",
            "kind": kind,
        }

    with patch("app.services.ds_runners.run_kind", side_effect=fake_run_kind):
        graph.reasoning_node(state)

    assert captured["dispatcher"] is None
    assert captured["enable_tools"] is False
    assert any("workspace rejected" in warning for warning in state.warnings)


def test_caller_named_root_is_rejected_unless_the_owner_allows_it(
    monkeypatch, tmp_path
):
    """The caller sends both the path and its roots, so they can't vouch for it."""
    from app.core.langgraph.core_graph_v2 import resolve_atlas_workspace_dispatcher

    context = _state(str(tmp_path / "job"), str(tmp_path)).config["atlas_context"]
    assert resolve_atlas_workspace_dispatcher(context)[0] is not None
    for roots in ("", str(tmp_path / "other")):
        monkeypatch.setenv("CORE_ATLAS_WORKSPACE_ROOTS", roots)
        dispatcher, warning = resolve_atlas_workspace_dispatcher(context)
        assert dispatcher is None
        assert "CORE_ATLAS_WORKSPACE_ROOTS" in warning


def test_graph_write_is_held_without_approval(tmp_path):
    from app.core.langgraph.core_graph_v2 import COREGraph

    graph = COREGraph.__new__(COREGraph)
    workspace = tmp_path / "job"
    workspace.mkdir()
    state = _graph_state(str(workspace), str(tmp_path))
    state.config.pop("approved_capabilities")

    graph.reasoning_node(state)

    assert not (workspace / "out.md").exists()
    assert [p.capability_id for p in state.pending_confirmations] == [
        "file_operations.write"
    ]
