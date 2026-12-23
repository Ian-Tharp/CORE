"""Tests for command-deck telemetry emitted by live CORE graph turns."""

from unittest.mock import AsyncMock, patch

import pytest

from app.models.ws_events import AgentStatus, TaskStage
from app.services import graph_telemetry as gt


@pytest.fixture
def mock_publisher():
    """Patch the module-level event_publisher with an AsyncMock."""
    pub = AsyncMock()
    with patch.object(gt, "event_publisher", pub):
        yield pub


class TestEmitNode:
    async def test_start_maps_stage_into_agent_id(self, mock_publisher):
        await gt.emit_node(
            "run-1",
            "comprehension",
            phase="start",
            message="Understanding your request",
        )

        published = [c.args[0] for c in mock_publisher.publish.call_args_list]
        agents = [e for e in published if e.__class__.__name__ == "AgentActivityEvent"]
        tasks = [e for e in published if e.__class__.__name__ == "TaskProgressEvent"]

        assert len(agents) == 1
        assert agents[0].agent_id == "comprehension-agent"
        assert agents[0].status == AgentStatus.THINKING
        assert "comprehension" in agents[0].action
        assert len(tasks) == 1
        assert tasks[0].task_id == "run-1"
        assert tasks[0].stage == TaskStage.QUEUED

    async def test_conversation_complete_finishes_task(self, mock_publisher):
        await gt.emit_node("run-1", "conversation", phase="complete")

        published = [c.args[0] for c in mock_publisher.publish.call_args_list]
        tasks = [e for e in published if e.__class__.__name__ == "TaskProgressEvent"]
        assert tasks[0].stage == TaskStage.COMPLETE
        assert tasks[0].progress_pct == 100

    async def test_swallows_publish_failure(self, mock_publisher):
        mock_publisher.publish.side_effect = RuntimeError("ws down")
        await gt.emit_node("run-1", "reasoning", phase="start")


class TestEmitGraphSteps:
    async def test_graph_node_keeps_reasoning_stage(self, mock_publisher):
        result = type(
            "Step",
            (),
            {
                "step_id": "n1",
                "status": "failure",
                "error": "awaiting_hitl",
                "outputs": {"kind": "wait_for_event", "status": "waiting"},
            },
        )()
        await gt.emit_graph_steps("run-1", [result])

        published = [c.args[0] for c in mock_publisher.publish.call_args_list]
        agents = [e for e in published if e.__class__.__name__ == "AgentActivityEvent"]
        assert len(agents) == 1
        assert agents[0].agent_id == "graph-n1"
        assert agents[0].status == AgentStatus.WAITING
        assert agents[0].metadata["node"] == "reasoning"
        assert agents[0].metadata["graph_node"] == "n1"

    async def test_held_reasoning_settles_as_waiting(self, mock_publisher):
        await gt.emit_reasoning_settled(
            "run-1", held=True, complete_message="Reasoning complete"
        )
        published = [c.args[0] for c in mock_publisher.publish.call_args_list]
        agents = [e for e in published if e.__class__.__name__ == "AgentActivityEvent"]
        assert agents[0].status == AgentStatus.WAITING
        assert agents[0].metadata["node"] == "reasoning"


class TestEmitHistory:
    async def test_replays_known_nodes_and_completes(self, mock_publisher):
        await gt.emit_history(
            "run-2",
            ["comprehension", "unknown", "conversation"],
        )

        published = [c.args[0] for c in mock_publisher.publish.call_args_list]
        agents = [
            e.agent_id
            for e in published
            if e.__class__.__name__ == "AgentActivityEvent"
        ]
        assert agents == ["comprehension-agent", "conversation-agent"]
        last_task = [
            e for e in published if e.__class__.__name__ == "TaskProgressEvent"
        ][-1]
        assert last_task.stage == TaskStage.COMPLETE
