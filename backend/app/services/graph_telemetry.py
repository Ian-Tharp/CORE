"""Command-deck telemetry for live CORE graph turns.

The landing deck consumes WebSocket ``agent_activity`` and ``task_progress``
frames. Council already emits those. The compiled C-O-R-E loop did not, so
the reactor, pipeline graph, and activity stream stayed idle during a real
cognitive turn. These helpers publish stage-mapped events and never raise
into the caller.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Literal, Optional, Sequence

from app.models.ws_events import (
    AgentActivityEvent,
    AgentStatus,
    TaskProgressEvent,
    TaskStage,
)
from app.services.event_publisher import event_publisher

logger = logging.getLogger(__name__)

NodeName = Literal[
    "comprehension",
    "orchestration",
    "reasoning",
    "evaluation",
    "conversation",
]
NodePhase = Literal["start", "complete", "error", "waiting"]

_STAGE_AGENT: dict[str, str] = {
    "comprehension": "comprehension-agent",
    "orchestration": "orchestration-agent",
    "reasoning": "reasoning-agent",
    "evaluation": "evaluation-agent",
    "conversation": "conversation-agent",
}

_STAGE_TASK: dict[str, tuple[TaskStage, int]] = {
    "comprehension": (TaskStage.QUEUED, 10),
    "orchestration": (TaskStage.STARTING, 30),
    "reasoning": (TaskStage.PROCESSING, 55),
    "evaluation": (TaskStage.FINALIZING, 80),
    "conversation": (TaskStage.FINALIZING, 92),
}


async def _emit_safe(factory) -> None:
    """Await a publish coroutine and swallow telemetry failures."""
    try:
        await factory()
    except Exception as exc:  # pragma: no cover - defensive telemetry guard
        logger.debug("Graph telemetry emit failed: %s", exc)


async def emit_run_started(
    run_id: str, message: str = "CORE cognitive turn started"
) -> None:
    """Announce a new graph turn so the deck can show queued work."""
    await _emit_safe(
        lambda: event_publisher.publish(
            TaskProgressEvent(
                task_id=run_id,
                progress_pct=0,
                stage=TaskStage.QUEUED,
                message=message,
                current_step="comprehension",
                session_id=run_id,
            )
        )
    )


async def emit_node(
    run_id: str,
    node: str,
    *,
    phase: NodePhase,
    message: Optional[str] = None,
) -> None:
    """Publish one graph-node activity update plus matching task progress."""
    agent_id = _STAGE_AGENT.get(node, f"{node}-agent")
    status = {
        "start": AgentStatus.THINKING,
        "complete": AgentStatus.COMPLETE,
        "error": AgentStatus.ERROR,
        "waiting": AgentStatus.WAITING,
    }[phase]
    action = f"{node}_{phase}"
    text = message or f"{node} {phase}"
    await _emit_safe(
        lambda: event_publisher.publish(
            AgentActivityEvent(
                agent_id=agent_id,
                action=action,
                status=status,
                message=text,
                session_id=run_id,
                metadata={"run_id": run_id, "node": node, "phase": phase},
            )
        )
    )
    stage, pct = _STAGE_TASK.get(node, (TaskStage.PROCESSING, 50))
    if phase == "complete" and node == "conversation":
        stage, pct = TaskStage.COMPLETE, 100
    elif phase == "error":
        stage, pct = TaskStage.FAILED, pct
    elif phase == "waiting":
        stage, pct = TaskStage.PROCESSING, pct
    await _emit_safe(
        lambda: event_publisher.publish(
            TaskProgressEvent(
                task_id=run_id,
                progress_pct=pct if phase != "start" else max(pct - 8, 0),
                stage=stage,
                message=text,
                current_step=node,
                session_id=run_id,
            )
        )
    )


def _graph_step_phase(result: Any) -> NodePhase:
    error = getattr(result, "error", None)
    status = getattr(result, "status", None)
    if error == "awaiting_hitl":
        return "waiting"
    if status == "success":
        return "complete"
    return "error"


async def emit_graph_steps(run_id: str, results: Sequence[Any]) -> None:
    """Publish one activity frame per graph node without remapping C-O-R-E stages."""
    for result in results:
        step_id = str(getattr(result, "step_id", "") or "")
        if not step_id:
            continue
        phase = _graph_step_phase(result)
        outputs = getattr(result, "outputs", None) or {}
        kind = outputs.get("kind") if isinstance(outputs, dict) else None
        status = {
            "complete": AgentStatus.COMPLETE,
            "waiting": AgentStatus.WAITING,
            "error": AgentStatus.ERROR,
        }[phase]
        await _emit_safe(
            lambda step_id=step_id, phase=phase, status=status, kind=kind: event_publisher.publish(
                AgentActivityEvent(
                    agent_id=f"graph-{step_id}",
                    action=f"graph_{phase}",
                    status=status,
                    message=f"graph node {step_id} {phase}",
                    session_id=run_id,
                    metadata={
                        "run_id": run_id,
                        "node": "reasoning",
                        "graph_node": step_id,
                        "kind": kind,
                        "phase": phase,
                    },
                )
            )
        )


async def emit_reasoning_settled(
    run_id: str, *, held: bool, complete_message: str
) -> None:
    """Close reasoning as waiting when a HITL hold is active."""
    if held:
        await emit_node(
            run_id,
            "reasoning",
            phase="waiting",
            message="Waiting: approve held steps",
        )
        return
    await emit_node(
        run_id,
        "reasoning",
        phase="complete",
        message=complete_message,
    )


async def emit_run_finished(
    run_id: str,
    *,
    failed: bool = False,
    cancelled: bool = False,
    message: Optional[str] = None,
) -> None:
    """Close the run's task-progress row after success, failure, or abort."""
    if failed:
        stage = TaskStage.FAILED
        pct = 100
        text = message or "CORE cognitive turn failed"
    elif cancelled:
        stage = TaskStage.CANCELLED
        pct = 100
        text = message or "CORE cognitive turn stopped"
    else:
        stage = TaskStage.COMPLETE
        pct = 100
        text = message or "CORE cognitive turn complete"
    await _emit_safe(
        lambda: event_publisher.publish(
            TaskProgressEvent(
                task_id=run_id,
                progress_pct=pct,
                stage=stage,
                message=text,
                current_step="conversation",
                session_id=run_id,
            )
        )
    )


async def emit_history(run_id: str, history: Iterable[str]) -> None:
    """Replay completed nodes after a compiled invoke so the deck can settle."""
    for node in history:
        if node in _STAGE_AGENT:
            await emit_node(
                run_id,
                node,
                phase="complete",
                message=f"{node} complete",
            )
    await emit_run_finished(run_id)
