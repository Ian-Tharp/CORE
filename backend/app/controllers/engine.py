"""
CORE Engine Controller - Exposes the CORE cognitive graph as an API.

Endpoints:
- POST /engine/run - Execute CORE pipeline for a user input
- POST /engine/run/stream - Execute with real-time SSE streaming
- GET /engine/runs/{run_id} - Get execution state
- GET /engine/runs/{run_id}/stream - Stream execution updates via SSE
- POST /engine/runs/{run_id}/approve - Carry out a run's held steps (SSE)

This is where consciousness infrastructure meets practical engineering.

Features:
- Run persistence to PostgreSQL database
- Webhook callbacks on run completion/failure
- Request metrics tracking
- Human-readable streaming progress
"""

import json
import asyncio
from typing import Callable, Dict, Any, List, Optional
from datetime import datetime

from fastapi import APIRouter, HTTPException, status, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.models.core_state import COREState, PendingConfirmation
from app.core.agents.comprehension_routing import route_after_comprehension
from app.core.langgraph.core_graph_v2 import get_core_graph
from app.auth import optional_api_key, require_api_key
from app.core.security import require_role, Role
from app.repository import run_repository
from app.repository.conversation_repository import append_message
from app.services.graph_telemetry import (
    emit_graph_steps,
    emit_history,
    emit_node,
    emit_reasoning_settled,
    emit_run_finished,
    emit_run_started,
)
from app.services.webhook_service import get_webhook_service, WebhookEvent
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/engine", tags=["engine"])


# In-memory storage for active runs (also persisted to DB)
_active_runs: Dict[str, COREState] = {}


async def _persist_conversation_turn(
    conversation_id: Optional[str],
    *,
    role: str,
    content: str,
) -> None:
    """Append one conversation turn. Persistence failures never fail the run."""
    if not conversation_id or not content:
        return
    try:
        await append_message(
            conversation_id,
            {"role": role, "content": content, "thinking": None},
        )
    except Exception as exc:
        logger.warning("Failed to persist conversation message: %s", exc)


# Human-readable status messages for UX
NODE_MESSAGES = {
    "comprehension": {
        "start": "🔍 Understanding your request...",
        "complete": "✓ Got it!",
    },
    "orchestration": {"start": "📋 Planning approach...", "complete": "✓ Plan ready"},
    "reasoning": {"start": "⚡ Executing...", "complete": "✓ Done"},
    "evaluation": {"start": "🔎 Checking quality...", "complete": "✓ Looks good"},
    "conversation": {
        "start": "💬 Formulating response...",
        "complete": "✓ Response ready",
    },
    "catalyst": {
        "start": "✦ Opening a capped Catalyst wave...",
        "complete": "✓ Champion and dissent ready",
    },
    "council": {
        "start": "⚖ Council is opted in...",
        "complete": "✓ Council hold recorded",
    },
}


# ======================
# Request/Response Models
# ======================


class RunRequest(BaseModel):
    """Request to run the CORE pipeline."""

    input: str
    config: Dict[str, Any] = {}
    conversation_id: str | None = None
    user_id: str | None = None


class HitlGrantRequest(BaseModel):
    """Approve one or more HITL-held plan steps."""

    step_ids: list[str]


class SteerRequest(BaseModel):
    """Mid-run human steer note."""

    text: str


class RunResponse(BaseModel):
    """Response after initiating a CORE run."""

    run_id: str
    status: str
    message: str
    # Steps held for the user's go-ahead; approve via /runs/{run_id}/approve.
    pending_confirmations: List[PendingConfirmation] = []


class ApproveRequest(BaseModel):
    """The held steps the user said yes to, by ``PendingConfirmation.action_id``."""

    approved_actions: List[str] = Field(min_length=1)


# ======================
# Endpoints
# ======================


@router.post("/run", response_model=RunResponse)
async def run_core(
    request: RunRequest, api_key: dict = Depends(require_role(Role.AGENT))
) -> RunResponse:
    """
    Execute the CORE cognitive pipeline for a user input.

    This runs the full CORE graph: Comprehension → Orchestration → Reasoning → Evaluation → Conversation

    Args:
        request: RunRequest with user input and optional config

    Returns:
        RunResponse with run_id for tracking execution
    """
    # Create initial CORE state
    state = COREState(
        user_input=request.input,
        conversation_id=request.conversation_id,
        user_id=request.user_id,
    )

    # Merge config if provided
    if request.config:
        state.config.update(request.config)

    final_state = await execute_run_state(state)
    return RunResponse(
        run_id=state.run_id,
        status="completed" if final_state.is_complete() else "running",
        message=final_state.response or "Execution in progress",
        pending_confirmations=final_state.pending_confirmations,
    )


async def execute_run_state(
    state: COREState,
    *,
    persist_snapshot: Optional[Callable[[COREState], Dict[str, Any]]] = None,
    started_user_input: Optional[str] = None,
) -> COREState:
    """Run the live CORE graph, persist, and fire run webhooks.

    ``persist_snapshot`` may redact a state dump before it is stored. The graph
    still receives the live ``state`` object.
    """
    snapshot = persist_snapshot or (lambda current: current.model_dump())

    # Store in active runs (in-memory). Pipeline callers may redact secrets
    # from the stored snapshot while the graph still receives the live state.
    if persist_snapshot is not None:
        _active_runs[state.run_id] = COREState(**persist_snapshot(state))
    else:
        _active_runs[state.run_id] = state

    # Persist to database
    try:
        await run_repository.save_run(snapshot(state))
    except Exception as e:
        logger.warning(f"Failed to persist run to database: {e}")

    await _persist_conversation_turn(
        state.conversation_id,
        role="user",
        content=(
            started_user_input if started_user_input is not None else state.user_input
        ),
    )

    # Fire webhook for run started
    webhook_service = get_webhook_service()
    try:
        await webhook_service.fire(
            event=WebhookEvent.RUN_STARTED,
            payload={
                "user_input": (
                    started_user_input
                    if started_user_input is not None
                    else state.user_input
                ),
                "conversation_id": state.conversation_id,
                "user_id": state.user_id,
            },
            run_id=state.run_id,
        )
    except Exception as e:
        logger.warning(f"Failed to fire run.started webhook: {e}")

    # Get the CORE graph
    graph = get_core_graph()

    try:
        await emit_run_started(state.run_id)
        await emit_node(
            state.run_id,
            "comprehension",
            phase="start",
            message=NODE_MESSAGES["comprehension"]["start"],
        )
        # Execute the graph (runs synchronously through all nodes)
        # LangGraph returns a dict-like AddableValuesDict, not a COREState
        result_dict = await asyncio.to_thread(graph.get_graph().invoke, state)

        # Convert back to COREState if needed
        if isinstance(result_dict, dict):
            final_state = COREState(**result_dict)
        else:
            final_state = result_dict

        # Update stored state using the original run_id
        stored_state = final_state
        if persist_snapshot is not None:
            stored_state = COREState(**persist_snapshot(final_state))
        _active_runs[state.run_id] = stored_state

        # Persist final state to database
        try:
            await run_repository.save_run(snapshot(final_state))
        except Exception as e:
            logger.warning(f"Failed to persist final run state: {e}")

        await _persist_conversation_turn(
            final_state.conversation_id,
            role="assistant",
            content=final_state.response or "",
        )
        await emit_history(final_state.run_id, final_state.execution_history)

        # Fire webhook for run completed
        try:
            await webhook_service.fire(
                event=WebhookEvent.RUN_COMPLETED,
                payload={
                    "response": final_state.response,
                    "intent_type": (
                        final_state.intent.type if final_state.intent else None
                    ),
                    "execution_history": final_state.execution_history,
                    "errors": final_state.errors,
                },
                run_id=state.run_id,
            )
        except Exception as e:
            logger.warning(f"Failed to fire run.completed webhook: {e}")

        return final_state

    except Exception as e:
        # Store error state
        state.add_error(f"Execution failed: {str(e)}")
        await emit_run_finished(state.run_id, failed=True, message=str(e))
        stored_state = state
        if persist_snapshot is not None:
            stored_state = COREState(**persist_snapshot(state))
        _active_runs[state.run_id] = stored_state

        # Persist error state
        try:
            await run_repository.save_run(snapshot(state))
        except Exception as db_e:
            logger.warning(f"Failed to persist error state: {db_e}")

        # Fire webhook for run failed
        try:
            await webhook_service.fire(
                event=WebhookEvent.RUN_FAILED,
                payload={"error": str(e), "errors": state.errors},
                run_id=state.run_id,
            )
        except Exception as webhook_e:
            logger.warning(f"Failed to fire run.failed webhook: {webhook_e}")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"CORE execution failed: {str(e)}",
        )


@router.post("/run/stream")
async def run_core_stream(
    request: RunRequest, api_key: dict = Depends(require_role(Role.AGENT))
):
    """
    Execute CORE pipeline with real-time streaming progress.

    This is the UX-friendly endpoint that shows thinking progress.
    Returns SSE events with human-readable status messages.

    Events:
    - thinking: Human-readable progress message
    - intent: Intent classification result
    - plan: Plan created with goal and steps
    - step: Step execution result
    - confirmation_required: Steps held for the user's go-ahead (before result)
    - result: Final response
    - error: Error occurred
    """

    async def stream_generator():
        # Create initial state
        state = COREState(
            user_input=request.input,
            conversation_id=request.conversation_id,
            user_id=request.user_id,
        )

        if request.config:
            state.config.update(request.config)

        _active_runs[state.run_id] = state

        # Persist to database
        try:
            await run_repository.save_run(state.model_dump())
        except Exception as e:
            logger.warning(f"Failed to persist run: {e}")

        await _persist_conversation_turn(
            state.conversation_id,
            role="user",
            content=state.user_input,
        )

        core_graph = get_core_graph()

        try:
            # Send start event
            yield _sse_event(
                {
                    "event": "start",
                    "run_id": state.run_id,
                    "message": "🚀 Starting CORE cognitive engine...",
                }
            )
            await emit_run_started(state.run_id)

            # 1. Comprehension
            yield _sse_event(
                {
                    "event": "thinking",
                    "node": "comprehension",
                    "message": NODE_MESSAGES["comprehension"]["start"],
                }
            )
            await emit_node(
                state.run_id,
                "comprehension",
                phase="start",
                message=NODE_MESSAGES["comprehension"]["start"],
            )

            state = await asyncio.to_thread(core_graph.comprehension_node, state)
            _active_runs[state.run_id] = state
            if _run_aborted(state) or state.config.get("paused"):
                await emit_node(
                    state.run_id,
                    "comprehension",
                    phase="waiting" if state.config.get("paused") else "error",
                    message=_loop_sentence(state),
                )
                await emit_run_finished(
                    state.run_id,
                    cancelled=True,
                    message=_loop_sentence(state),
                )
                yield _sse_event(
                    {
                        "event": "paused" if state.config.get("paused") else "aborted",
                        "run_id": state.run_id,
                        "loop": _loop_sentence(state),
                    }
                )
                return
            await emit_node(
                state.run_id,
                "comprehension",
                phase="complete",
                message=NODE_MESSAGES["comprehension"]["complete"],
            )

            if state.intent:
                intent_msg = f"Intent: {state.intent.type} ({state.intent.confidence:.0%} confident)"
                yield _sse_event(
                    {
                        "event": "intent",
                        "type": state.intent.type,
                        "description": state.intent.description,
                        "confidence": state.intent.confidence,
                        "message": intent_msg,
                    }
                )

            if state.gate_outcome:
                yield _sse_event(
                    {
                        "event": "gate",
                        "gate_outcome": state.gate_outcome,
                        "gate_message": state.gate_message,
                        "message": f"Gate: {state.gate_outcome}",
                    }
                )

            # Route with the same gate the compiled graph uses
            next_node = route_after_comprehension(
                state.intent, state.gate_outcome, state.run_mode
            )
            if next_node == "catalyst":
                yield _sse_event(
                    {
                        "event": "thinking",
                        "node": "catalyst",
                        "message": NODE_MESSAGES["catalyst"]["start"],
                    }
                )
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="start",
                    message=NODE_MESSAGES["catalyst"]["start"],
                )
                state = await asyncio.to_thread(core_graph.catalyst_node, state)
                _active_runs[state.run_id] = state
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="complete",
                    message=NODE_MESSAGES["catalyst"]["complete"],
                )
                state = await asyncio.to_thread(core_graph.evaluation_node, state)
                _active_runs[state.run_id] = state
            elif next_node == "council":
                yield _sse_event(
                    {
                        "event": "thinking",
                        "node": "council",
                        "message": NODE_MESSAGES["council"]["start"],
                    }
                )
                state = await asyncio.to_thread(core_graph.council_node, state)
                _active_runs[state.run_id] = state
                state = await asyncio.to_thread(core_graph.evaluation_node, state)
                _active_runs[state.run_id] = state
            elif next_node == "orchestration":
                # 2. Orchestration
                yield _sse_event(
                    {
                        "event": "thinking",
                        "node": "orchestration",
                        "message": NODE_MESSAGES["orchestration"]["start"],
                    }
                )
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="start",
                    message=NODE_MESSAGES["orchestration"]["start"],
                )

                state = await asyncio.to_thread(core_graph.orchestration_node, state)
                _active_runs[state.run_id] = state
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="complete",
                    message=NODE_MESSAGES["orchestration"]["complete"],
                )
                if _run_stopped(state):
                    await emit_run_finished(
                        state.run_id,
                        cancelled=True,
                        message=_loop_sentence(state),
                    )
                    yield _sse_event(_stopped_payload(state))
                    return

                if state.plan:
                    steps_preview = [s.name for s in state.plan.steps[:3]]
                    yield _sse_event(
                        {
                            "event": "plan",
                            "goal": state.plan.goal,
                            "steps_count": len(state.plan.steps),
                            "steps_preview": steps_preview,
                            "message": f"📋 Plan: {state.plan.goal} ({len(state.plan.steps)} steps)",
                        }
                    )

                # 3. Reasoning
                yield _sse_event(
                    {
                        "event": "thinking",
                        "node": "reasoning",
                        "message": NODE_MESSAGES["reasoning"]["start"],
                    }
                )
                await emit_node(
                    state.run_id,
                    "reasoning",
                    phase="start",
                    message=NODE_MESSAGES["reasoning"]["start"],
                )

                state = await asyncio.to_thread(core_graph.reasoning_node, state)
                _active_runs[state.run_id] = state
                if state.graph_spec:
                    await emit_graph_steps(state.run_id, state.step_results)
                await emit_reasoning_settled(
                    state.run_id,
                    held=bool(_held_step_ids(state) or state.pending_confirmations),
                    complete_message=NODE_MESSAGES["reasoning"]["complete"],
                )
                if _run_stopped(state):
                    await emit_run_finished(
                        state.run_id,
                        cancelled=True,
                        message=_loop_sentence(state),
                    )
                    yield _sse_event(_stopped_payload(state))
                    return

                # Report step results
                for result in state.step_results:
                    status_emoji = "✓" if result.status == "success" else "✗"
                    step = state.get_step(result.step_id)
                    step_name = step.name if step else result.step_id
                    yield _sse_event(
                        {
                            "event": "step",
                            "step_id": result.step_id,
                            "name": step_name,
                            "status": result.status,
                            "duration": result.duration_seconds,
                            "message": f"{status_emoji} {step_name}",
                        }
                    )

                # 4. Evaluation
                yield _sse_event(
                    {
                        "event": "thinking",
                        "node": "evaluation",
                        "message": NODE_MESSAGES["evaluation"]["start"],
                    }
                )
                await emit_node(
                    state.run_id,
                    "evaluation",
                    phase="start",
                    message=NODE_MESSAGES["evaluation"]["start"],
                )

                state = await asyncio.to_thread(core_graph.evaluation_node, state)
                _active_runs[state.run_id] = state
                await emit_node(
                    state.run_id,
                    "evaluation",
                    phase="complete",
                    message=NODE_MESSAGES["evaluation"]["complete"],
                )

            if _run_aborted(state) or state.config.get("paused"):
                await emit_run_finished(
                    state.run_id,
                    cancelled=True,
                    message=_loop_sentence(state),
                )
                yield _sse_event(
                    {
                        "event": "paused" if state.config.get("paused") else "aborted",
                        "run_id": state.run_id,
                        "loop": _loop_sentence(state),
                    }
                )
                return

            # 5. Conversation (always runs)
            yield _sse_event(
                {
                    "event": "thinking",
                    "node": "conversation",
                    "message": NODE_MESSAGES["conversation"]["start"],
                }
            )
            await emit_node(
                state.run_id,
                "conversation",
                phase="start",
                message=NODE_MESSAGES["conversation"]["start"],
            )

            state = await asyncio.to_thread(core_graph.conversation_node, state)
            _active_runs[state.run_id] = state
            await emit_node(
                state.run_id,
                "conversation",
                phase="complete",
                message=NODE_MESSAGES["conversation"]["complete"],
            )
            await emit_run_finished(state.run_id)

            # Persist final state
            try:
                await run_repository.save_run(state.model_dump())
            except Exception as e:
                logger.warning(f"Failed to persist final state: {e}")

            await _persist_conversation_turn(
                state.conversation_id,
                role="assistant",
                content=state.response or "",
            )

            held = _confirmation_event(state.run_id, state)
            if held:
                yield _sse_event(held)

            # Final result
            yield _sse_event(
                {
                    "event": "result",
                    "run_id": state.run_id,
                    "response": state.response,
                    "quality": (
                        state.eval_result.quality_score if state.eval_result else None
                    ),
                    "loop": _loop_sentence(state),
                    "held_step_ids": _held_step_ids(state),
                    "message": "✅ Complete",
                }
            )

        except Exception as e:
            logger.error(f"Streaming execution failed: {e}", exc_info=True)
            await emit_run_finished(state.run_id, failed=True, message=str(e))
            yield _sse_event(
                {"event": "error", "error": str(e), "message": f"❌ Error: {str(e)}"}
            )

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _iso(value: Any) -> Optional[str]:
    """ISO-format a datetime; pass through already-serialized strings/None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _sse_event(data: dict) -> str:
    """Format data as an SSE event."""
    data["timestamp"] = datetime.utcnow().isoformat()
    return f"data: {json.dumps(data)}\n\n"


def _confirmation_event(run_id: str, state: COREState) -> Optional[dict]:
    """The event that asks the user to approve held steps, or None.

    Carries each step's full params: what the user approves must be what runs.
    """
    # approve_run refuses a run that did not finish, so don't offer it.
    if not state.pending_confirmations or not state.is_complete():
        return None
    steps = []
    for held in state.pending_confirmations:
        step = state.get_step(held.step_id)
        steps.append(
            {
                **held.model_dump(),
                "description": step.description if step else "",
                "params": step.params if step else {},
            }
        )
    return {
        "event": "confirmation_required",
        "run_id": run_id,
        "steps": steps,
        "waiting_steps": [
            b.step_name or b.step_id
            for b in state.blocked_actions
            if b.kind == "awaiting_confirmation"
        ],
        "timestamp": datetime.utcnow().isoformat(),
    }


def _run_aborted(state: COREState) -> bool:
    return bool(state.config.get("aborted"))


def _run_stopped(state: COREState) -> bool:
    return _run_aborted(state) or bool(state.config.get("paused"))


def _stopped_payload(state: COREState) -> Dict[str, Any]:
    return {
        "event": "paused" if state.config.get("paused") else "aborted",
        "run_id": state.run_id,
        "loop": _loop_sentence(state),
        "timestamp": datetime.utcnow().isoformat(),
    }


def _held_step_ids(state: COREState) -> list[str]:
    """Step ids currently waiting for a human grant."""
    return [r.step_id for r in state.step_results if r.error == "awaiting_hitl"]


def _run_payload(state: COREState) -> Dict[str, Any]:
    payload = state.model_dump(mode="json")
    payload["loop"] = _loop_sentence(state)
    payload["held_step_ids"] = _held_step_ids(state)
    return payload


def _loop_sentence(state: COREState) -> str:
    """One readable sentence for the live loop surface."""
    if state.config.get("aborted"):
        return "Aborted"
    if state.config.get("paused"):
        return "Paused"
    if state.gate_outcome in {"clarify", "refuse"}:
        return f"Waiting: {state.gate_outcome}"
    held = _held_step_ids(state)
    if held:
        return "Waiting: approve " + ", ".join(held[:3])
    if state.eval_result and state.eval_result.next_action == "ask_user":
        return "Waiting: user input"
    node = state.current_node or (
        state.execution_history[-1] if state.execution_history else "start"
    )
    return f"Phase: {node}"


# NOTE: /runs/stats must be defined BEFORE /runs/{run_id} to avoid route matching issues
@router.get("/runs/stats")
async def get_run_stats(api_key: str = Depends(require_api_key)) -> Dict[str, Any]:
    """
    Get run statistics from the database.

    Returns aggregate stats like total runs, completion rate, etc.
    """
    try:
        stats = await run_repository.get_run_stats()
        stats["active_in_memory"] = len(_active_runs)
        return stats
    except Exception as e:
        logger.error(f"Failed to get run stats: {e}")
        return {
            "total_runs": len(_active_runs),
            "active_in_memory": len(_active_runs),
            "error": str(e),
        }


@router.get("/runs/{run_id}")
async def get_run(
    run_id: str, api_key: str = Depends(require_api_key)
) -> Dict[str, Any]:
    """
    Get the current state of a CORE execution.

    Args:
        run_id: The unique run identifier

    Returns:
        COREState fields plus the live loop sentence
    """
    return _run_payload(await _load_run(run_id))


async def _load_run(run_id: str) -> COREState:
    """The run from memory, or else from the database. 404 if it is in neither."""
    if run_id in _active_runs:
        return _active_runs[run_id]

    # Fall back to database for completed/historical runs
    try:
        db_run = await run_repository.get_run(run_id)
        if db_run:
            # Reconstruct COREState from database state
            state_data = db_run.get("state")
            if state_data:
                # state is already a dict from JSONB
                if isinstance(state_data, str):
                    import json

                    state_data = json.loads(state_data)
                return COREState(**state_data)
            else:
                # Fallback: build minimal state from fields
                return COREState(
                    run_id=db_run["run_id"],
                    user_input=db_run.get("input_text")
                    or db_run.get("user_input")
                    or "",
                    conversation_id=db_run.get("conversation_id"),
                    user_id=db_run.get("user_id"),
                    response=db_run.get("response"),
                    current_node=db_run.get("current_node") or "START",
                )
    except Exception as e:
        logger.warning(f"Failed to fetch run {run_id} from database: {e}")

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found"
    )


@router.get("/runs/{run_id}/stream")
async def stream_run(
    run_id: str, user_input: str = "", api_key: str = Depends(require_api_key)
):
    """
    Stream execution updates via Server-Sent Events (SSE).

    This is where you watch CORE think in real-time.

    Args:
        run_id: The unique run identifier
        user_input: The user's input text (query parameter)

    Returns:
        StreamingResponse with SSE events
    """

    # Get or create state
    if run_id in _active_runs:
        state = _active_runs[run_id]
        # An approval is good for the run it was sent with, not for running the
        # same state again.
        state.config.pop("approved_capabilities", None)
        state.config.pop("approved_actions", None)
        state.config.pop("hitl_grants", None)
    else:
        # Create new state with user input
        state = COREState(run_id=run_id, user_input=user_input or "Hello, CORE!")
        _active_runs[run_id] = state

    return _stream_response(run_id, state)


@router.post("/runs/{run_id}/approve")
async def approve_run(
    run_id: str,
    request: ApproveRequest,
    api_key: dict = Depends(require_role(Role.AGENT)),
):
    """
    Carry out the held steps of a finished run that the user approved.

    Starts a new run that keeps the held run's plan and results and runs only
    the steps that waited, so what runs is what the user was shown. Steps not
    listed in ``approved_actions`` (including a write that waited on an approved
    one) are held again. Streams the same events as GET /runs/{run_id}/stream.

    Each held run can be approved once. 409 if it has nothing matching to
    approve, is still running, or was already approved.
    """
    held = _active_runs.setdefault(run_id, await _load_run(run_id))

    # No await between this check and setting resumed_by: one approval wins.
    capabilities = {p.action_id: p.capability_id for p in held.pending_confirmations}
    if held.resumed_by:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "This approval was already used. Run it again."
        )
    if (
        not held.is_complete()
        or held.plan is None
        or not set(request.approved_actions) <= capabilities.keys()
    ):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "These steps are not waiting for approval. Run the request again.",
        )

    state = COREState(
        conversation_id=held.conversation_id,
        user_id=held.user_id,
        user_input=held.user_input,
        intent=held.intent,
        plan=held.plan.model_copy(deep=True),
        step_results=list(held.step_results),
        pending_confirmations=list(held.pending_confirmations),
        blocked_actions=list(held.blocked_actions),
        resumed_from=run_id,
        config={
            **held.config,
            "approved_capabilities": sorted(
                {capabilities[a] for a in request.approved_actions}
            ),
            "approved_actions": request.approved_actions,
        },
    )
    held.resumed_by = state.run_id
    logger.info(
        "Run %s: user approved %d held step(s) (%s); carried out by run %s",
        run_id,
        len(request.approved_actions),
        ", ".join(state.config["approved_capabilities"]),
        state.run_id,
    )
    _active_runs[state.run_id] = state
    return _stream_response(state.run_id, state, persist=[held, state])


# ======================
# Helper Functions
# ======================


async def _persist(states: List[COREState]) -> None:
    for state in states:
        try:
            await run_repository.save_run(state.model_dump())
        except Exception as e:
            logger.warning(f"Failed to persist run {state.run_id}: {e}")


def _stream_response(
    run_id: str, state: COREState, persist: Optional[List[COREState]] = None
) -> StreamingResponse:
    """SSE response that runs ``state`` and streams its progress.

    ``persist``: states to save before the run starts and after it ends.
    """

    async def event_generator():
        """
        Generate SSE events for CORE execution progress.

        Event format:
        data: {"event": "node_start", "node": "comprehension", "timestamp": "..."}
        """
        await _persist(persist or [])
        try:
            # Get the CORE graph
            graph = get_core_graph().get_graph()

            # Stream execution updates
            yield f"data: {json.dumps({'event': 'start', 'run_id': run_id, 'timestamp': datetime.utcnow().isoformat()})}\n\n"

            # Execute graph step by step, yielding updates
            stopped = False
            async for event in _stream_graph_execution(graph, state):
                yield f"data: {json.dumps(event)}\n\n"
                await asyncio.sleep(0.1)  # Small delay for readability
                if event.get("event") in {"paused", "aborted"}:
                    stopped = True
                    break

            if stopped:
                return

            # Final event
            final_state = _active_runs.get(run_id, state)
            logger.info(
                f"[CORE STREAM] Sending final complete event, response: {(final_state.response or 'NONE')[:200]}"
            )
            held = _confirmation_event(run_id, final_state)
            if held:
                yield f"data: {json.dumps(held)}\n\n"
            yield f"data: {json.dumps({'event': 'complete', 'status': 'success', 'response': final_state.response, 'loop': _loop_sentence(final_state), 'timestamp': datetime.utcnow().isoformat()})}\n\n"

        except Exception as e:
            error_event = {
                "event": "error",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat(),
            }
            yield f"data: {json.dumps(error_event)}\n\n"
        await _persist(persist or [])

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_graph_execution(graph, state: COREState):
    """
    Execute the CORE graph and yield real-time progress events.
    """
    core_graph = get_core_graph()
    nodes_executed = []

    try:
        logger.info(f"[CORE STREAM] Starting graph execution for run_id={state.run_id}")
        # An approved re-run keeps its plan: go straight to the held steps.
        resuming = state.resuming
        await emit_run_started(state.run_id)

        if not resuming:
            # 1. Comprehension
            yield {
                "event": "node_start",
                "node": "comprehension",
                "message": NODE_MESSAGES["comprehension"]["start"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            await emit_node(
                state.run_id,
                "comprehension",
                phase="start",
                message=NODE_MESSAGES["comprehension"]["start"],
            )

            state = await asyncio.to_thread(core_graph.comprehension_node, state)
            nodes_executed.append("comprehension")
            _active_runs[state.run_id] = state
            if _run_aborted(state) or state.config.get("paused"):
                await emit_run_finished(
                    state.run_id, cancelled=True, message=_loop_sentence(state)
                )
                yield {
                    "event": "paused" if state.config.get("paused") else "aborted",
                    "run_id": state.run_id,
                    "loop": _loop_sentence(state),
                    "timestamp": datetime.utcnow().isoformat(),
                }
                return

            await emit_node(
                state.run_id,
                "comprehension",
                phase="complete",
                message=NODE_MESSAGES["comprehension"]["complete"],
            )
            yield {
                "event": "node_complete",
                "node": "comprehension",
                "message": NODE_MESSAGES["comprehension"]["complete"],
                "timestamp": datetime.utcnow().isoformat(),
            }

            if state.intent:
                yield {
                    "event": "intent_classified",
                    "intent_type": state.intent.type,
                    "confidence": state.intent.confidence,
                    "timestamp": datetime.utcnow().isoformat(),
                }

            if state.gate_outcome:
                yield {
                    "event": "gate",
                    "gate_outcome": state.gate_outcome,
                    "gate_message": state.gate_message,
                    "timestamp": datetime.utcnow().isoformat(),
                }

        # Route with the same gate the compiled graph uses
        next_node = (
            "orchestration"
            if resuming
            else route_after_comprehension(
                state.intent, state.gate_outcome, state.run_mode
            )
        )
        if next_node in ("catalyst", "council"):
            node_name = next_node
            yield {
                "event": "node_start",
                "node": node_name,
                "message": NODE_MESSAGES[node_name]["start"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            runner = (
                core_graph.catalyst_node
                if node_name == "catalyst"
                else core_graph.council_node
            )
            state = await asyncio.to_thread(runner, state)
            nodes_executed.append(node_name)
            yield {
                "event": "node_complete",
                "node": node_name,
                "message": NODE_MESSAGES[node_name]["complete"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            state = await asyncio.to_thread(core_graph.evaluation_node, state)
            nodes_executed.append("evaluation")
        elif next_node == "orchestration":
            if not resuming:
                # 2. Orchestration
                yield {
                    "event": "node_start",
                    "node": "orchestration",
                    "message": NODE_MESSAGES["orchestration"]["start"],
                    "timestamp": datetime.utcnow().isoformat(),
                }
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="start",
                    message=NODE_MESSAGES["orchestration"]["start"],
                )

                state = await asyncio.to_thread(core_graph.orchestration_node, state)
                nodes_executed.append("orchestration")
                _active_runs[state.run_id] = state
                await emit_node(
                    state.run_id,
                    "orchestration",
                    phase="complete",
                    message=NODE_MESSAGES["orchestration"]["complete"],
                )

                yield {
                    "event": "node_complete",
                    "node": "orchestration",
                    "message": NODE_MESSAGES["orchestration"]["complete"],
                    "timestamp": datetime.utcnow().isoformat(),
                }
                if _run_stopped(state):
                    await emit_run_finished(
                        state.run_id, cancelled=True, message=_loop_sentence(state)
                    )
                    yield _stopped_payload(state)
                    return

                if state.plan:
                    plan_steps = [
                        {"name": step.name, "description": step.description}
                        for step in state.plan.steps
                    ]
                    yield {
                        "event": "plan_created",
                        "goal": state.plan.goal,
                        "steps_count": len(state.plan.steps),
                        "steps": plan_steps,
                        "timestamp": datetime.utcnow().isoformat(),
                    }

            # 3. Reasoning
            yield {
                "event": "node_start",
                "node": "reasoning",
                "message": NODE_MESSAGES["reasoning"]["start"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            await emit_node(
                state.run_id,
                "reasoning",
                phase="start",
                message=NODE_MESSAGES["reasoning"]["start"],
            )

            state = await asyncio.to_thread(core_graph.reasoning_node, state)
            nodes_executed.append("reasoning")
            if state.graph_spec:
                await emit_graph_steps(state.run_id, state.step_results)
            await emit_reasoning_settled(
                state.run_id,
                held=bool(_held_step_ids(state) or state.pending_confirmations),
                complete_message=NODE_MESSAGES["reasoning"]["complete"],
            )

            yield {
                "event": "node_complete",
                "node": "reasoning",
                "message": NODE_MESSAGES["reasoning"]["complete"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            if _run_stopped(state):
                await emit_run_finished(
                    state.run_id, cancelled=True, message=_loop_sentence(state)
                )
                yield _stopped_payload(state)
                return

            logger.info(
                f"[CORE STREAM] Reasoning complete, step_results count: {len(state.step_results)}"
            )

            if state.step_results:
                for result in state.step_results:
                    logger.info(
                        f"[CORE STREAM] Yielding step_executed for {result.step_id}, status={result.status}"
                    )
                    yield {
                        "event": "step_executed",
                        "step_id": result.step_id,
                        "status": result.status,
                        "outputs": result.outputs,
                        "artifacts": result.artifacts or [],
                        "logs": result.logs or [],
                        "error": result.error,
                        "duration_seconds": result.duration_seconds,
                        "timestamp": datetime.utcnow().isoformat(),
                    }

            # 4. Evaluation
            logger.info("[CORE STREAM] Starting evaluation node")
            yield {
                "event": "node_start",
                "node": "evaluation",
                "message": NODE_MESSAGES["evaluation"]["start"],
                "timestamp": datetime.utcnow().isoformat(),
            }
            await emit_node(
                state.run_id,
                "evaluation",
                phase="start",
                message=NODE_MESSAGES["evaluation"]["start"],
            )

            state = await asyncio.to_thread(core_graph.evaluation_node, state)
            nodes_executed.append("evaluation")
            _active_runs[state.run_id] = state
            if _run_aborted(state) or state.config.get("paused"):
                await emit_run_finished(
                    state.run_id, cancelled=True, message=_loop_sentence(state)
                )
                yield {
                    "event": "paused" if state.config.get("paused") else "aborted",
                    "run_id": state.run_id,
                    "loop": _loop_sentence(state),
                    "timestamp": datetime.utcnow().isoformat(),
                }
                return

            await emit_node(
                state.run_id,
                "evaluation",
                phase="complete",
                message=NODE_MESSAGES["evaluation"]["complete"],
            )
            yield {
                "event": "node_complete",
                "node": "evaluation",
                "message": NODE_MESSAGES["evaluation"]["complete"],
                "timestamp": datetime.utcnow().isoformat(),
            }

            if state.eval_result:
                yield {
                    "event": "evaluation_complete",
                    "overall_status": state.eval_result.overall_status,
                    "confidence": state.eval_result.confidence,
                    "quality_score": state.eval_result.quality_score,
                    "timestamp": datetime.utcnow().isoformat(),
                }

        # 5. Conversation (always runs)
        logger.info("[CORE STREAM] Starting conversation node")
        yield {
            "event": "node_start",
            "node": "conversation",
            "message": NODE_MESSAGES["conversation"]["start"],
            "timestamp": datetime.utcnow().isoformat(),
        }
        await emit_node(
            state.run_id,
            "conversation",
            phase="start",
            message=NODE_MESSAGES["conversation"]["start"],
        )

        state = await asyncio.to_thread(core_graph.conversation_node, state)
        nodes_executed.append("conversation")
        await emit_node(
            state.run_id,
            "conversation",
            phase="complete",
            message=NODE_MESSAGES["conversation"]["complete"],
        )
        await emit_run_finished(state.run_id)

        logger.info(
            f"[CORE STREAM] Conversation complete, response length: {len(state.response or '')}"
        )
        logger.info(f"[CORE STREAM] Response preview: {(state.response or '')[:200]}")

        yield {
            "event": "node_complete",
            "node": "conversation",
            "message": NODE_MESSAGES["conversation"]["complete"],
            "timestamp": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"[CORE STREAM] Exception in graph execution: {e}", exc_info=True)
        await emit_run_finished(state.run_id, failed=True, message=str(e))
        yield {
            "event": "error",
            "error": f"Node execution failed: {str(e)}",
            "nodes_executed": nodes_executed,
            "timestamp": datetime.utcnow().isoformat(),
        }


async def _require_run(run_id: str) -> COREState:
    if run_id in _active_runs:
        return _active_runs[run_id]
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found"
    )


def _visited(state: COREState, node: str) -> bool:
    return node in (state.execution_history or [])


async def _run_node(state: COREState, node: str, runner: Callable) -> COREState:
    """Run one graph node and keep the in-memory run current."""
    start = NODE_MESSAGES.get(node, {}).get("start", node)
    complete = NODE_MESSAGES.get(node, {}).get("complete", node)
    telemetry_node = (
        node
        if node
        in {"comprehension", "orchestration", "reasoning", "evaluation", "conversation"}
        else "orchestration"
    )
    await emit_node(state.run_id, telemetry_node, phase="start", message=start)
    state = await asyncio.to_thread(runner, state)
    _active_runs[state.run_id] = state
    if node == "reasoning" and state.graph_spec:
        await emit_graph_steps(state.run_id, state.step_results)
    if node == "reasoning":
        await emit_reasoning_settled(
            state.run_id,
            held=bool(_held_step_ids(state) or state.pending_confirmations),
            complete_message=complete,
        )
    else:
        await emit_node(
            state.run_id,
            telemetry_node,
            phase="complete",
            message=complete,
        )
    return state


async def _continue_run(state: COREState) -> COREState:
    """Continue a paused or HITL-held run from the first unfinished node."""
    core_graph = get_core_graph()
    if not state.plan and not state.intent and not _visited(state, "comprehension"):
        state = await _run_node(state, "comprehension", core_graph.comprehension_node)

    next_node = (
        "orchestration"
        if state.plan
        else route_after_comprehension(state.intent, state.gate_outcome, state.run_mode)
    )
    if next_node == "catalyst":
        if not _visited(state, "catalyst"):
            state = await _run_node(state, "catalyst", core_graph.catalyst_node)
        if not state.eval_result:
            state = await _run_node(state, "evaluation", core_graph.evaluation_node)
    elif next_node == "council":
        if not _visited(state, "council"):
            state = await _run_node(state, "council", core_graph.council_node)
        if not state.eval_result:
            state = await _run_node(state, "evaluation", core_graph.evaluation_node)
    elif next_node == "orchestration":
        if not state.plan and not _visited(state, "orchestration"):
            state = await _run_node(
                state, "orchestration", core_graph.orchestration_node
            )
        held = bool(_held_step_ids(state))
        if state.plan and (held or not _visited(state, "reasoning")):
            state = await _run_node(state, "reasoning", core_graph.reasoning_node)
        if state.plan and (
            held or not _visited(state, "evaluation") or not state.eval_result
        ):
            state = await _run_node(state, "evaluation", core_graph.evaluation_node)

    if _held_step_ids(state):
        return state

    if not _visited(state, "conversation") or not state.response:
        state = await _run_node(state, "conversation", core_graph.conversation_node)
    return state


@router.post("/runs/{run_id}/pause")
async def pause_run(
    run_id: str, api_key: dict = Depends(require_role(Role.AGENT))
) -> Dict[str, Any]:
    """Ask a live stream to stop at the next node boundary."""
    state = await _require_run(run_id)
    state.config["paused"] = True
    _active_runs[run_id] = state
    return {"run_id": run_id, "paused": True, "loop": _loop_sentence(state)}


@router.post("/runs/{run_id}/abort")
async def abort_run(
    run_id: str, api_key: dict = Depends(require_role(Role.AGENT))
) -> Dict[str, Any]:
    """Abort a live or held run. Aborted runs cannot resume."""
    state = await _require_run(run_id)
    state.config["aborted"] = True
    state.config["paused"] = False
    state.response = state.response or "Run aborted."
    _active_runs[run_id] = state
    return {"run_id": run_id, "aborted": True, "loop": _loop_sentence(state)}


@router.post("/runs/{run_id}/hitl/grant")
async def grant_hitl(
    run_id: str,
    request: HitlGrantRequest,
    api_key: dict = Depends(require_role(Role.AGENT)),
) -> Dict[str, Any]:
    """Record human approval for held steps. Call resume afterwards."""
    state = await _require_run(run_id)
    if state.config.get("aborted"):
        raise HTTPException(status_code=409, detail="Run is aborted")
    grants = set(state.config.get("hitl_grants") or [])
    grants.update(request.step_ids)
    state.config["hitl_grants"] = sorted(grants)
    _active_runs[run_id] = state
    return {
        "run_id": run_id,
        "hitl_grants": state.config["hitl_grants"],
        "held_step_ids": _held_step_ids(state),
        "loop": _loop_sentence(state),
    }


@router.post("/runs/{run_id}/steer")
async def steer_run(
    run_id: str,
    request: SteerRequest,
    api_key: dict = Depends(require_role(Role.AGENT)),
) -> Dict[str, Any]:
    """Record a human steer note for the current run."""
    state = await _require_run(run_id)
    if state.config.get("aborted"):
        raise HTTPException(status_code=409, detail="Run is aborted")
    note = (request.text or "").strip()
    notes = list(state.config.get("steer_notes") or [])
    if note:
        notes.append(note)
    state.config["steer_notes"] = notes
    _active_runs[run_id] = state
    return {"run_id": run_id, "steer_notes": notes, "loop": _loop_sentence(state)}


@router.post("/runs/{run_id}/resume")
async def resume_run(
    run_id: str, api_key: dict = Depends(require_role(Role.AGENT))
) -> Dict[str, Any]:
    """Continue a paused or HITL-held run from the first unfinished node."""
    state = await _require_run(run_id)
    if state.config.get("aborted"):
        raise HTTPException(status_code=409, detail="Run is aborted")
    state.config["paused"] = False
    state = await _continue_run(state)
    await emit_run_finished(state.run_id)
    _active_runs[run_id] = state
    try:
        await run_repository.save_run(state.model_dump())
    except Exception as e:
        logger.warning(f"Failed to persist resumed run: {e}")
    await _persist_conversation_turn(
        state.conversation_id,
        role="assistant",
        content=state.response or "",
    )
    return {
        "run_id": run_id,
        "response": state.response,
        "loop": _loop_sentence(state),
        "held_step_ids": _held_step_ids(state),
        "next_action": (state.eval_result.next_action if state.eval_result else None),
    }


@router.delete("/runs/{run_id}")
async def delete_run(
    run_id: str, api_key: str = Depends(require_api_key)
) -> Dict[str, str]:
    """
    Delete a run from memory and database.
    """
    from app.dependencies import get_db_pool

    deleted_from = []

    # Remove from in-memory cache
    if run_id in _active_runs:
        del _active_runs[run_id]
        deleted_from.append("memory")

    # Remove from database
    try:
        pool = await get_db_pool()
        async with pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM core_runs WHERE run_id = $1", run_id
            )
            if "DELETE 1" in result:
                deleted_from.append("database")
    except Exception as e:
        logger.warning(f"Failed to delete run {run_id} from database: {e}")

    if deleted_from:
        return {"message": f"Run {run_id} deleted from: {', '.join(deleted_from)}"}
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found"
        )


@router.get("/runs")
async def list_runs(
    user_id: Optional[str] = None,
    status_filter: Optional[str] = None,
    limit: int = 50,
    include_db: bool = True,
    api_key: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """
    List runs (in-memory active + persisted in database).

    Args:
        user_id: Filter by user ID (optional)
        status_filter: Filter by status (optional)
        limit: Maximum number of results
        include_db: Whether to include database results (default True)
    """
    runs = {}

    # Add in-memory active runs
    for run_id, state in _active_runs.items():
        run_status = "completed" if state.is_complete() else "running"

        # Apply filters
        if user_id and state.user_id != user_id:
            continue
        if status_filter and run_status != status_filter:
            continue

        runs[run_id] = {
            "status": run_status,
            "current_node": state.current_node,
            "user_input": (
                state.user_input[:100] + "..."
                if len(state.user_input) > 100
                else state.user_input
            ),
            "started_at": state.started_at.isoformat(),
            "completed_at": (
                state.completed_at.isoformat() if state.completed_at else None
            ),
            "source": "memory",
        }

    # Include database runs for persistence across restarts
    if include_db:
        try:
            db_runs = await run_repository.list_runs(
                user_id=user_id, status=status_filter, limit=limit
            )
            for db_run in db_runs:
                rid = db_run["run_id"]
                if rid not in runs:  # Don't duplicate in-memory runs
                    # Repository rows expose the input as ``input_text`` and
                    # timestamps already ISO-serialized (see _row_to_dict).
                    db_input = (
                        db_run.get("input_text") or db_run.get("user_input") or ""
                    )
                    runs[rid] = {
                        "status": db_run.get("status", "unknown"),
                        "current_node": db_run.get("current_node"),
                        "user_input": (
                            db_input[:100] + "..." if len(db_input) > 100 else db_input
                        ),
                        "started_at": _iso(db_run.get("created_at")),
                        "completed_at": _iso(db_run.get("completed_at")),
                        "source": "database",
                    }
        except Exception as e:
            logger.warning(f"Failed to fetch runs from database: {e}")

    return {"total_runs": len(runs), "runs": runs}
