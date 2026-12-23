"""ATLAS-facing CORE pipeline endpoint.

POST /pipeline accepts the ATLAS cognition contract and runs the live engine
graph. Selected Digital Brain sources are composed into the model input, then
redacted from persistence and start webhooks.
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.controllers.engine import execute_run_state
from app.core.security import require_role, Role
from app.models.core_state import COREState
from app.services.pipeline_adapter import (
    compose_pipeline_input,
    map_pipeline_response,
    persistable_pipeline_state,
    pipeline_run_config,
    selected_sources,
)

router = APIRouter(tags=["pipeline"])


class PipelineRequest(BaseModel):
    """ATLAS cognition request."""

    message: str = Field(min_length=1)
    context: Dict[str, Any] = Field(default_factory=dict)
    tools_available: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    named_calls: List[Dict[str, Any]] = Field(default_factory=list)
    cancelled: bool = False


class StepSummary(BaseModel):
    name: str = ""
    status: str = ""
    duration_seconds: float = 0.0
    outputs: Dict[str, Any] = Field(default_factory=dict)


class PipelineResponse(BaseModel):
    """ATLAS cognition response."""

    run_id: str = ""
    result: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    next_action: str = "finalize"
    steps_taken: List[StepSummary] = Field(default_factory=list)
    artifacts: List[str] = Field(default_factory=list)
    intent_type: str = ""
    intent_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    recommended_tools: List[str] = Field(default_factory=list)
    sub_agent_briefs: List[Dict[str, Any]] = Field(default_factory=list)
    execution_history: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


@router.post("/pipeline", response_model=PipelineResponse)
async def run_pipeline(
    request: PipelineRequest, api_key: dict = Depends(require_role(Role.AGENT))
) -> PipelineResponse:
    """Run one CORE cognitive cycle for an ATLAS caller."""
    sources = selected_sources(request.context)
    composed = compose_pipeline_input(
        message=request.message,
        context=request.context,
        constraints=request.constraints,
        tools_available=request.tools_available,
    )
    state = COREState(
        user_input=composed,
        conversation_id=request.conversation_id,
        user_id=request.user_id,
    )
    state.config.update(
        pipeline_run_config(
            config=request.config,
            tools_available=request.tools_available,
            constraints=request.constraints,
            original_message=request.message,
            sources=sources,
            context=request.context,
        )
    )
    from app.services.frontier_contract import record_named_calls

    state.config["atlas_named_calls"] = record_named_calls(
        request.named_calls, cancelled=request.cancelled
    )
    if request.cancelled:
        state.config["aborted"] = True
        state.response = "Cancelled"
        state.gate_outcome = "refuse"
        state.gate_message = "Cancelled"
        return PipelineResponse.model_validate(map_pipeline_response(state))

    final_state = await execute_run_state(
        state,
        persist_snapshot=persistable_pipeline_state,
        started_user_input=request.message,
    )
    return PipelineResponse.model_validate(map_pipeline_response(final_state))
