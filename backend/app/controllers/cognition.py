"""REST snapshot of recent cognition events for command-deck backfill."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.auth import require_api_key
from app.services.cognition_analytics import build_cognition_analytics
from app.services.event_publisher import event_publisher

router = APIRouter(prefix="/cognition", tags=["cognition"])


@router.get("/snapshot")
async def get_cognition_snapshot(
    api_key: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """Return the latest in-memory cognition frames, oldest first."""
    return {"events": event_publisher.snapshot()}


@router.get("/analytics")
async def get_cognition_analytics(
    api_key: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """Return live KPI, throughput, and insight values for the Analytics page."""
    return await build_cognition_analytics()
