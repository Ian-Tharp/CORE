"""Cognition REST snapshot backfills the command deck after a late connect."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.models.ws_events import AgentActivityEvent, AgentStatus
from app.services.event_publisher import EventPublisher, event_publisher


@pytest.mark.asyncio
async def test_publish_records_snapshot_event():
    publisher = EventPublisher()
    event = AgentActivityEvent(
        agent_id="comprehension-agent",
        action="comprehension_complete",
        status=AgentStatus.COMPLETE,
        message="understood",
    )
    with patch.object(publisher._manager, "broadcast_to_all", new=AsyncMock()):
        await publisher.publish(event)

    snapshot = publisher.snapshot()
    assert len(snapshot) == 1
    assert snapshot[0]["event_type"] == "agent_activity"
    assert snapshot[0]["agent_id"] == "comprehension-agent"


def test_snapshot_endpoint_returns_recent_events(monkeypatch):
    from app.controllers import cognition

    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    event_publisher.reset_history()
    event_publisher._history.append(
        {
            "event_type": "agent_activity",
            "agent_id": "reasoning-agent",
            "action": "reasoning_start",
            "status": "thinking",
        }
    )

    app = FastAPI()
    app.include_router(cognition.router)
    with TestClient(app) as client:
        resp = client.get("/cognition/snapshot")

    assert resp.status_code == 200
    body = resp.json()
    assert body["events"][0]["agent_id"] == "reasoning-agent"
