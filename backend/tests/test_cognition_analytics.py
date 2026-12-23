"""Live cognition analytics never fall back to sample KPI numbers."""

from __future__ import annotations

from app.services.cognition_analytics import summarize_events, throughput_from_events
from app.services.event_publisher import event_publisher


def test_summarize_events_counts_reasoning_and_council() -> None:
    events = [
        {
            "event_type": "agent_activity",
            "agent_id": "reasoning-agent",
            "action": "reasoning_complete",
            "status": "complete",
        },
        {
            "event_type": "council",
            "council_session_id": "c1",
            "confidence": 0.8,
        },
        {
            "event_type": "council",
            "council_session_id": "c1",
            "confidence": 0.6,
        },
    ]
    summary = summarize_events(events)
    assert summary["reasoning_cycles"] == 1
    assert summary["council_sessions"] == 1
    assert summary["avg_confidence"] == 70
    assert summary["hottest_stage"] == "reasoning"


def test_throughput_stays_zero_when_idle() -> None:
    assert throughput_from_events([]) == [0] * 24


def test_analytics_endpoint_returns_live_source(monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.controllers import cognition

    monkeypatch.setenv("CORE_AUTH_DISABLED", "true")
    event_publisher.reset_history()
    app = FastAPI()
    app.include_router(cognition.router)
    client = TestClient(app)
    response = client.get("/cognition/analytics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "live"
    assert payload["kpis"][0]["value"] != 1284
    assert payload["kpis"][0]["label"] == "Completed Runs"
    assert len(payload["throughput"]) == 24
