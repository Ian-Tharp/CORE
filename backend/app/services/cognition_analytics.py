"""Live cognition analytics for the Analytics page.

Values come from the in-memory cognition snapshot plus persisted council,
knowledge, and model-metric counts. Missing stores contribute zero rather
than sample telemetry.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.services.event_publisher import event_publisher

logger = logging.getLogger(__name__)


def _as_dicts(events: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for event in events:
        if isinstance(event, dict):
            out.append(event)
        elif hasattr(event, "model_dump"):
            out.append(event.model_dump())
    return out


def throughput_from_events(events: List[Dict[str, Any]], points: int = 24) -> List[int]:
    """Count cognition frames into the last `points` buckets."""
    if not events:
        return [0] * points
    window = events[-points:]
    offset = points - len(window)
    counts = [0] * points
    for index, _event in enumerate(window):
        counts[offset + index] = sum(
            1 for item in window[: index + 1] if item.get("event_type")
        )
    return counts


def summarize_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Derive KPI seeds from cognition frames."""
    reasoning = 0
    council_ids = set()
    confidences: List[float] = []
    hottest: Optional[str] = None
    hottest_count = 0
    stage_counts: Dict[str, int] = {}

    for event in events:
        event_type = event.get("event_type")
        if event_type == "agent_activity":
            agent_id = str(event.get("agent_id") or "")
            action = str(event.get("action") or "")
            blob = f"{agent_id} {action}".lower()
            if "reasoning" in blob and str(event.get("status")) == "complete":
                reasoning += 1
            for stage in ("comprehension", "orchestration", "reasoning", "evaluation"):
                if stage in blob:
                    stage_counts[stage] = stage_counts.get(stage, 0) + 1
        elif event_type == "council":
            session_id = event.get("council_session_id")
            if session_id:
                council_ids.add(str(session_id))
            confidence = event.get("confidence")
            if isinstance(confidence, (int, float)):
                confidences.append(float(confidence))

    if stage_counts:
        hottest = max(stage_counts, key=stage_counts.get)
        hottest_count = stage_counts[hottest]

    avg_confidence = (
        round(sum(confidences) / len(confidences) * 100) if confidences else 0
    )
    return {
        "reasoning_cycles": reasoning,
        "council_sessions": len(council_ids),
        "avg_confidence": avg_confidence,
        "hottest_stage": hottest,
        "hottest_count": hottest_count,
        "throughput": throughput_from_events(events),
    }


async def build_cognition_analytics() -> Dict[str, Any]:
    """Assemble the Analytics page payload from live stores."""
    events = _as_dicts(event_publisher.snapshot())
    summary = summarize_events(events)

    knowledge_nodes = 0
    try:
        from app.repository import knowledgebase_repository as kb_repo

        docs = await kb_repo.list_documents()
        knowledge_nodes = len(docs)
    except Exception as exc:
        logger.debug("Analytics knowledge count skipped: %s", exc)

    council_sessions = summary["council_sessions"]
    try:
        from app.repository import council_repository as council_repo

        sessions = await council_repo.list_sessions(limit=200)
        council_sessions = max(council_sessions, len(sessions))
    except Exception as exc:
        logger.debug("Analytics council count skipped: %s", exc)

    model_requests = 0
    model_errors = 0
    try:
        from app.repository.model_metrics_repository import get_model_stats

        stats = await get_model_stats()
        model_requests = int(stats.get("total_requests") or 0)
        for model in (stats.get("models") or {}).values():
            model_errors += int(model.get("error_count") or 0)
    except Exception as exc:
        logger.debug("Analytics model metrics skipped: %s", exc)

    reasoning_cycles = summary["reasoning_cycles"]
    throughput = summary["throughput"]
    try:
        from app.repository.run_repository import get_run_stats, list_runs

        run_stats = await get_run_stats()
        reasoning_cycles = max(
            reasoning_cycles, int(run_stats.get("completed_runs") or 0)
        )
        if not any(throughput):
            recent_runs = await list_runs(limit=24)
            throughput = throughput_from_events(
                [{"event_type": "run"} for _ in reversed(recent_runs)]
            )
    except Exception as exc:
        logger.debug("Analytics run stats skipped: %s", exc)

    insights: List[Dict[str, str]] = []
    if summary["hottest_stage"]:
        insights.append(
            {
                "id": "hotspot",
                "icon": "bolt",
                "text": (
                    f"{summary['hottest_stage'].capitalize()} emitted "
                    f"{summary['hottest_count']} live cognition frames."
                ),
                "tone": "warning",
            }
        )
    if model_requests:
        insights.append(
            {
                "id": "models",
                "icon": "memory",
                "text": (
                    f"{model_requests} model requests recorded, "
                    f"{model_errors} failed closed or errored."
                ),
                "tone": "info" if model_errors == 0 else "warning",
            }
        )
    if council_sessions:
        insights.append(
            {
                "id": "council",
                "icon": "groups",
                "text": f"{council_sessions} council session(s) are on record.",
                "tone": "info",
            }
        )
    if not insights:
        insights.append(
            {
                "id": "idle",
                "icon": "hourglass_empty",
                "text": "No cognition telemetry has been recorded yet.",
                "tone": "info",
            }
        )

    return {
        "source": "live",
        "kpis": [
            {
                "id": "reasoning",
                "label": "Completed Runs",
                "value": reasoning_cycles,
                "icon": "psychology",
                "accent": "energy",
                "trend": 0,
            },
            {
                "id": "council",
                "label": "Council Sessions",
                "value": council_sessions,
                "icon": "groups",
                "accent": "teal",
                "trend": 0,
            },
            {
                "id": "knowledge",
                "label": "Knowledge Nodes",
                "value": knowledge_nodes,
                "icon": "hub",
                "accent": "amber",
                "trend": 0,
            },
            {
                "id": "confidence",
                "label": "Avg Confidence",
                "value": summary["avg_confidence"],
                "unit": "%",
                "icon": "verified",
                "accent": "success",
                "trend": 0,
            },
        ],
        "throughput": throughput,
        "insights": insights,
        "model_requests": model_requests,
    }
