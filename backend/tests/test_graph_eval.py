"""Slice 4.4: Evaluation judges recorded graph traces."""

from __future__ import annotations

from app.services.graph_eval import judge_graph_trace


def test_successful_trace_can_finalize():
    verdict = judge_graph_trace(
        {
            "status": "completed",
            "nodes": [
                {"id": "n1", "kind": "tool_call", "status": "success"},
                {"id": "n2", "kind": "llm_call", "status": "success"},
            ],
        }
    )
    assert verdict["next_action"] == "finalize"
    assert verdict["passed"] is True


def test_failed_or_waiting_trace_cannot_finalize():
    failed = judge_graph_trace(
        {
            "status": "failed",
            "nodes": [{"id": "n1", "kind": "tool_call", "status": "failure"}],
        }
    )
    waiting = judge_graph_trace(
        {
            "status": "paused",
            "nodes": [{"id": "n1", "kind": "wait_for_event", "status": "waiting"}],
        }
    )
    assert failed["next_action"] == "ask_user"
    assert waiting["next_action"] == "ask_user"
    assert failed["passed"] is False
    assert waiting["passed"] is False


def test_wait_for_event_kind_alone_is_not_a_hold():
    verdict = judge_graph_trace(
        {
            "status": "completed",
            "nodes": [{"id": "n1", "kind": "wait_for_event", "status": "success"}],
        }
    )
    assert verdict["passed"] is True
    assert verdict["next_action"] == "finalize"
