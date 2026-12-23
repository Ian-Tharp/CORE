"""Judge a recorded Dynamic Subgraphs trace with fail-closed CORE rules."""

from __future__ import annotations

from typing import Any, Dict


def judge_graph_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Score a recorded graph run. Waiting or failed nodes cannot finalize."""
    nodes = trace.get("nodes") if isinstance(trace.get("nodes"), list) else []
    waiting = [
        node
        for node in nodes
        if isinstance(node, dict) and node.get("status") == "waiting"
    ]
    failed = [
        node
        for node in nodes
        if isinstance(node, dict) and node.get("status") in {"failure", "error"}
    ]
    status = str(trace.get("status") or "")
    if waiting or status == "paused":
        return {
            "passed": False,
            "next_action": "ask_user",
            "reason": "graph is waiting for a human event",
        }
    if failed or status == "failed":
        return {
            "passed": False,
            "next_action": "ask_user",
            "reason": "graph trace contains a failed node",
        }
    if status == "completed" and nodes:
        return {
            "passed": True,
            "next_action": "finalize",
            "reason": "recorded graph trace completed",
        }
    return {
        "passed": False,
        "next_action": "ask_user",
        "reason": "graph trace is incomplete",
    }
