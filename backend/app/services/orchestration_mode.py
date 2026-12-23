"""Orchestration mode: cheap step plans by default, GraphSpec when shape matters."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal
from uuid import uuid4

from app.models.core_state import ExecutionPlan, PlanStep

Mode = Literal["steps", "graph"]


def orchestration_mode() -> Mode:
    raw = (os.getenv("CORE_ORCHESTRATION_MODE") or "steps").strip().lower()
    return "graph" if raw == "graph" else "steps"


def shape_matters(plan: ExecutionPlan) -> bool:
    """Graph shape matters for branches, joins, HITL waits, or explicit deps."""
    if len(plan.steps) > 1:
        return True
    return any(step.requires_hitl or step.dependencies for step in plan.steps)


def _kind_for_step(step: PlanStep) -> str:
    # A tool step stays a tool call: the action guard holds it when it needs
    # approval. As a wait node, a granted write would report success unrun.
    if step.tool:
        return "tool_call"
    if step.requires_hitl:
        return "wait_for_event"
    return "llm_call"


def emit_graph_spec(plan: ExecutionPlan) -> Dict[str, Any]:
    """Emit a DS-shaped GraphSpec dict without importing or mutating DS."""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, str]] = []
    previous = "START"
    for step in plan.steps:
        kind = _kind_for_step(step)
        if kind == "tool_call":
            params: Dict[str, Any] = {
                "tool_name": step.tool,
                "args": dict(step.params or {}),
            }
        elif kind == "wait_for_event":
            params = {"event_type": "hitl_grant"}
        else:
            params = {"instruction": step.description or step.name}
        nodes.append(
            {
                "id": step.id,
                "kind": kind,
                "inputs": [],
                "outputs": [],
                "params": params,
            }
        )
        edges.append({"from": previous, "to": step.id})
        previous = step.id
    edges.append({"from": previous, "to": "END"})
    return {
        "schema_version": 1,
        "graph_id": str(uuid4()),
        "goal": plan.goal,
        "rationale": "CORE orchestration emitted a GraphSpec because shape matters",
        "budget": {
            "max_nodes": 12,
            "max_depth": 2,
            "max_wall_seconds": 90,
            "max_llm_calls": 8,
            "max_fanout": 4,
        },
        "nodes": nodes,
        "edges": edges,
        "metadata": {"purpose": "core-orchestration"},
    }
