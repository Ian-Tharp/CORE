"""MMCNC lineage: parent/child ids, cluster phase, residue contraction."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.models.core_state import COREState


def record_lineage(
    parent: COREState,
    child: COREState,
    *,
    cluster_phase: str,
    scale: str = "microcosm",
) -> Dict[str, Any]:
    child.config["parent_run_id"] = parent.run_id
    child.config["cluster_phase"] = cluster_phase
    child.config["scale"] = scale
    lineage = {
        "parent_run_id": parent.run_id,
        "child_run_id": child.run_id,
        "cluster_phase": cluster_phase,
        "scale": scale,
    }
    children = list(parent.config.get("child_run_ids") or [])
    children.append(child.run_id)
    parent.config["child_run_ids"] = children
    parent.config["lineage"] = lineage
    return lineage


def contract_residue(
    *,
    champion: Dict[str, Any],
    dissent: Optional[Dict[str, Any]] = None,
    extras: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Keep champion plus one dissent; drop the rest of the cluster residue."""
    _ = extras
    contracted = {"champion": dict(champion)}
    if dissent:
        contracted["dissent"] = dict(dissent)
    return contracted
