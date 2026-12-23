"""Scale-addressable traces. Nested UX zoom belongs outside CORE."""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.models.core_state import COREState


def emit_scale_trace(
    state: COREState,
    *,
    scale: str,
    cluster_phase: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "owner": "core-kernel",
        "run_id": state.run_id,
        "parent_run_id": state.config.get("parent_run_id"),
        "scale": scale,
        "cluster_phase": cluster_phase or state.config.get("cluster_phase"),
        "nodes": list(state.execution_history),
    }
