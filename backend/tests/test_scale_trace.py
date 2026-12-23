"""Slice 5.3: CORE emits scale-addressable traces; nested UX stays outside CORE."""

from __future__ import annotations

from app.models.core_state import COREState
from app.services.scale_trace import emit_scale_trace


def test_scale_trace_is_addressable_without_ui_zoom():
    state = COREState(user_input="nested work")
    state.config["parent_run_id"] = "parent-1"
    trace = emit_scale_trace(state, scale="cluster", cluster_phase="synthesize")
    assert trace["run_id"] == state.run_id
    assert trace["parent_run_id"] == "parent-1"
    assert trace["scale"] == "cluster"
    assert trace["cluster_phase"] == "synthesize"
    assert "zoom" not in trace
    assert trace["owner"] == "core-kernel"
