"""Slice 2.4: nested and Catalyst children inherit a parent pass packet."""

from __future__ import annotations

from app.models.core_state import COREState, EvaluationResult, UserIntent
from app.services.pass_packet import (
    PassPacket,
    inherit_pass_packet,
    refresh_pass_packet,
    spawn_child_state,
)


def _parent_state() -> COREState:
    state = COREState(user_input="summarize the selected notes")
    state.intent = UserIntent(
        type="task",
        description="summarize notes",
        confidence=0.8,
        context_retrieved="Known from memory:\n- [fact] Atlas uses CORE",
    )
    state.memory_grounding = {
        "hits": [{"kind": "fact", "content": "Atlas uses CORE"}],
        "gaps": ["project deadline"],
        "cues": ["project deadline"],
    }
    state.config["atlas_selected_sources"] = [
        {"path": "Plan.md", "content": "secret body", "truncated": False},
        {"path": "Missing.md", "content": "", "truncated": False},
    ]
    state.eval_result = EvaluationResult(
        overall_status="needs_revision",
        confidence=0.4,
        meets_requirements=False,
        quality_score=0.3,
        next_action="revise_plan",
    )
    return state


def test_refresh_collects_hits_gaps_paths_and_eval_action():
    state = _parent_state()

    packet = refresh_pass_packet(state)

    assert isinstance(packet, PassPacket)
    assert packet.hits == ["Atlas uses CORE"]
    assert packet.gaps == ["project deadline"]
    assert packet.selected_paths == ["Plan.md", "Missing.md"]
    assert packet.last_eval_next_action == "revise_plan"
    assert "Atlas uses CORE" in (packet.context_retrieved or "")
    assert "secret body" not in (packet.context_retrieved or "")
    assert state.pass_packet == packet


def test_child_inherits_packet_without_source_bodies():
    parent = _parent_state()
    refresh_pass_packet(parent)

    child = spawn_child_state(parent, user_input="expand the outline")

    assert child.run_id != parent.run_id
    assert child.config["parent_run_id"] == parent.run_id
    assert child.pass_packet is not None
    assert child.pass_packet.selected_paths == ["Plan.md", "Missing.md"]
    assert child.pass_packet.gaps == ["project deadline"]
    assert child.pass_packet.last_eval_next_action == "revise_plan"
    inherited_sources = child.config.get("atlas_selected_sources") or []
    assert inherited_sources == [
        {"path": "Plan.md"},
        {"path": "Missing.md"},
    ]
    assert all("content" not in item for item in inherited_sources)


def test_inherit_is_noop_when_parent_has_no_packet():
    parent = COREState(user_input="hello")
    child = COREState(user_input="child")

    inherit_pass_packet(parent, child)

    assert child.pass_packet is None
    assert "parent_run_id" not in child.config
