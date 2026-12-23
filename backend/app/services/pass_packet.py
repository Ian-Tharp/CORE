"""Pass packet inherited by nested and Catalyst children.

A child run should start with the parent's retrieved hits, remaining gaps,
selected source paths, and last evaluation action. Source bodies stay on the
parent so a child cannot widen the evidence set.
"""

from __future__ import annotations

from typing import Any, List

from app.models.core_state import COREState, PassPacket


def _hit_texts(raw_hits: Any) -> List[str]:
    texts: List[str] = []
    if not isinstance(raw_hits, list):
        return texts
    for item in raw_hits:
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())
            continue
        if isinstance(item, dict):
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content.strip())
    return texts


def _gap_texts(raw_gaps: Any) -> List[str]:
    gaps: List[str] = []
    if not isinstance(raw_gaps, list):
        return gaps
    for item in raw_gaps:
        if isinstance(item, str) and item.strip():
            gaps.append(item.strip())
        elif isinstance(item, dict):
            phrase = item.get("phrase")
            if isinstance(phrase, str) and phrase.strip():
                gaps.append(phrase.strip())
    return gaps


def _selected_paths(state: COREState) -> List[str]:
    paths: List[str] = []
    sources = state.config.get("atlas_selected_sources") or []
    if not isinstance(sources, list):
        return paths
    for item in sources:
        if isinstance(item, str) and item.strip():
            paths.append(item.strip())
            continue
        if isinstance(item, dict):
            path = item.get("path")
            if isinstance(path, str) and path.strip():
                paths.append(path.strip())
    return paths


def build_pass_packet(state: COREState) -> PassPacket:
    """Assemble the current inheritance packet from live run state."""
    grounding = (
        state.memory_grounding if isinstance(state.memory_grounding, dict) else {}
    )
    context = None
    if state.intent and state.intent.context_retrieved:
        context = state.intent.context_retrieved
    elif state.pass_packet and state.pass_packet.context_retrieved:
        context = state.pass_packet.context_retrieved
    next_action = None
    if state.eval_result is not None:
        next_action = state.eval_result.next_action
    elif state.pass_packet is not None:
        next_action = state.pass_packet.last_eval_next_action
    return PassPacket(
        hits=_hit_texts(grounding.get("hits")),
        gaps=_gap_texts(grounding.get("gaps")),
        selected_paths=_selected_paths(state),
        last_eval_next_action=next_action,
        context_retrieved=context,
    )


def refresh_pass_packet(state: COREState) -> PassPacket:
    """Write the latest packet onto the run and return it."""
    packet = build_pass_packet(state)
    state.pass_packet = packet
    return packet


def inherit_pass_packet(parent: COREState, child: COREState) -> None:
    """Copy the parent packet onto a child without widening evidence."""
    packet = parent.pass_packet
    if packet is None:
        return
    child.pass_packet = packet.model_copy(deep=True)
    child.config["parent_run_id"] = parent.run_id
    child.config["atlas_selected_sources"] = [
        {"path": path} for path in packet.selected_paths
    ]
    if packet.context_retrieved:
        child.config["inherited_context"] = packet.context_retrieved


def spawn_child_state(parent: COREState, *, user_input: str) -> COREState:
    """Create a child run that inherits the parent pass packet."""
    refresh_pass_packet(parent)
    child = COREState(
        user_input=user_input,
        conversation_id=parent.conversation_id,
        user_id=parent.user_id,
    )
    inherit_pass_packet(parent, child)
    return child
