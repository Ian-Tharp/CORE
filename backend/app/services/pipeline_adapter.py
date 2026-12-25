"""ATLAS /pipeline adapter: compose bounded input, gate tools, redact persistence."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.models.core_state import COREState

SOURCE_CONTENT_LIMIT = 4000
SOURCE_COUNT_LIMIT = 8
HISTORY_TURN_LIMIT = 10
PERSONA_FIELD_LIMIT = 400
CONSTRAINT_VALUE_LIMIT = 500
TOTAL_INPUT_LIMIT = 20000

_PERSONA_FIELDS = ("persona_soul", "persona_voice", "persona_values")


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def selected_sources(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return only explicitly selected Digital Brain sources, bounded."""
    raw = context.get("digital_brain_sources")
    if not isinstance(raw, list):
        return []
    sources: List[Dict[str, Any]] = []
    for item in raw[:SOURCE_COUNT_LIMIT]:
        if not isinstance(item, dict):
            continue
        path = _as_text(item.get("path")).strip()
        if not path:
            continue
        content = _clip(_as_text(item.get("content")), SOURCE_CONTENT_LIMIT)
        sources.append(
            {
                "path": path,
                "content": content,
                "truncated": bool(item.get("truncated"))
                or len(_as_text(item.get("content"))) > SOURCE_CONTENT_LIMIT,
            }
        )
    return sources


def compose_pipeline_input(
    *,
    message: str,
    context: Optional[Dict[str, Any]] = None,
    constraints: Optional[Dict[str, Any]] = None,
    tools_available: Optional[List[str]] = None,
) -> str:
    """Build the CORE user_input from the ATLAS pipeline request.

    Only the user message, conversation history, selected sources, bounded
    persona fields, and explicit constraints are included. Other context keys
    are ignored so unselected vault material cannot leak into the run.
    """
    context = context or {}
    constraints = constraints or {}
    tools_available = tools_available or []
    sections: List[str] = [message.strip()]

    history = []
    conversation = context.get("conversation")
    if isinstance(conversation, dict):
        raw_history = conversation.get("history")
        if isinstance(raw_history, list):
            history = raw_history[-HISTORY_TURN_LIMIT:]
    if history:
        lines = ["Conversation:"]
        for turn in history:
            if not isinstance(turn, dict):
                continue
            role = _as_text(turn.get("role") or "user")
            content = _clip(_as_text(turn.get("content")), SOURCE_CONTENT_LIMIT)
            if content:
                lines.append(f"{role}: {content}")
        if len(lines) > 1:
            sections.append("\n".join(lines))

    sources = selected_sources(context)
    if sources:
        lines = ["Selected sources:"]
        for source in sources:
            marker = " (excerpt)" if source["truncated"] else ""
            lines.append(f"- {source['path']}{marker}")
            if source["content"]:
                lines.append(source["content"])
        sections.append("\n".join(lines))

    persona = context.get("persona")
    if isinstance(persona, dict):
        lines = ["Persona:"]
        for field in _PERSONA_FIELDS:
            value = _clip(_as_text(persona.get(field)).strip(), PERSONA_FIELD_LIMIT)
            if value:
                lines.append(f"{field}: {value}")
        if len(lines) > 1:
            sections.append("\n".join(lines))

    policy = []
    if constraints:
        lines = ["Constraints:"]
        for key, value in constraints.items():
            lines.append(f"- {key}: {_clip(_as_text(value), CONSTRAINT_VALUE_LIMIT)}")
        policy.append("\n".join(lines))

    if tools_available:
        policy.append("Allowed tools: " + ", ".join(tools_available))
    else:
        policy.append("Allowed tools: none. Do not use tools.")

    # Clip the material, never the rules: long sources must not push them out.
    rules = "\n\n" + "\n\n".join(policy)
    body = "\n\n".join(section for section in sections if section)
    return _clip(body, max(0, TOTAL_INPUT_LIMIT - len(rules))) + rules


def pipeline_run_config(
    *,
    config: Optional[Dict[str, Any]] = None,
    tools_available: Optional[List[str]] = None,
    constraints: Optional[Dict[str, Any]] = None,
    original_message: str = "",
    sources: Optional[List[Dict[str, Any]]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge caller config and disable CORE tools unless ATLAS listed some."""
    tools_available = list(tools_available or [])
    merged = dict(config or {})
    merged["enable_tools"] = bool(tools_available)
    merged["atlas_tools_available"] = tools_available
    merged["atlas_constraints"] = dict(constraints or {})
    merged["atlas_original_message"] = original_message
    merged["atlas_selected_sources"] = list(sources or [])
    merged["atlas_pipeline"] = True
    context = context or {}
    # The composed input wraps the message in persona and rules, which hides a
    # bare "fix it". Check the message itself, unless history or sources can
    # say what "it" is.
    conversation = context.get("conversation")
    has_history = isinstance(conversation, dict) and bool(conversation.get("history"))
    merged["atlas_standalone_message"] = (
        "" if has_history or sources else original_message
    )
    merged["atlas_context"] = {
        "workspace": context.get("workspace"),
        "workspace_bridge": context.get("workspace_bridge"),
        "scheduler": context.get("scheduler"),
    }
    return merged


def persistable_pipeline_state(state: COREState) -> Dict[str, Any]:
    """Return a persistence snapshot with selected source bodies removed."""
    data = state.model_dump()
    original = _as_text(state.config.get("atlas_original_message")) or state.user_input
    sources = state.config.get("atlas_selected_sources") or []
    redacted_sources = []
    if isinstance(sources, list):
        for item in sources:
            if not isinstance(item, dict):
                continue
            path = _as_text(item.get("path")).strip()
            if not path:
                continue
            redacted_sources.append(
                {
                    "path": path,
                    "truncated": bool(item.get("truncated")),
                    "chars": len(_as_text(item.get("content"))),
                }
            )
    config = dict(data.get("config") or {})
    config["atlas_selected_sources"] = redacted_sources
    bodies = [
        _as_text(item.get("content"))
        for item in sources
        if isinstance(item, dict) and _as_text(item.get("content"))
    ]
    if isinstance(config.get("inherited_context"), str):
        config["inherited_context"] = _redact_bodies(
            config["inherited_context"], bodies
        )
    data["config"] = config
    intent = data.get("intent")
    if isinstance(intent, dict) and isinstance(intent.get("context_retrieved"), str):
        intent = dict(intent)
        intent["context_retrieved"] = _redact_bodies(
            intent["context_retrieved"], bodies
        )
        data["intent"] = intent
    packet = data.get("pass_packet")
    if isinstance(packet, dict) and isinstance(packet.get("context_retrieved"), str):
        packet = dict(packet)
        packet["context_retrieved"] = _redact_bodies(
            packet["context_retrieved"], bodies
        )
        data["pass_packet"] = packet
    data["user_input"] = original
    user_message = data.get("user_message")
    if isinstance(user_message, dict) and user_message.get("content"):
        user_message = dict(user_message)
        user_message["content"] = original
        data["user_message"] = user_message
    return data


def _redact_bodies(text: str, bodies: List[str]) -> str:
    redacted = text
    for body in bodies:
        if body:
            redacted = redacted.replace(body, "[redacted selected source]")
    return redacted


def _cite_selected_sources(response: str, sources: Any) -> str:
    """Append selected-path citations and label sources that had no body."""
    if not isinstance(sources, list) or not sources:
        return response
    if "\nSources:" in f"\n{response}":
        return response
    lines = ["", "Sources:"]
    cited_any = False
    for item in sources:
        if not isinstance(item, dict):
            continue
        path = _as_text(item.get("path")).strip()
        if not path:
            continue
        cited_any = True
        content = _as_text(item.get("content")).strip()
        if not content:
            lines.append(f"- {path} (missing evidence)")
        elif item.get("truncated"):
            lines.append(f"- {path} (excerpt)")
        else:
            lines.append(f"- {path}")
    if not cited_any:
        return response
    return (response.rstrip() + "\n" + "\n".join(lines)).strip()


def map_pipeline_response(state: COREState) -> Dict[str, Any]:
    """Map a finished COREState onto the ATLAS pipeline response shape."""
    intent = state.intent
    eval_result = state.eval_result
    next_action = "finalize"
    confidence: Optional[float] = None
    if eval_result is not None:
        next_action = eval_result.next_action
        confidence = eval_result.confidence
    elif intent is not None:
        confidence = intent.confidence
    if state.gate_outcome in {"clarify", "refuse"} or state.refusal is not None:
        next_action = "ask_user"
    if state.errors:
        next_action = "ask_user"

    steps = []
    for result in state.step_results:
        steps.append(
            {
                "name": result.step_id,
                "status": result.status,
                "duration_seconds": result.duration_seconds,
                "outputs": result.outputs,
            }
        )

    artifacts: List[str] = []
    for result in state.step_results:
        artifacts.extend(result.artifacts)

    cited = _cite_selected_sources(
        state.response or "",
        state.config.get("atlas_selected_sources") or [],
    )
    return {
        "run_id": state.run_id,
        "result": cited,
        "confidence": confidence,
        "next_action": next_action,
        "steps_taken": steps,
        "artifacts": artifacts,
        "intent_type": intent.type if intent else "",
        "intent_confidence": intent.confidence if intent else None,
        "recommended_tools": list(intent.tools_needed) if intent else [],
        "sub_agent_briefs": [],
        "execution_history": list(state.execution_history),
        "errors": list(state.errors),
        "metadata": {
            "gate_outcome": state.gate_outcome,
            "core_contract": "pipeline",
            "named_calls": state.config.get("atlas_named_calls"),
        },
    }
