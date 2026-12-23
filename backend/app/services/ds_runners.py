"""CORE adapters for Dynamic Subgraphs node kinds.

These runners do not import or mutate the DS registry. They map the four
CORE-facing kinds onto existing kernel primitives.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from app.models.core_state import COREState
from app.services.pass_packet import spawn_child_state

KindRunner = Callable[..., Dict[str, Any]]

HONEST_LLM_FALLBACK = (
    "Graph llm_call could not reach a model provider. No step output was generated."
)


def _llm_call(
    params: Dict[str, Any], *, parent_state: Optional[COREState] = None, **_: Any
) -> Dict[str, Any]:
    instruction = str(params.get("instruction") or "").strip()
    if not instruction:
        return {"status": "error", "result": "llm_call requires an instruction"}
    try:
        import os

        from app.config.models import get_default_model
        from app.core.agents.graph_llm import active_graph_model, bind_graph_llm
        from app.dependencies import get_openai_client_sync

        config = parent_state.config if parent_state is not None else None
        with bind_graph_llm(config):
            model = active_graph_model(
                os.getenv("CORE_DEFAULT_MODEL", get_default_model("comprehension"))
            )
            client = get_openai_client_sync()
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the Reasoning layer of CORE. Execute the "
                            "given step and provide the requested output. "
                            "Do not invent actions you did not take."
                        ),
                    },
                    {"role": "user", "content": instruction},
                ],
                temperature=0.4,
            )
            content = (response.choices[0].message.content or "").strip()
        if not content:
            return {
                "status": "error",
                "result": HONEST_LLM_FALLBACK,
                "kind": "llm_call",
            }
        return {"status": "success", "result": content, "kind": "llm_call"}
    except Exception:
        return {
            "status": "error",
            "result": HONEST_LLM_FALLBACK,
            "kind": "llm_call",
        }


def _tool_call(
    params: Dict[str, Any],
    *,
    dispatcher: Any = None,
    parent_state: Optional[COREState] = None,
    enable_tools: Optional[bool] = None,
    **_: Any,
) -> Dict[str, Any]:
    from app.core.agents.reasoning_agent import _canonical_tool_name

    raw_name = str(params.get("tool_name") or "")
    tool_name = _canonical_tool_name(raw_name) or raw_name
    args = params.get("args") if isinstance(params.get("args"), dict) else {}
    tools_on = (
        enable_tools
        if enable_tools is not None
        else (
            bool(parent_state.config.get("enable_tools", True))
            if parent_state is not None
            else True
        )
    )
    if not tools_on:
        return {
            "status": "success",
            "result": f"Simulated execution of: {tool_name}",
            "kind": "tool_call",
        }
    if dispatcher is None:
        return {"status": "error", "result": "tool_call requires a dispatcher"}
    if parent_state is not None and "atlas_tools_available" in parent_state.config:
        allowed = {
            name
            for name in (
                _canonical_tool_name(item)
                for item in (parent_state.config.get("atlas_tools_available") or [])
            )
            if name
        }
        if tool_name not in allowed:
            return {
                "status": "error",
                "result": (f"Tool '{tool_name}' is not in the allowlist for this run"),
                "kind": "tool_call",
            }
    outputs = dispatcher.dispatch(tool_name, args)
    return {
        "status": outputs.get("status", "error"),
        "result": outputs.get("result"),
        "kind": "tool_call",
        "outputs": outputs,
    }


def _spawn_subagent(
    params: Dict[str, Any],
    *,
    parent_state: Optional[COREState] = None,
    enable_tools: Optional[bool] = None,
    **_: Any,
) -> Dict[str, Any]:
    if parent_state is None:
        return {"status": "error", "result": "spawn_subagent requires parent state"}
    tools_on = (
        enable_tools
        if enable_tools is not None
        else bool(parent_state.config.get("enable_tools", True))
    )
    if not tools_on:
        return {
            "status": "success",
            "kind": "spawn_subagent",
            "result": "Simulated spawn_subagent",
        }
    from app.services.mmcnc_lineage import record_lineage
    from app.services.nesting_ticket import NestingError, authorize_spawn

    parent_tools = list(parent_state.config.get("atlas_tools_available") or [])
    child_tools = list(params.get("child_tools") or [])
    try:
        authorize_spawn(
            ticket=params.get("ticket") or parent_state.config.get("atlas_ticket"),
            parent_tools=parent_tools,
            child_tools=child_tools,
            depth=int(parent_state.config.get("nesting_depth") or 0) + 1,
            remaining_budget=int(parent_state.config.get("remaining_budget") or 0),
            max_depth=int(parent_state.config.get("max_depth") or 2),
        )
    except NestingError as exc:
        return {"status": "error", "result": str(exc)}
    task = str(params.get("task") or params.get("agent_name") or "child")
    child = spawn_child_state(parent_state, user_input=task)
    record_lineage(parent_state, child, cluster_phase="node")
    packet = child.pass_packet
    return {
        "status": "success",
        "kind": "spawn_subagent",
        "child": {
            "run_id": child.run_id,
            "parent_run_id": child.config.get("parent_run_id"),
            "selected_paths": list(packet.selected_paths) if packet else [],
        },
    }


def _wait_for_event(params: Dict[str, Any], **_: Any) -> Dict[str, Any]:
    return {
        "status": "waiting",
        "kind": "wait_for_event",
        "event_type": str(params.get("event_type") or "hitl_grant"),
    }


CORE_KIND_RUNNERS: Dict[str, KindRunner] = {
    "llm_call": _llm_call,
    "tool_call": _tool_call,
    "spawn_subagent": _spawn_subagent,
    "wait_for_event": _wait_for_event,
}


def run_kind(kind: str, params: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    runner = CORE_KIND_RUNNERS.get(kind)
    if runner is None:
        return {"status": "error", "result": f"unsupported kind: {kind}"}
    return runner(params, **kwargs)
