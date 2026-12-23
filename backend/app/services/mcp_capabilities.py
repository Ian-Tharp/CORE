"""Register allowlisted MCP tools as capability-registry entries."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from app.core.registry.capability import CapabilityEntry, CapabilityRegistry


def register_mcp_capabilities(
    registry: CapabilityRegistry,
    *,
    server: str,
    tools: Iterable[Dict[str, Any]],
    allowlist: List[str],
) -> None:
    allowed = set(allowlist)
    for tool in tools:
        name = str(tool.get("name") or "").strip()
        if not name:
            continue
        capability_id = f"{server}.{name}"
        if capability_id not in allowed:
            continue
        if registry.get(capability_id) is not None:
            continue
        registry.register(
            CapabilityEntry(
                id=capability_id,
                name=name,
                description=str(tool.get("description") or name),
                source=f"mcp:{server}",
                side_effects="network",
            )
        )
