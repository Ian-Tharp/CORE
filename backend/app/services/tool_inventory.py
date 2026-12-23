"""Retrievable tool descriptions and callable CORE routes for comprehension."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from app.core.registry.builtin import _BUILTIN, build_registry_from_dispatcher
from app.core.registry.capability import CapabilityRegistry, _tokens

CALLABLE_ROUTES: List[Dict[str, str]] = [
    {
        "id": "POST /engine/run",
        "kind": "route",
        "description": "Run the CORE cognitive graph for one turn",
    },
    {
        "id": "POST /engine/run/stream",
        "kind": "route",
        "description": "Stream CORE graph progress as server-sent events",
    },
    {
        "id": "POST /pipeline",
        "kind": "route",
        "description": "ATLAS cognition contract over the CORE graph",
    },
    {
        "id": "POST /knowledgebase/semantic-search",
        "kind": "route",
        "description": "Search knowledge-base documents by semantic similarity",
    },
    {
        "id": "GET /knowledgebase/tool-inventory",
        "kind": "route",
        "description": "List tool descriptions and callable CORE routes",
    },
    {
        "id": "GET /conversations/",
        "kind": "route",
        "description": "List persisted conversation threads",
    },
    {
        "id": "POST /chat/stream",
        "kind": "route",
        "description": "Default provider chat stream, separate from the cognitive loop",
    },
    {
        "id": "GET /memory/knowledge/search",
        "kind": "route",
        "description": "Search the three-tier memory store",
    },
]


def default_registry() -> CapabilityRegistry:
    return build_registry_from_dispatcher(
        SimpleNamespace(available_tools=list(_BUILTIN))
    )


def list_tool_inventory(
    query: str = "",
    registry: Optional[CapabilityRegistry] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """Return matching capabilities and callable routes for a query."""
    registry = registry or default_registry()
    query = (query or "").strip()
    items: List[Dict[str, Any]] = []
    capabilities = registry.search(query, k=limit) if query else registry.all()
    if query and not capabilities:
        capabilities = registry.all()[:limit]
    for entry in capabilities:
        items.append(
            {
                "id": entry.id,
                "kind": "capability",
                "name": entry.name,
                "description": entry.description,
                "side_effects": entry.side_effects,
            }
        )
    query_tokens = _tokens(query) if query else set()
    for route in CALLABLE_ROUTES:
        haystack = _tokens(f"{route['id']} {route['description']}")
        if not query or (query_tokens & haystack) or "route" in query_tokens:
            items.append(
                {
                    "id": route["id"],
                    "kind": "route",
                    "description": route["description"],
                }
            )
    if query and not any(item["kind"] == "route" for item in items):
        items.extend(
            {
                "id": route["id"],
                "kind": "route",
                "description": route["description"],
            }
            for route in CALLABLE_ROUTES
        )
    return items


def build_tool_inventory_context(
    query: str,
    registry: Optional[CapabilityRegistry] = None,
) -> Optional[str]:
    """Format inventory hits for the comprehension prompt."""
    items = list_tool_inventory(query, registry=registry)
    if not items:
        return None
    lines = ["Tool inventory:"]
    for item in items:
        lines.append(f"- [{item['kind']}] {item['id']}: {item['description']}")
    return "\n".join(lines)
