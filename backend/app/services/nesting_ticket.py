"""ATLAS nesting ticket: spawn may only narrow tools, depth, and budget."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class NestingError(ValueError):
    """Raised when a nested spawn is not authorized."""


def authorize_spawn(
    *,
    ticket: Optional[str],
    parent_tools: List[str],
    child_tools: List[str],
    depth: int,
    remaining_budget: int,
    max_depth: int = 2,
) -> Dict[str, Any]:
    if not ticket or not str(ticket).strip():
        raise NestingError("ticket: nested spawn requires an ATLAS ticket")
    parent = set(parent_tools)
    child = set(child_tools)
    if not child.issubset(parent) or child == parent:
        raise NestingError(
            "subset: child tools must be a strict subset of parent tools"
        )
    if depth > max_depth:
        raise NestingError("depth: nested spawn exceeds the depth ceiling")
    if remaining_budget <= 0:
        raise NestingError("budget: nested spawn has no remaining budget")
    return {
        "allowed": True,
        "ticket": str(ticket).strip(),
        "child_tools": list(child_tools),
        "depth": depth,
        "remaining_budget": remaining_budget - 1,
    }
