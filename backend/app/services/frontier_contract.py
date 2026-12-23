"""ATLAS owns live OS loops. CORE only records named calls, results, cancel."""

from __future__ import annotations

from typing import Any, Dict, List


def record_named_calls(
    calls: List[Dict[str, Any]], *, cancelled: bool = False
) -> Dict[str, Any]:
    cleaned = []
    for item in calls:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        cleaned.append({"name": name, "result": item.get("result")})
    return {
        "owner": "atlas",
        "cancelled": bool(cancelled),
        "calls": cleaned,
    }
