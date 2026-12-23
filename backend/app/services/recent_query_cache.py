"""Bounded in-process cache for identical recent tool and route calls."""

from __future__ import annotations

import copy
import json
import threading
import time
from typing import Any, Dict, Optional, Tuple


class RecentQueryCache:
    """TTL + size bounded cache keyed by route and canonical params."""

    def __init__(self, max_entries: int = 64, ttl_seconds: float = 30.0) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries: Dict[str, Tuple[float, Any]] = {}

    def get(self, route: str, payload: Dict[str, Any]) -> Optional[Any]:
        key = self._key(route, payload)
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            stored_at, value = item
            if now - stored_at > self.ttl_seconds:
                self._entries.pop(key, None)
                return None
            return copy.deepcopy(value)

    def put(self, route: str, payload: Dict[str, Any], value: Any) -> None:
        key = self._key(route, payload)
        with self._lock:
            if key not in self._entries and len(self._entries) >= self.max_entries:
                oldest = min(self._entries.items(), key=lambda item: item[1][0])[0]
                self._entries.pop(oldest, None)
            self._entries[key] = (time.monotonic(), copy.deepcopy(value))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    @staticmethod
    def _key(route: str, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, default=str)
        return f"{route}:{canonical}"


_PROCESS_CACHE = RecentQueryCache()


def get_recent_query_cache() -> RecentQueryCache:
    return _PROCESS_CACHE


def reset_recent_query_cache() -> None:
    _PROCESS_CACHE.clear()


def is_replayable_tool_call(tool_name: str, params: Dict[str, Any]) -> bool:
    """Only read-like calls may reuse a prior result."""
    action = str(params.get("action") or "").strip().lower()
    if tool_name == "file_operations":
        return action in {"", "read", "list", "search"}
    if tool_name in {"git", "web_research"}:
        return True
    if tool_name == "database":
        method = str(params.get("method") or "GET").upper()
        if action in {"insert", "update", "delete", "write", "create"}:
            return False
        return method == "GET" or action in {
            "query",
            "read",
            "search",
            "select",
            "",
        }
    return False
