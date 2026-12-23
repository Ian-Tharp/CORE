"""Slice 7: ATLAS owns live steer; CORE records named calls; MCP stays registry-only."""

from __future__ import annotations

from app.core.registry.capability import CapabilityRegistry
from app.services.frontier_contract import record_named_calls
from app.services.mcp_capabilities import register_mcp_capabilities


def test_named_calls_and_cancel_are_recorded_without_os_control():
    recorded = record_named_calls(
        [
            {"name": "click_save", "result": "ok"},
            {"name": "cancel", "result": "cancelled"},
        ],
        cancelled=True,
    )
    assert recorded["cancelled"] is True
    assert recorded["calls"][0]["name"] == "click_save"
    assert recorded["owner"] == "atlas"


def test_mcp_tools_register_as_capabilities_after_allowlist():
    registry = CapabilityRegistry()
    register_mcp_capabilities(
        registry,
        server="notes",
        tools=[{"name": "search", "description": "Search notes"}],
        allowlist=["notes.search"],
    )
    entry = registry.get("notes.search")
    assert entry is not None
    assert entry.source == "mcp:notes"
    register_mcp_capabilities(
        registry,
        server="notes",
        tools=[{"name": "delete", "description": "Delete notes"}],
        allowlist=["notes.search"],
    )
    assert registry.get("notes.delete") is None
