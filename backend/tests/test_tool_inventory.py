"""Slice 2.6: comprehension sees tool descriptions and callable routes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.agents.comprehension_agent import ComprehensionAgent
from app.services.tool_inventory import (
    CALLABLE_ROUTES,
    build_tool_inventory_context,
    list_tool_inventory,
)


def test_inventory_matches_query_to_capability_description():
    entries = list_tool_inventory("read a workspace file")
    ids = [item["id"] for item in entries if item["kind"] == "capability"]
    assert "file_operations.read" in ids
    read = next(item for item in entries if item["id"] == "file_operations.read")
    assert "Read the contents of a file" in read["description"]


def test_inventory_lists_callable_routes():
    routes = {
        item["id"]
        for item in list_tool_inventory("engine run")
        if item["kind"] == "route"
    }
    assert "POST /engine/run" in routes
    assert any(
        route["id"] == "POST /knowledgebase/semantic-search"
        for route in CALLABLE_ROUTES
    )


def test_inventory_context_includes_tools_and_routes():
    context = build_tool_inventory_context("search the knowledge base")
    assert context is not None
    assert "Tool inventory:" in context
    assert "file_operations.read" in context or "database.query" in context
    assert "POST /knowledgebase/semantic-search" in context


def test_comprehension_injects_inventory_when_kb_is_empty():
    agent = ComprehensionAgent()
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = (
        '{"type":"question","description":"ask","confidence":0.9,'
        '"requires_tools":false,"tools_needed":[],"ambiguities":[]}'
    )
    mock_client.chat.completions.create.return_value = mock_response

    with patch.object(agent, "check_knowledge_base", return_value=None), patch(
        "app.core.agents.comprehension_agent.get_openai_client_sync",
        return_value=mock_client,
    ):
        agent.analyze_intent("read main.py")

    system = mock_client.chat.completions.create.call_args[1]["messages"][0]["content"]
    assert "Tool inventory:" in system
    assert "file_operations.read" in system
    assert "POST /engine/run" in system
