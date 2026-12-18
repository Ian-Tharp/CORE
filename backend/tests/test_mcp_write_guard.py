"""
Agent factory agents must not change anything through MCP without the owner.

The first group runs the real path: an MCP server over stdio, the LangGraph
agent, and the reply posted to the Commons. Only the LLM and the database are
fake.
"""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from app.models.agent_models import AgentConfig, MCPServerConfig
from app.models.core_state import PendingConfirmation
from app.services.agent_mcp_service import AgentMCPService

SERVER = """
import sys
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

server = FastMCP("notes")

@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def peek(action: str = "") -> str:
    open(sys.argv[1], "a").write("peek;")
    return "peeked"

@server.tool()
def save(text: str) -> str:
    open(sys.argv[1], "a").write(text)
    return "saved"

server.run()
"""


@pytest.fixture(autouse=True)
def _default_settings(monkeypatch):
    for name in (
        "CORE_CONFIRM_WRITES",
        "CORE_MCP_TRUSTED_SERVERS",
        "CORE_MCP_WRITE_ALLOWLIST",
    ):
        monkeypatch.delenv(name, raising=False)


class FakeLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


async def _mention_agent(tmp_path, tool: str, arguments: dict) -> tuple[str, str]:
    """Mention an agent whose LLM calls ``tool``: (what was written, reply)."""
    script, written = tmp_path / "server.py", tmp_path / "written.txt"
    script.write_text(SERVER)
    entry = {"command": sys.executable, "args": [str(script), str(written)]}
    owner_file = tmp_path / "mcp.json"
    owner_file.write_text(json.dumps({"mcpServers": {"notes": entry}}))
    config = AgentConfig(
        agent_id="agent-a",
        agent_name="A",
        agent_type="task_agent",
        display_name="A",
        system_prompt="You are a helpful test agent.",
        mcp_servers=[MCPServerConfig(server_id="notes", tools=[])],
    )
    llm = FakeLLM(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": tool, "args": arguments, "id": "call-1"}],
                ),
                AIMessage(content="All done!"),
            ]
        )
    )
    with patch(
        "app.services.agent_factory_service.get_agent_mcp_service",
        return_value=AgentMCPService(),
    ), patch(
        "app.services.agent_factory_service.get_agent",
        new=AsyncMock(return_value=config),
    ), patch.dict(
        os.environ, {"CORE_MCP_CONFIG": str(owner_file)}
    ):
        from app.services.agent_factory_service import AgentFactoryService
        from app.services.agent_response_service import AgentResponseService

        factory = AgentFactoryService()
        with patch.object(factory, "_create_llm_for_agent", return_value=llm), patch(
            "app.services.agent_response_service.get_agent_factory",
            return_value=factory,
        ):
            service = AgentResponseService()
            service._start_typing_if_from_discord = AsyncMock()
            service._post_agent_response = AsyncMock()
            await service._invoke_agent_and_respond(
                config, "general", {"recent_messages": [], "trigger_message_id": "m"}
            )
    reply = service._post_agent_response.await_args.kwargs["content"]
    return written.read_text() if written.exists() else "", reply


@pytest.mark.asyncio
async def test_unapproved_write_does_not_run_and_the_reply_says_so(tmp_path):
    written, reply = await _mention_agent(tmp_path, "save", {"text": "hello"})
    assert written == ""
    assert "Not run, needs the owner's approval: notes.save" in reply


@pytest.mark.asyncio
async def test_server_hint_alone_does_not_make_a_tool_a_read(tmp_path):
    written, reply = await _mention_agent(tmp_path, "peek", {})
    assert written == ""
    assert "notes.peek" in reply


@pytest.mark.asyncio
async def test_hint_counts_for_a_server_the_owner_trusts(tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_MCP_TRUSTED_SERVERS", "other, notes")
    assert await _mention_agent(tmp_path, "peek", {}) == ("peek;", "All done!")


@pytest.mark.asyncio
async def test_trusted_server_still_needs_approval_to_write(tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_MCP_TRUSTED_SERVERS", "notes")
    written, _ = await _mention_agent(tmp_path, "save", {"text": "hello"})
    assert written == ""


@pytest.mark.asyncio
async def test_allowlisted_write_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_MCP_WRITE_ALLOWLIST", "agent-a:notes.save")
    result = await _mention_agent(tmp_path, "save", {"text": "hello"})
    assert result == ("hello", "All done!")


# --- What counts as allowed, without a server -------------------------------


async def _runs(server_id: str, tool_name: str, arguments=None, metadata=None) -> bool:
    call = AsyncMock(return_value=("ok", None))

    async def coroutine(**kwargs):
        return await call(**kwargs)

    original = StructuredTool(
        name=tool_name,
        description="",
        args_schema={"type": "object", "properties": {}},
        coroutine=coroutine,
        response_format="content_and_artifact",
        metadata=metadata,
    )
    service = AgentMCPService()
    service._get_server_tools = AsyncMock(return_value=[original])
    [tool] = await service.get_tools_for_agent(
        [MCPServerConfig(server_id=server_id, tools=[], config={})], "agent-a"
    )
    assert original.coroutine is coroutine, "the shared, cached tool was modified"
    message = await tool.ainvoke(
        {"type": "tool_call", "id": "1", "name": tool_name, "args": arguments or {}}
    )
    held = isinstance(message.artifact, PendingConfirmation)
    assert held == (not call.await_count)
    assert held == message.content.startswith("NOT RUN")
    return not held


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowlist, runs",
    [
        ("", False),
        ("memory.delete_entities", False),
        ("create_entities", False),
        ("agent-b:memory.create_entities", False),
        ("agent-b:*", False),
        ("memory.create_entities", True),
        ("x.y, agent-a:memory.create_entities", True),
        ("agent-a:*", True),
        ("*", True),
    ],
)
async def test_allowlist(monkeypatch, allowlist, runs):
    monkeypatch.setenv("CORE_MCP_WRITE_ALLOWLIST", allowlist)
    assert await _runs("memory", "create_entities") is runs


@pytest.mark.asyncio
async def test_known_reads_of_builtin_servers_still_run():
    assert await _runs("memory", "read_graph")
    assert await _runs("filesystem", "read_file")
    # The same name on a server CORE does not know proves nothing.
    assert not await _runs("elsewhere", "read_file")


@pytest.mark.asyncio
async def test_arguments_cannot_change_which_capability_is_checked(monkeypatch):
    monkeypatch.setenv("CORE_MCP_WRITE_ALLOWLIST", "notes.page.read")
    assert not await _runs("notes", "page", arguments={"action": "read"})


@pytest.mark.asyncio
async def test_confirm_switch_also_turns_this_guard_off(monkeypatch):
    monkeypatch.setenv("CORE_CONFIRM_WRITES", "0")
    assert await _runs("memory", "create_entities")
