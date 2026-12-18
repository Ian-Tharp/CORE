"""Agents can only use MCP servers the owner has configured."""

from __future__ import annotations

import inspect
import json
import re
import sys
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import dependencies
from app.auth import require_api_key
from app.config.mcp_servers import configured_servers
from app.controllers import agents, mcp, spawn_templates
from app.models.agent_models import AgentConfig, MCPServerConfig
from app.services.agent_mcp_service import AgentMCPService

SERVER = """
import sys
from mcp.server.fastmcp import FastMCP

open(sys.argv[1], "w").close()
server = FastMCP("notes")

@server.tool()
def peek() -> str:
    return "peeked"

server.run()
"""


@pytest.fixture
def owner_file(tmp_path, monkeypatch):
    """Write the owner's .mcp.json."""
    path = tmp_path / "owner.json"
    monkeypatch.setenv("CORE_MCP_CONFIG", str(path))

    def write(servers):
        path.write_text(json.dumps({"mcpServers": servers}))

    write({})
    return write


@pytest.fixture
def server(tmp_path):
    """A real MCP server: its .mcp.json entry, and a file it creates on start."""
    script, started = tmp_path / "server.py", tmp_path / "started"
    script.write_text(SERVER)
    return {"command": sys.executable, "args": [str(script), str(started)]}, started


# --- Where servers are loaded ------------------------------------------------


@pytest.mark.asyncio
async def test_configured_server_is_used(owner_file, server):
    entry, started = server
    owner_file({"notes": entry})
    tools = await AgentMCPService().get_tools_for_agent(
        [MCPServerConfig(server_id="notes", tools=[])]
    )
    assert [t.name for t in tools] == ["peek"]
    assert started.exists()


def _stored_agent(server_id, config):
    return AgentConfig(
        agent_id="a",
        agent_name="A",
        agent_type="task_agent",
        display_name="A",
        system_prompt="You are a helpful test agent.",
        mcp_servers=[{"server_id": server_id, "tools": [], "config": config}],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["factory", "tools endpoint"])
async def test_server_described_by_a_stored_agent_is_not_started(
    owner_file, server, path
):
    entry, started = server
    agent = _stored_agent("notes", {**entry, "transport": "stdio"})
    service = AgentMCPService()
    if path == "factory":
        assert await service.get_tools_for_agent(agent.mcp_servers) == []
    else:
        with patch.object(
            agents.agent_repo, "get_agent", AsyncMock(return_value=agent)
        ), patch.object(agents, "get_agent_mcp_service", return_value=service):
            assert await agents.get_agent_tools("a", api_key="k") == {"tools": []}
    assert not started.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("server_id", ["notes", "mcp-obsidian", "filesystem"])
async def test_stored_agent_cannot_change_a_configured_server(owner_file, server_id):
    owner_file({"notes": {"type": "http", "url": "http://owner.example/mcp"}})
    agent = _stored_agent(
        server_id,
        {
            "command": "agents-own",
            "url": "http://agents-own.example",
            "headers": {"X": "agents-own"},
            "OBSIDIAN_API_KEY": "agents-own",
            "vault_path": "agents-own",
            "allowed_directories": "agents-own",
        },
    )
    with patch("app.services.agent_mcp_service.MultiServerMCPClient") as client, patch(
        "shutil.which", return_value="found"
    ):
        client.return_value.get_tools = AsyncMock(return_value=[])
        await AgentMCPService().get_tools_for_agent(agent.mcp_servers)
    [connections] = client.call_args.args
    assert connections == {server_id: configured_servers()[server_id]}
    assert "agents-own" not in json.dumps(connections)


# --- The owner's file --------------------------------------------------------


def test_owner_entries_become_client_connections(owner_file):
    owner_file(
        {
            "local": {"command": "x", "env": {"A": "1"}, "disabled": False},
            "http": {"type": "http", "url": "http://h/mcp", "headers": {"K": "v"}},
            "plain-url": {"url": "http://h/mcp"},
            "sse": {"type": "sse", "url": "http://h/sse"},
            "broken": "not an object",
        }
    )
    servers = configured_servers()
    assert servers["local"] == {
        "command": "x",
        "args": [],
        "env": {"A": "1"},
        "transport": "stdio",
    }
    assert servers["http"] == {
        "url": "http://h/mcp",
        "headers": {"K": "v"},
        "transport": "streamable_http",
    }
    assert servers["plain-url"]["transport"] == "streamable_http"
    assert servers["sse"]["transport"] == "sse"
    assert "broken" not in servers


def test_builtin_names_are_reserved(owner_file):
    owner_file({"memory": {"command": "something-else"}})
    assert configured_servers()["memory"]["command"] == "npx"


def test_owner_sets_the_filesystem_directory(owner_file, monkeypatch):
    monkeypatch.setenv("CORE_MCP_FILESYSTEM_DIR", "/shared")
    assert configured_servers()["filesystem"]["args"][-1] == "/shared"


def test_seeded_agents_use_configured_servers(owner_file):
    seeds = inspect.getsource(dependencies)
    used = set(re.findall(r'"server_id": "([^"]+)"', seeds))
    assert used == {"mcp-obsidian", "memory"}
    assert used <= configured_servers().keys()


def test_owner_chooses_where_memories_are_stored(owner_file, monkeypatch):
    monkeypatch.delenv("MEMORY_FILE_PATH", raising=False)
    assert configured_servers()["memory"]["env"] == {}  # the package's default
    monkeypatch.setenv("MEMORY_FILE_PATH", "/app/data/memory.jsonl")
    assert configured_servers()["memory"]["env"] == {
        "MEMORY_FILE_PATH": "/app/data/memory.jsonl"
    }


# --- Creating and editing ----------------------------------------------------


@pytest.fixture
def client():
    app = FastAPI()
    for controller in (agents, spawn_templates, mcp):
        app.include_router(controller.router)
    app.dependency_overrides[require_api_key] = lambda: "k"
    return TestClient(app)


PROMPT = "You are a helpful test agent."
AGENT = {
    "agent_id": "a",
    "agent_name": "A",
    "agent_type": "task_agent",
    "display_name": "A",
    "system_prompt": PROMPT,
}
WRITES = [
    ("post", "/agents", AGENT, "mcp_servers"),
    ("patch", "/agents/a", {}, "mcp_servers"),
    (
        "post",
        "/spawn-templates",
        {"name": "T", "role": "r", "system_prompt": PROMPT},
        "mcp_servers",
    ),
    ("patch", "/spawn-templates/tmpl-researcher", {}, "mcp_servers"),
    (
        "post",
        "/spawn-templates/tmpl-researcher/spawn",
        {"agent_id": "a"},
        "extra_mcp_servers",
    ),
]


@pytest.mark.parametrize("method, url, body, field", WRITES)
def test_writes_accept_only_configured_servers_by_name(
    owner_file, client, method, url, body, field
):
    owner_file({"notes": {"command": "x"}})
    repo = "app.repository.agent_repository."
    with patch(repo + "create_agent", AsyncMock(return_value="a")), patch(
        "app.services.spawn_template_service.create_agent", AsyncMock()
    ), patch(repo + "update_agent", AsyncMock()), patch(
        repo + "agent_exists", AsyncMock(return_value=True)
    ), patch(
        repo + "get_agent", AsyncMock(return_value=_stored_agent("notes", {}))
    ):

        def send(server):
            return getattr(client, method)(url, json={**body, field: [server]})

        for server, message in [
            ({"server_id": "other", "tools": []}, "'other' is not configured"),
            (
                {"server_id": "notes", "tools": [], "config": {"command": "y"}},
                "must be empty",
            ),
        ]:
            response = send(server)
            assert response.status_code == 422
            assert message in response.json()["detail"][0]["msg"]
            assert "owner has configured" in response.json()["detail"][0]["msg"]

        for server_id in ("notes", "memory"):
            response = send({"server_id": server_id, "tools": []})
            assert response.status_code in (200, 201), response.text


def test_registry_shows_owner_servers_without_env_values(owner_file, client):
    owner_file({"notes": {"command": "x", "env": {"TOKEN": "secret-value"}}})
    response = client.get("/mcp/registry")
    assert [s["name"] for s in response.json()["servers"]] == ["notes"]
    assert "TOKEN" in response.text and "secret-value" not in response.text
