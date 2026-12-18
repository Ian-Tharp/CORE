"""
MCP servers that CORE may start or connect to: the owner's list.

Three servers are built in. The owner adds others in ``.mcp.json`` or the file
named by ``CORE_MCP_CONFIG``. Agent records only pick servers from this list by
name; they cannot describe one.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

logger = logging.getLogger(__name__)

# Keys of an .mcp.json entry that are passed on to the MCP client.
_CONNECTION_KEYS = ("command", "args", "env", "cwd", "url", "headers")


def load_mcp_config() -> Dict[str, Any]:
    """
    Load MCP server configuration from .mcp.json.

    Searches:
    1. Path in CORE_MCP_CONFIG env var
    2. Project root (backend/..)
    3. Current working directory

    Returns an empty ``{"mcpServers": {}}`` dict when no file is found.
    """
    candidates = []

    env_path = os.getenv("CORE_MCP_CONFIG")
    if env_path:
        candidates.append(Path(env_path))

    # Standard project root (backend/app/config/mcp_servers.py → ../../../.mcp.json)
    candidates.append(Path(__file__).resolve().parents[3] / ".mcp.json")
    candidates.append(Path.cwd() / ".mcp.json")

    for path in candidates:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to parse MCP config at %s: %s", path, exc)

    return {"mcpServers": {}}


def _owner_env(*names: str) -> Dict[str, str]:
    """Settings for a server's own environment; blank ones are left out."""
    return {name: os.environ[name] for name in names if os.getenv(name)}


def _builtin_servers() -> Dict[str, Dict[str, Any]]:
    return {
        # Obsidian MCP server (stdio transport via uvx)
        "mcp-obsidian": {
            "command": "uvx",
            "args": ["mcp-obsidian"],
            "env": _owner_env("OBSIDIAN_API_KEY", "OBSIDIAN_VAULT_PATH"),
            "transport": "stdio",
        },
        # Memory MCP server (stdio transport)
        "memory": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-memory"],
            "env": _owner_env("MEMORY_FILE_PATH"),
            "transport": "stdio",
        },
        # Filesystem MCP server (stdio transport)
        "filesystem": {
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                os.getenv("CORE_MCP_FILESYSTEM_DIR")
                or "/mnt/c/Users/Owner/Desktop/Projects/CORE",
            ],
            "transport": "stdio",
        },
    }


def configured_servers() -> Dict[str, Dict[str, Any]]:
    """Every server CORE may use: {server_id: MultiServerMCPClient connection}."""
    config = load_mcp_config()
    entries = config.get("mcpServers") if isinstance(config, dict) else None
    servers = {}
    for server_id, entry in (entries if isinstance(entries, dict) else {}).items():
        if not isinstance(entry, dict):
            logger.warning("MCP server '%s' in the config file is not valid", server_id)
            continue
        connection = {k: entry[k] for k in _CONNECTION_KEYS if k in entry}
        transport = entry.get("transport") or entry.get("type")
        if not transport:
            transport = "stdio" if "command" in entry else "streamable_http"
        # .mcp.json files say "http" for what the client calls "streamable_http".
        connection["transport"] = (
            "streamable_http" if transport == "http" else transport
        )
        if connection["transport"] == "stdio":
            connection.setdefault("args", [])
        servers[server_id] = connection

    # Built-in names are reserved: an agent that asks for "memory" must get the
    # server whose tools CORE knows.
    builtin = _builtin_servers()
    for server_id in servers.keys() & builtin.keys():
        logger.warning(
            "MCP server '%s' is built in; the entry in the MCP config file is "
            "ignored. Give yours another name.",
            server_id,
        )
    return {**servers, **builtin}


def check_agent_servers(servers: Iterable[Any]) -> List[Any]:
    """Pydantic validator: agents may only pick configured servers by name."""
    servers = list(servers or [])
    if not servers:
        return servers
    known = configured_servers()
    for server in servers:
        if server.server_id not in known:
            raise ValueError(
                f"MCP server '{server.server_id}' is not configured. Agents can only "
                "use MCP servers the owner has configured in .mcp.json "
                "(CORE_MCP_CONFIG)."
            )
        if server.config:
            raise ValueError(
                f"'config' of MCP server '{server.server_id}' must be empty. Agents "
                "can only use MCP servers the owner has configured; connection "
                "settings belong in .mcp.json (CORE_MCP_CONFIG)."
            )
    return servers
