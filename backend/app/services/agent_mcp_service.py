"""
Agent MCP Service

Bridges MCP servers with LangChain agents using langchain-mcp-adapters.

This service wraps MultiServerMCPClient to handle both stdio and HTTP transports,
loading MCP tools and making them available to LangGraph agents.

Architecture:
  - Uses MultiServerMCPClient for all transport types (stdio, HTTP, SSE)
  - Loads tools from configured MCP servers
  - Filters tools based on agent configuration
  - Caches tool conversions for performance

For junior developers:
  - MCP servers can run as subprocesses (stdio) or HTTP services
  - MultiServerMCPClient handles the connection details
  - We just configure server params and get tools back
  - Tools are LangChain-compatible and ready for create_react_agent

Performance considerations:
  - Tool conversion cached for 5 minutes
  - Client connections managed by MultiServerMCPClient
  - Selective tool binding (only load what agent needs)
"""

from __future__ import annotations

import logging
import os
from typing import List, Dict, Any, Optional, Set
from datetime import datetime, timedelta

from langchain_core.tools import BaseTool

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    _HAS_MCP_ADAPTERS = True
except ImportError:
    _HAS_MCP_ADAPTERS = False
    MultiServerMCPClient = None  # type: ignore

from app.core.agents.action_guard import ActionGuard, confirm_writes_enabled
from app.core.registry.capability import CapabilityEntry, CapabilityRegistry
from app.models.agent_models import MCPServerConfig
from app.models.core_state import PlanStep

logger = logging.getLogger(__name__)

# Tools of the servers CORE itself configures (_get_server_config) that only
# read. Everything else counts as a write; see _guard_tool.
_KNOWN_READ_TOOLS: Dict[str, Set[str]] = {
    "mcp-obsidian": {
        "obsidian_batch_get_file_contents",
        "obsidian_complex_search",
        "obsidian_get_file_contents",
        "obsidian_get_periodic_note",
        "obsidian_get_recent_changes",
        "obsidian_get_recent_periodic_notes",
        "obsidian_list_files_in_dir",
        "obsidian_list_files_in_vault",
        "obsidian_simple_search",
    },
    "memory": {"open_nodes", "read_graph", "search_nodes"},
    "filesystem": {
        "directory_tree",
        "get_file_info",
        "list_allowed_directories",
        "list_directory",
        "list_directory_with_sizes",
        "read_file",
        "read_media_file",
        "read_multiple_files",
        "read_text_file",
        "search_files",
    },
}


def _env_list(name: str) -> List[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def _allowed_writes(agent_id: str) -> Set[str]:
    """Capability ids ``agent_id`` may use without approval.

    ``CORE_MCP_WRITE_ALLOWLIST`` holds ``server.tool`` (every agent) and
    ``agent_id:server.tool`` (one agent) entries; ``*`` stands for every tool.
    It is an environment variable, not a field of the agent record, because
    anyone who can edit agents could otherwise approve their own writes.
    """
    allowed = set()
    for item in _env_list("CORE_MCP_WRITE_ALLOWLIST"):
        agent, colon, capability = item.rpartition(":")
        if not colon or agent == agent_id:
            allowed.add(capability)
    return allowed


def _only_reads(server_id: str, tool: BaseTool) -> bool:
    if tool.name in _KNOWN_READ_TOOLS.get(server_id, ()):
        return True
    # The server's own hint counts only if the owner vouches for the server.
    return (
        server_id in _env_list("CORE_MCP_TRUSTED_SERVERS")
        and (tool.metadata or {}).get("readOnlyHint") is True
    )


def _guard_tool(server_id: str, tool: BaseTool, agent_id: str) -> BaseTool:
    """Copy of ``tool`` that puts every call through the engine's ActionGuard.

    Agents run unattended (a mention starts them in the background), so there
    is nobody to ask: a held call does not run and the agent is told so. The
    PendingConfirmation travels as the tool message's artifact, for the reply.
    """
    capability_id = f"{server_id}.{tool.name}"
    registry = CapabilityRegistry()
    registry.register(
        CapabilityEntry(
            id=capability_id,
            name=tool.name,
            description=tool.description,
            side_effects="read" if _only_reads(server_id, tool) else "write",
            source=f"mcp:{server_id}",
        )
    )
    call = tool.coroutine  # type: ignore[attr-defined]

    async def guarded(**arguments: Any) -> Any:
        guard = ActionGuard(
            registry, _allowed_writes(agent_id), confirm=confirm_writes_enabled()
        )
        held = guard.check_confirmation(
            PlanStep(
                name=tool.name,
                description="",
                tool=capability_id,
                # Nested, so that no argument name can affect the capability id.
                params={"arguments": arguments},
            )
        )
        if held is None:
            return await call(**arguments)
        logger.warning("Held MCP call %s by agent %s", capability_id, agent_id)
        return (
            f"NOT RUN: {capability_id} can change data and needs the owner's "
            "approval, which is not available here. Nothing was changed. Do not "
            "retry it, and tell the user that it did not run.",
            held,
        )

    # The original is cached and shared between agents: copy, never modify.
    return tool.model_copy(update={"coroutine": guarded, "func": None})


class AgentMCPService:
    """
    Service for binding MCP tools to LangChain agents.

    Uses MultiServerMCPClient to connect to MCP servers with any transport:
      - stdio: Local subprocess (e.g., Python scripts, Node.js servers)
      - sse: Server-sent events (HTTP streaming)
      - http: Standard HTTP

    Example usage:
        service = AgentMCPService()

        # Get tools for an agent
        agent_mcp_configs = [
            MCPServerConfig(
                server_id="mcp-obsidian",
                tools=["search_nodes", "get_file_contents"],
                config={}
            )
        ]

        tools = await service.get_tools_for_agent(agent_mcp_configs)

        # Use with create_react_agent
        from langgraph.prebuilt import create_react_agent
        agent = create_react_agent(llm, tools)
    """

    def __init__(self):
        """Initialize the MCP service with empty cache."""

        if not _HAS_MCP_ADAPTERS:
            logger.warning(
                "langchain-mcp-adapters not installed. "
                "MCP tool binding will not work. "
                "Install with: uv add langchain-mcp-adapters"
            )

        # Cache structure: {server_id: {tool_name: BaseTool}}
        self._tool_cache: Dict[str, Dict[str, BaseTool]] = {}

        # Cache TTL (5 minutes)
        self._cache_ttl = timedelta(minutes=5)
        self._last_cache_update: Dict[str, datetime] = {}

        # MCP client instance (created on-demand)
        self._mcp_client: Optional[MultiServerMCPClient] = None

        logger.info("AgentMCPService initialized")

    async def get_tools_for_agent(
        self, mcp_configs: List[MCPServerConfig], agent_id: str = ""
    ) -> List[BaseTool]:
        """
        Get filtered LangChain tools for an agent.

        Every returned tool is guarded: calls that can change data are held
        unless the owner allowed them (see _guard_tool).

        Main method for Agent Factory to call. Takes agent's MCP server
        configurations and returns LangChain BaseTool objects.

        Args:
            mcp_configs: List of MCP server configurations from agent
            agent_id: The agent the tools are for, for its write allowlist

        Returns:
            List of LangChain BaseTool objects

        Example:
            configs = [
                MCPServerConfig(
                    server_id="mcp-obsidian",
                    tools=["search_nodes"],
                    config={}
                )
            ]

            tools = await service.get_tools_for_agent(configs)
        """

        if not _HAS_MCP_ADAPTERS:
            logger.warning("MCP adapters not available, returning empty tool list")
            return []

        all_tools: List[BaseTool] = []

        for mcp_config in mcp_configs:
            server_id = mcp_config.server_id
            allowed_tools = mcp_config.tools

            try:
                # Get all tools from this server (cached or fresh)
                server_tools = await self._get_server_tools(
                    server_id=server_id, config=mcp_config.config
                )

                # Filter to only allowed tools; if none specified, include all
                if not allowed_tools:
                    filtered_tools = server_tools
                else:
                    filtered_tools = [
                        tool for tool in server_tools if tool.name in allowed_tools
                    ]

                all_tools.extend(
                    _guard_tool(server_id, tool, agent_id) for tool in filtered_tools
                )

                logger.debug(
                    f"Added {len(filtered_tools)} tools from {server_id} "
                    f"(allowed: {allowed_tools})"
                )

            except Exception as e:
                logger.error(
                    f"Failed to get tools from {server_id}: {e}", exc_info=True
                )
                # Continue with other servers

        logger.info(
            f"Retrieved {len(all_tools)} total tools from "
            f"{len(mcp_configs)} MCP servers"
        )

        return all_tools

    async def _get_server_tools(
        self, server_id: str, config: Dict[str, Any]
    ) -> List[BaseTool]:
        """
        Get all tools from a specific MCP server.

        Uses cache if available and fresh, otherwise connects to server.

        Args:
            server_id: MCP server identifier
            config: Server-specific configuration

        Returns:
            List of all tools available from this server
        """

        # Check cache first
        if self._is_cache_valid(server_id):
            cached_tools = self._tool_cache[server_id]
            logger.debug(f"Using cached tools for {server_id}")
            return list(cached_tools.values())

        # Cache miss - connect to server
        logger.debug(f"Cache miss for {server_id}, connecting to MCP server...")

        try:
            # Get server configuration
            server_config = self._get_server_config(server_id, config)

            # Check if npx is available (required for stdio MCP servers)
            import shutil

            if server_config.get("transport") == "stdio" and not shutil.which(
                server_config.get("command", "npx")
            ):
                logger.warning(
                    f"Command '{server_config.get('command', 'npx')}' not found. "
                    f"MCP server {server_id} will not be available. "
                    f"Install Node.js in container to enable MCP tools."
                )
                # Cache empty result to avoid repeated checks
                self._tool_cache[server_id] = {}
                self._last_cache_update[server_id] = datetime.utcnow()
                return []

            # Create client with this server
            client = MultiServerMCPClient({server_id: server_config})

            # Get tools from client
            tools = await client.get_tools()

            # Update cache
            self._tool_cache[server_id] = {tool.name: tool for tool in tools}
            self._last_cache_update[server_id] = datetime.utcnow()

            logger.info(f"Discovered {len(tools)} tools from {server_id}")

            return tools

        except Exception as e:
            logger.error(f"Failed to connect to {server_id}: {e}", exc_info=True)
            # Return empty list instead of raising (graceful degradation)
            return []

    def _get_server_config(
        self, server_id: str, agent_config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get MultiServerMCPClient configuration for a server.

        Maps server_id to actual server configuration with transport details.

        Args:
            server_id: Server identifier (e.g., 'mcp-obsidian', 'memory')
            agent_config: Agent-provided configuration overrides

        Returns:
            Configuration dict for MultiServerMCPClient

        Configuration format:
            {
                "command": "python",           # For stdio
                "args": ["/path/to/server.py"],
                "transport": "stdio",
                # OR
                "url": "http://localhost:8100",  # For HTTP/SSE
                "transport": "sse"
            }
        """

        # Hardcoded configurations for common MCP servers
        # TODO: Load from MCP registry or config file

        server_configs = {
            # Obsidian MCP server (stdio transport via uvx)
            "mcp-obsidian": {
                "command": "uvx",
                "args": ["mcp-obsidian"],
                # Pass secrets/paths via environment only
                "env": {
                    # Read at runtime from process env; fallback to agent_config for overrides
                    "OBSIDIAN_API_KEY": agent_config.get("OBSIDIAN_API_KEY")
                    or __import__("os").getenv("OBSIDIAN_API_KEY", ""),
                    "OBSIDIAN_VAULT_PATH": agent_config.get("vault_path")
                    or __import__("os").getenv("OBSIDIAN_VAULT_PATH", ""),
                },
                "transport": "stdio",
            },
            # Memory MCP server (stdio transport)
            "memory": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-memory"],
                "transport": "stdio",
            },
            # Filesystem MCP server (stdio transport)
            "filesystem": {
                "command": "npx",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-filesystem",
                    agent_config.get(
                        "allowed_directories",
                        "/mnt/c/Users/Owner/Desktop/Projects/CORE",
                    ),
                ],
                "transport": "stdio",
            },
        }

        config = server_configs.get(server_id)

        if not config:
            # Fallback: try to construct from agent config
            logger.warning(f"Unknown server_id '{server_id}', using agent config")
            config = agent_config

        # Remove any empty env vars to avoid passing blank secrets
        if (
            isinstance(config, dict)
            and "env" in config
            and isinstance(config["env"], dict)
        ):
            config["env"] = {k: v for k, v in config["env"].items() if v}

        return config

    def _is_cache_valid(self, server_id: str) -> bool:
        """
        Check if cached tools for a server are still valid.

        Args:
            server_id: Server to check

        Returns:
            True if cache is valid, False if expired or missing
        """

        if server_id not in self._tool_cache:
            return False

        if server_id not in self._last_cache_update:
            return False

        age = datetime.utcnow() - self._last_cache_update[server_id]
        return age < self._cache_ttl

    def clear_cache(self, server_id: Optional[str] = None):
        """
        Clear tool cache for a specific server or all servers.

        Args:
            server_id: Server to clear, or None for all servers
        """

        if server_id:
            self._tool_cache.pop(server_id, None)
            self._last_cache_update.pop(server_id, None)
            logger.info(f"Cleared tool cache for {server_id}")
        else:
            self._tool_cache.clear()
            self._last_cache_update.clear()
            logger.info("Cleared all tool caches")

    async def list_available_servers(self) -> List[Dict[str, Any]]:
        """
        List all available MCP servers.

        Returns:
            List of server information dictionaries

        Example return:
            [
                {
                    "server_id": "mcp-obsidian",
                    "name": "Obsidian Vault",
                    "description": "Access Obsidian knowledge base",
                    "transport": "stdio"
                },
                ...
            ]
        """

        # TODO: Query actual MCP registry
        # For now return common servers

        common_servers = [
            {
                "server_id": "mcp-obsidian",
                "name": "Obsidian Vault",
                "description": "Access to Digital Brain Obsidian vault",
                "transport": "stdio",
                "available_tools": [
                    "obsidian_search_nodes",
                    "obsidian_get_file_contents",
                    "obsidian_patch_content",
                    "obsidian_list_files_in_vault",
                    "obsidian_simple_search",
                ],
            },
            {
                "server_id": "memory",
                "name": "Memory Graph",
                "description": "Knowledge graph for storing observations",
                "transport": "stdio",
                "available_tools": [
                    "read_graph",
                    "search_nodes",
                    "create_entities",
                    "create_relations",
                    "add_observations",
                ],
            },
            {
                "server_id": "filesystem",
                "name": "Filesystem",
                "description": "Read and write files",
                "transport": "stdio",
                "available_tools": ["read_file", "write_file", "list_directory"],
            },
        ]

        logger.debug(f"Listed {len(common_servers)} available servers")

        return common_servers


# =============================================================================
# SINGLETON INSTANCE
# =============================================================================

_agent_mcp_service: Optional[AgentMCPService] = None


def get_agent_mcp_service() -> AgentMCPService:
    """
    Get the singleton AgentMCPService instance.

    Returns:
        The singleton AgentMCPService instance
    """

    global _agent_mcp_service

    if _agent_mcp_service is None:
        _agent_mcp_service = AgentMCPService()
        logger.info("Created singleton AgentMCPService instance")

    return _agent_mcp_service
