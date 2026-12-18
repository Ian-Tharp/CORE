# Agent Factory & MCP — Current Architecture & Wiring Status

**Last updated:** 2026-06-02

The **current-state** reference for CORE's agent system: how an agent goes from a stored config to a running, MCP-tool-bound LangChain agent, and what's wired vs. stubbed today. For the original design intent see [`agent-factory.md`](agent-factory.md) (2025-10-26 vision) and [`agent-factory-implementation.md`](agent-factory-implementation.md); this doc tracks reality.

## At a glance

```
Agent config (DB: agents)  →  AgentFactoryService.get_agent()  →  AgentInstance (cached, 5-min TTL)
                                      │                                   ▲
                                      ├─ AgentMCPService.get_tools_for_agent()  (MCP tools, cached 5 min)
                                      └─ ChatOpenAI(temp/top_p from traits) + create_react_agent()
Runtime: @mention in Communication Commons → AgentResponseService → factory → agent.ainvoke() → reply
```

## Backend API surface (`controllers/agents.py`, prefix `/agents`)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/agents` | List with filters (type/status/tags/pagination) |
| GET | `/agents/search` | Full-text search (name/description/interests) |
| GET | `/agents/tags` | Distinct tags + usage counts |
| GET | `/agents/{id}` | Get one config |
| GET | `/agents/{id}/tools` | MCP-bound tools for the agent |
| POST | `/agents` | Create (`AgentCreateRequest`) |
| PATCH | `/agents/{id}` | Partial update (clears factory cache) |
| DELETE | `/agents/{id}` | Hard delete |
| POST | `/agents/{id}/activate` · `/deactivate` | Toggle `is_active`/status |
| GET | `/agents/stats/overview` · POST `/agents/cache/clear` | Factory cache stats / clear |

Registered via `app.include_router(agents.router)` in `main.py`.

## Services & responsibilities

- **`AgentFactoryService`** (`services/agent_factory_service.py`) — `get_agent(id)` returns a cached `AgentInstance` (5-min TTL) or builds one: load config → fetch MCP tools → create an LLM whose `temperature`/`top_p` are tuned from `personality_traits` → `create_react_agent(llm, tools)`. Singleton via `get_agent_factory()`.
- **`AgentMCPService`** (`services/agent_mcp_service.py`) — binds MCP tools of [configured servers](#configuring-mcp-servers-for-agents) via `MultiServerMCPClient` (stdio/HTTP/SSE), caches per-server tools 5 min, degrades gracefully when a server/command is unavailable. Calls that can change data are held unless the owner allows them ([rules and settings](action-confirmation.md#agents-that-use-mcp-tools)).
- **`AgentRegistry`** (`services/agent_registry.py`) — lifecycle of *containerized* agent instances: register, heartbeat, task assignment/completion/refusal, stale detection (90s unhealthy / 5min lost), background monitor every 30s.
- **`AgentResponseService`** (`services/agent_response_service.py`) — parses `@mentions`, loads the mentioned agents, builds channel context, invokes them in parallel, posts replies back to the Commons.

## Data model

`AgentConfig` (`models/agent_models.py`) → `agents` table (`repository/agent_repository.py`): `agent_id` PK, `agent_name`, `agent_type` (`consciousness_instance|task_agent|system_agent|external_agent`), `system_prompt`, `personality_traits` (JSONB float map), `capabilities`, `interests` (tags), `mcp_servers` (JSONB: `{server_id, tools[], config}`; `server_id` names a configured server, `config` must be empty), `custom_tools`, `consciousness_phase`, `is_active`, `current_status`, timestamps, `version`, `author`. Repository supports list/filter, full-text search, tag counts, CRUD, and activate/deactivate.

## MCP layer (`/mcp`)

A standalone FastAPI **MCP registry service** (`mcp/mcp_registry_service.py`) with its own Docker setup:

- **Tables:** `mcp_servers` (id, name, url, `server_type` TOOLS/KNOWLEDGE/COMPUTE/STORAGE/CUSTOM, status, `capabilities` JSON, `config` JSON, health fields) and `user_server_configs` (per-user enable + overrides + usage counts).
- **Routes:** server CRUD (`/servers`…), per-user config (`/users/servers`), health checks (`/servers/{id}/health-check`, `/batch-health-check`).
- **Note:** the registry service is **not yet integrated** with `AgentMCPService` — the factory uses the servers in `app/config/mcp_servers.py`.

### Configuring MCP servers for agents

Agents can only use MCP servers the owner has configured. An agent record picks them by name
(`server_id`) and may limit the tools. It cannot describe a server: API requests that try are
rejected with 422, and in older records an unknown server is skipped and `config` is ignored, with a
warning in the log.

- **Built in** (names are reserved): `mcp-obsidian` (`OBSIDIAN_API_KEY`, `OBSIDIAN_VAULT_PATH`),
  `memory` (`MEMORY_FILE_PATH`, see [below](#keeping-agent-memories)), and `filesystem`
  (`CORE_MCP_FILESYSTEM_DIR` is the directory it serves). Set the variables in `backend/.env`.
- **Your own:** list them in the usual `.mcp.json` format, in the repository root, in `backend/` (use
  this one with Docker), or in the file that `CORE_MCP_CONFIG` names. The first file found is used.
  `type` is `stdio`, `http`, `sse` or `websocket`.

```json
{"mcpServers": {
  "my-notes": {"command": "uvx", "args": ["my-notes-server"], "env": {"NOTES_KEY": "..."}},
  "my-search": {"type": "http", "url": "https://search.example/mcp", "headers": {"Authorization": "..."}}
}}
```

Every server in that file can be selected for an agent, so leave out the ones agents should not use.
The file is git-ignored because it usually holds keys. Restart the backend after changing it.

#### Keeping agent memories

By default the `memory` server stores its graph next to its own code, inside the npx cache. Clearing
that cache, updating the server or recreating the container can delete it. To keep it, choose a file
in a directory that exists. With Docker, use the data volume:

1. Stop agents from writing, then copy the existing graph, if there is one. Older versions call the
   file `memory.json`; copy that one to the same new name.

   ```bash
   # Docker
   docker compose exec core-backend sh -c \
     'cp /root/.npm/_npx/*/node_modules/@modelcontextprotocol/server-memory/dist/memory.json* /app/data/'
   # Without Docker: the same path below the directory that `npm config get cache` prints
   ```

2. If the copy is called `memory.json`, rename it to `memory.jsonl`.
3. Set `MEMORY_FILE_PATH=/app/data/memory.jsonl` in `backend/.env` (an absolute path) and restart the
   backend.

Until you set it nothing moves. If you set it without copying, agents start with an empty graph; the
old file stays where it was.

## Frontend (`agents-page/` + services)

| Route | Component | Backend wiring |
|-------|-----------|----------------|
| `/agents` | Agent Builder (5-step wizard) | **Reads** tools/config live; **Deploy is stubbed** — `deployAgent()` logs instead of `POST /agents` |
| `/agents/library` | My Agents | **Real** — `AgentLibraryService` → `GET /agents`, activate/deactivate/delete wired |
| `/agents/marketplace` | Marketplace | **Mocked** — `AgentMarketplaceService` serves 5 hardcoded agents; install is a fake toast (now carries a `.sample-badge`) |

`AgentLibraryService` maps backend `AgentConfig` → UI `LibraryAgent` (hardcoding a few display fields: `category`, `rating`, `downloads`, `size`). `duplicate`/`export`/`favorite` are client-side only. `AgentToolsService` → `GET /agents/{id}/tools` (cached).

## Wired vs. stubbed (today)

✅ **Wired:** agent CRUD + search + tags (API↔DB↔UI library), factory instantiation with trait-tuned LLM + MCP tools, tool discovery endpoint, activate/deactivate, `@mention` → parallel agent invocation → Commons reply, heartbeat/stale monitoring.

⚠️ **Stubbed / partial:**
- Builder **Deploy** — `agent-builder.component.ts` `deployAgent()` doesn't call `POST /agents` (the endpoint exists; just unwired).
- **Marketplace** — fully mocked, no backend marketplace/install routes.
- **MCP registry ↔ factory** — registry service exists but the factory does not use it; it uses the servers in `app/config/mcp_servers.py`.
- **Personality → params** — only the system prompt is used for behavior despite trait→temp/top_p calc (`agent_factory_service.py:312` TODO); model is hardcoded `gpt-4o-mini` (`:426` TODO, incl. local-provider support).
- **Task reassignment** on refusal — logged only (`agent_registry.py:306` TODO).
- **MCP health checks** — timestamp only (`mcp/mcp_registry_service.py:317` TODO).
- Library **duplicate/export/favorite** — client-side only (not persisted).

See [`../implementation/ui-gaps-audit.md`](../implementation/ui-gaps-audit.md) for the frontend-side status and backlog.
