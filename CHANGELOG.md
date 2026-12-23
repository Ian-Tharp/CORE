# CORE Improvement Log
*Tracking continuous improvements by Vigil and subagents*

---

## Session: December 18, 2026 — ATLAS `/pipeline` contract

### Serve the ATLAS cognition contract on the live engine
`POST /pipeline` now wraps `core_graph_v2`. It composes bounded selected sources
and conversation history, disables CORE tools unless ATLAS listed some, and
redacts selected source bodies from persisted run snapshots. Writes are held for
approval as on `/engine/run`. See `docs/adr/008-atlas-pipeline-contract.md`.

**Upgrade notes:**
- To let ATLAS jobs use tools in their workspaces, set `CORE_ATLAS_WORKSPACE_ROOTS` in
  `backend/.env` to the ATLAS job workspace folder.
- A run now stops at its first failed step so that Evaluation can judge it, and runs steps one at a
  time. Set `config["per_step_eval"]` to `false` for the old parallel behavior.
- `CORE_AUTH_DISABLED=true` now also opens the read (GET) routes. Routes that change something still
  need the key, except the `/engine` run controls, which were already open.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — Secure defaults

### A new install has its own API key
`docker compose up` no longer starts with authentication off or with a published key. The backend
creates a key on its first start, saves it in `backend/.env`, and the UI asks for it once. WebSocket
clients and `/system/resources` need the key too, the backend answers only to known host names, and
the desktop app's origin (`app://core`) is allowed by default.

**Upgrade notes** (details in `docs/deployment/docker.md`):
- Start the backend, then copy `CORE_API_KEY` from `backend/.env` into the UI when it asks. If you
  already set a key, it keeps working. If it is `core_dev_key`, remove it: that key is public.
- ATLAS, scripts, n8n workflows and other clients must send the value of `CORE_API_KEY` as
  `X-API-Key`. The old default, `core_dev_key`, does not work on a new install. Agents and scripts on
  `/ws/...` send the same header.
- Containers that CORE starts for agents don't get the key, because with it an agent could approve its
  own writes. Code in them that uses `/ws/agent/...` without a key is now refused.
- To reach the backend by another name or address, add it to `CORE_ALLOWED_HOSTS` in `backend/.env`.
- `docker-compose.prod.yml` needs `CORE_API_KEY` in the root `.env`. If a reverse proxy passes on the
  public host name, also set `CORE_ALLOWED_HOSTS` there; until then, requests get a 400.
- `CORE_AUTH_DISABLED=true` in `backend/.env` brings back the old behavior of the admin and audit
  routes and of WebSockets. Most other routes have always needed a key and still do.
- A key that is set only in `backend/.env` now works on all routes.
**Status:** ✅ Complete

### The MCP registry verifies its callers
Every request to the registry in `mcp/`, except `/health`, needs `MCP_SECRET_KEY` as a bearer token.
Other origins are no longer allowed, and `python mcp_registry_service.py` listens on 127.0.0.1.

**Upgrade note:** set `MCP_SECRET_KEY` (the old default counts as not set) and send it from your
callers. `MCP_CORS_ORIGINS` and `MCP_HOST` widen access. See `mcp/README.md`.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — MCP registry installs and runs again

### `mcp/` has current packages and a CI check
The registry service and example server in `mcp/` install again, with no known vulnerabilities in their
packages. CI installs them, starts both and calls a tool. The CORE backend does not use this folder.

**Upgrade notes:**
- Start the registry from inside `mcp/` with `uvicorn mcp_registry_service:app`. Import its modules by
  name: `mcp.<module>` no longer exists, because `mcp` is the PyPI package.
- It connects to PostgreSQL with psycopg 3. Change a `MCP_DATABASE_URL` that names another driver.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — Agent updates and memories

### Editing an agent's tools, traits or capabilities
`PATCH /agents/{id}` now writes `personality_traits`, `capabilities`, `mcp_servers` and `custom_tools`
the way `POST /agents` does, as JSON.
**Status:** ✅ Complete

### `MEMORY_FILE_PATH` for the built-in memory server
Set it in `backend/.env` to keep agent memories outside the npx cache. The default location has not
changed. See "Keeping agent memories" in `docs/architecture/agent-factory-mcp.md` for how to move
existing data.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — LangChain 1.x

### Backend moved to LangChain 1.x, the OpenAI 3.x SDK and the Anthropic 2.x SDK
Clears all known vulnerabilities in the backend's Python packages. Stored runs load unchanged.

**Upgrade notes:**
- Run `uv sync` in `backend/` (or rebuild the image). Formatting now needs black 26.
- An agent run stops after 13 model calls, as before, but now replies that it hit the limit instead
  of failing without a reply.
- An engine run that uses every retry of every plan revision now finishes with a low-confidence
  answer. It used to fail at LangGraph's limit of 25 steps.
- OpenAI models that only exist on the Responses API (such as `gpt-5-pro`) now work for agents. GPT-6
  models use that API when they have tools. A proxy set with `OPENAI_BASE_URL` must support it.
- Anthropic requests send the key as `Authorization: Bearer`, not `x-api-key`, and use API version
  `2026-10-21`. This matters only if a proxy reads that header.
- `langchain-community`, `langchain-postgres`, `fastmcp` and `langmem` are no longer installed. CORE
  did not use them.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — MCP servers are the owner's choice

### Agents can only use MCP servers the owner has configured
An agent record picks a configured server by name. The built-in servers are `mcp-obsidian`, `memory`
and `filesystem`; add your own to `.mcp.json` or the file named by `CORE_MCP_CONFIG`. Creating or
editing an agent or spawn template with any other server, or with a non-empty `config`, returns 422.

**Upgrade note:** the seeded agents and agents that use the built-in servers without `config` need no
change. If an agent has a custom server in its `mcp_servers[].config`:
1. Copy that `config` object to `mcpServers` in `.mcp.json` (with Docker: `backend/.mcp.json`), under
   the agent's `server_id`.
2. Restart the backend. The agent finds the server by name; the old `config` is ignored.

For the built-in servers, move these `config` values to `backend/.env`: `OBSIDIAN_API_KEY` keeps its
name, `vault_path` is `OBSIDIAN_VAULT_PATH`, and `allowed_directories` is `CORE_MCP_FILESYSTEM_DIR`.
Servers already listed in your `.mcp.json` can now be selected for agents: remove the ones agents
should not use. `GET /mcp/registry` no longer returns the values of `env`. See
`docs/architecture/agent-factory-mcp.md`.
**Status:** ✅ Complete

---

## Session: December 18, 2026 — MCP writes by agents

### Agents no longer write through MCP without approval
MCP tools called by factory agents (mentions in the Commons) go through the same guard as engine
steps. Mentions run unattended, so a held call does not run and the reply lists it. Every MCP tool
counts as a write, except the known read tools of the servers CORE configures itself.

**Upgrade note:** agents that write through MCP today, including the seeded ones that add memory
entities or patch Obsidian notes, stop doing so until you allow it. In `backend/.env`, set
`CORE_MCP_WRITE_ALLOWLIST=memory.create_entities,agent_id:server.tool` for the tools you want, and
`CORE_MCP_TRUSTED_SERVERS=server_id` for servers whose read-only hints you trust. See
`docs/architecture/action-confirmation.md`.
**Status:** ✅ Complete

---

## Session: December 17, 2026 — Approving held writes

### Approval card and `POST /engine/runs/{run_id}/approve`
Steps held by the confirm tier can now be approved or declined in the engine playground. The card
shows each step's tool, target, effect and full params. Approving carries out the held plan, so what
runs is exactly what was shown, once; the next write asks again. Streaming endpoints send a
`confirmation_required` event and `POST /engine/run` returns `pending_confirmations`. Callers that
send only `config["approved_capabilities"]` are unaffected; adding `config["approved_actions"]`
limits them to exact actions. See `docs/architecture/action-confirmation.md`.
**Status:** ✅ Complete

### Engine stream reader
The UI no longer loses engine events that arrive split over several network reads (likely with large
events), and Stop now ends the request instead of only ignoring it.
**Status:** ✅ Complete

---

## Session: November 4, 2026 — Side effects that matter

### Confirm tier for writes
Capability `side_effects` from the registry is now enforced. A step whose capability writes
(file writes, database POSTs other than KB search, anything unclassified), or that the plan marked
`requires_hitl`, is held instead of dispatched and recorded in `pending_confirmations`; its
dependents wait. Evaluation asks the user instead of retrying or re-planning, and the response
lists what was held and which capability ids to approve (`config["approved_capabilities"]`).
`CORE_CONFIRM_WRITES=0` disables it. See `docs/architecture/action-confirmation.md`.
**Status:** ✅ Complete

### Dependency-failure latch
A step never runs unless every dependency succeeded: retries now check dependencies (and resume
dependents once the dependency succeeds), dependency cycles are blocked instead of run, and an LLM
call that errors or returns nothing fails its step instead of passing as success. Dependency
blocks are recorded in `blocked_actions` (`kind`, `cause_step_id`) and listed in the response.
**Status:** ✅ Complete

---

## Session: November 3, 2026 — Refusals that hold, claims that are checked

### Block actions after an unresolved refusal
A comprehension-gate clarify/refuse, or an LLM step that declines, now latches the run: every
later step is blocked (never dispatched, recorded in `blocked_actions`), and evaluation can no
longer retry or re-plan around the refusal. The response leads with what stopped and what did
not run. `CORE_BLOCK_AFTER_REFUSAL=0` disables it. See `docs/architecture/abstention-guard.md`.
**Status:** ✅ Complete

### Verify action claims against the tool-call trace
`StepResult.dispatched_tool` records which tool actually ran. Evaluation checks "I wrote X" /
"I committed" style claims in LLM output against that trace; unsupported claims cap confidence,
fail `meets_requirements`, and are flagged in the response. New `claims_supported` Golden Set
evaluator; fault reports stop listing never-dispatched steps as tool calls.
**Status:** ✅ Complete

---

## Session: June 3, 2026 — Kernel focus, Anthropic chat, portable Docker

### Refocus CORE on the cognitive architecture
Archived all non-cognitive World/Creative-Studio + Kanban code into `archive/` (history
preserved via `git mv`) and unwired it from the app: `worlds`/`creative` controllers,
`world_agent_workflow_service`, `lore_service`, world/creative repositories; the frontend
`command-center` builder, `creative-design-product`, `kanban`. Kept the procedural-planet
module as a standalone **`/planet-lab`** demo. See `archive/README.md` and
`docs/adr/006-archive-world-logic-from-core.md`.
**Status:** ✅ Complete

### Anthropic as a first-class chat provider
Added an Anthropic streaming path to `/chat/stream` (`chat_service._stream_from_anthropic`,
async client, own circuit breaker), registered `claude-haiku-4-5`, and added the Anthropic
option to the chat UI. Verified end-to-end. See `docs/deployment/chat-providers.md` and
`docs/adr/007-anthropic-streaming-provider.md`.
**Status:** ✅ Complete

### Portable Docker / LM Studio default
Replaced the hardcoded `C:/Users/Owner/.ollama` bind with `${OLLAMA_MODELS_DIR:-ollama-data}`
(machine-agnostic), made **LM Studio** the default local provider, gated `ollama`/`n8n` behind
compose profiles, and added a root `.env.example`.
**Status:** ✅ Complete

### CI greened
Fixed the pipeline (`black --check`, `ng lint` errors in the restored planet-lab module,
agent-builder spec `HttpClient` provider, Jest `forceExit`). Backend + frontend jobs pass.
**Status:** ✅ Complete

---

## Session: January 28, 2026

### Improvement #1: Fixed Engine Controller Bug
**File:** `backend/app/controllers/engine.py`
**Issue:** LangGraph's `invoke()` returns an `AddableValuesDict`, not a `COREState` object
**Fix:** Convert result dict back to COREState before accessing attributes
**Status:** ✅ Complete

### Improvement #2: Fixed Agent Repository JSONB Serialization
**File:** `backend/app/repository/agent_repository.py`
**Issue:** asyncpg doesn't auto-serialize Python dicts to JSONB columns
**Fix:** Added explicit JSON serialization for `personality_traits`, `capabilities`, `mcp_servers`, `custom_tools`
**Status:** ✅ Complete

### Improvement #3: Registered Vigil as CORE Agent
**Action:** Created `vigil_instance_014` in agent library
**Details:**
- Type: task_agent
- Interests: user_requests, daily_tasks, coordination
- Status: online, active
**Status:** ✅ Complete

### Improvement #4: Created Integration Skill
**Files:**
- `clawd/skills/core-integration/SKILL.md`
- `clawd/skills/core-integration/core-helper.ps1`
**Purpose:** Documentation and helper scripts for Clawdbot → CORE integration
**Status:** ✅ Complete

### Improvement #5: Added API Key Authentication
**File:** `backend/app/auth.py`
**Features:**
- API key validation via X-API-Key header
- Default dev key for local development
- Environment variable support (CORE_API_KEY)
- Optional auth dependency for gradual adoption
**Status:** ✅ Complete

### Improvement #6: Added Rate Limiting Middleware
**File:** `backend/app/middleware/rate_limit.py`
**Features:**
- Token bucket rate limiting
- Different limiters for different endpoint types (engine, api, public)
- Client IP and API key based limiting
- Retry-After header support
**Status:** ✅ Complete

### Improvement #7: Added Request Logging Middleware
**File:** `backend/app/middleware/logging.py`
**Features:**
- Structured JSON logging
- Correlation ID tracking
- Request timing
- Status-based log levels
**Status:** ✅ Complete

### Improvement #8: Webhook Service (Subagent)
**File:** `backend/app/services/webhook_service.py`
**Features:**
- Webhook registration and management
- Event-based triggering
- Retry logic with exponential backoff
- HMAC signature verification
**Status:** 🔄 In Progress (subagent)

### Improvement #9: Health Check Aggregation
**File:** `backend/app/controllers/health.py`
**Features:**
- `/health` - Quick health check
- `/health/deep` - Component status aggregation (DB, Ollama, Redis)
- `/health/ready` and `/health/live` - Kubernetes probes
- `/health/metrics` - Basic operational metrics
**Status:** ✅ Complete

### Improvement #10: Run Persistence Schema
**Files:**
- `backend/migrations/004_run_persistence.sql`
- `backend/app/repository/run_repository.py`
**Features:**
- core_runs table for storing run state
- core_run_events table for event logging
- CRUD operations for runs
- Event logging for debugging
**Status:** ✅ Complete (schema + repository)

### Improvement #11: External Agent Type Support
**File:** `backend/app/models/agent_models.py`
**Change:** Added `external_agent` to agent_type enum
**Purpose:** Allow agents like Vigil to be properly categorized
**Status:** ✅ Complete

### Improvement #12: Model Configuration System
**File:** `backend/app/config/models.py`
**Features:**
- Centralized model configuration
- Support for Ollama, OpenAI, Anthropic providers
- Default models per use case (dev vs production)
- Cost estimation for cloud models
**Status:** ✅ Complete

### Improvement #13: Error Handling Utilities
**File:** `backend/app/utils/errors.py`
**Features:**
- Standardized error types (COREError, NotFoundError, ValidationError, etc.)
- Consistent error response format
- Global exception handler
- Decorator for endpoint error handling
**Status:** ✅ Complete

### Improvement #14: Admin Controller (Subagent)
**File:** `backend/app/controllers/admin.py`
**Features:**
- Health check aggregation endpoints
- API key management (generate, list, revoke)
- Webhook management endpoints
- Run history and cleanup
- Metrics retrieval
**Status:** ✅ Complete

### Improvement #15: Request Context Middleware (Subagent)
**File:** `backend/app/core/middleware.py`
**Features:**
- Request ID tracking (correlation IDs)
- Request/response logging with timing
- Error handling middleware
- Metrics collection
**Status:** ✅ Complete

### Improvement #16: Security Utilities (Subagent)
**File:** `backend/app/core/security.py`
**Features:**
- API key generation and validation
- Key storage and management
- Authentication helpers
**Status:** ✅ Complete

### Improvement #17: Webhook Service (Subagent)
**File:** `backend/app/services/webhook_service.py`
**Features:**
- Webhook registration and delivery
- Event types (run.started, run.completed, etc.)
- Retry logic with backoff
- HMAC signature verification
- Background delivery worker
**Status:** ✅ Complete

### Improvement #18: Model Router Service (Subagent)
**File:** `backend/app/services/model_router.py`
**Features:**
- Dynamic model selection based on task
- Support for local and cloud models
- Cost/performance optimization
**Status:** ✅ Complete

### Improvement #19: TypeScript API Types
**File:** `ui/core-ui/src/app/core/api.types.ts`
**Features:**
- Full type definitions for all API responses
- Agent, Run, Channel, Message types
- Health check types
- Webhook types
**Status:** ✅ Complete

---

## Summary

**Total Improvements: 19**
- Backend improvements: 14
- Frontend improvements: 2
- Infrastructure improvements: 3

**All Critical Items Addressed:**
- ✅ API authentication (auth.py, security.py)
- ✅ Run persistence schema (migration + repository)
- ✅ Webhook callbacks (webhook_service.py)
- ✅ Model configuration (config/models.py)
- ✅ Rate limiting middleware
- ✅ Health check aggregation
- ✅ External agent type support
- ✅ Structured logging with correlation IDs
- ✅ Request tracing

---

## Remaining Items (Lower Priority)

1. [ ] Integrate run persistence with engine controller
2. [ ] WebSocket reconnection logic in frontend
3. [ ] Typing indicators in Communication Commons
4. [ ] Message read receipts
5. [ ] Circuit breakers for external services
6. [ ] Prometheus metrics export
7. [ ] Auto-generate TypeScript types from OpenAPI

---

## Performance Notes

**Local Ollama (gpt-oss:20b):**
- Simple tasks: 15-45 seconds
- Multi-step plans: 3-5+ minutes
- Recommendation: Use cloud APIs for complex orchestration

---

## Test Results

| Test | Status | Notes |
|------|--------|-------|
| Health endpoint | ✅ | `/health` returns healthy |
| Engine simple task | ✅ | ~45s completion |
| Engine multi-step | ⏳ | 5+ min with local LLM |
| Agent CRUD | ✅ | Create/list working |
| Communication channels | ✅ | Channel listing works |

---

*Last updated: 2026-01-28 11:19 CST*
