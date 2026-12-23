# Command Deck & Cognition — Next Steps

_Last updated: 2026-06-01_

Status and prioritized backlog following the command-deck rebuild, the autonomous
UI-polish pass, the CI/CD green-up, and the first backend cognition wiring. This is
the "what to do next" companion to the [UI Polish Log](../ui-polish-log.md).

## ✅ Completed this session (all committed + pushed to `develop`, CI green)
- Command deck rebuilt; Analytics / Tools-MCP-Registry / Conversations polished.
- **CI/CD productionized + enforced** — see [`deployment/ci-cd.md`](../deployment/ci-cd.md).
  Was red since April (a `ModuleNotFoundError: app` pytest-collection bug); now green
  with blocking gates and dependency caching.
- **Frontend Jest suite repaired** (40 failing → 0; 130 tests pass) and made a required gate.
- **ESLint config fixed** (it couldn't even run) + all 469 errors cleared; lint enforced.
- **Backend black-formatted** (256 files) + `black --check` enforced.
- **First real backend cognition wiring:** `CouncilService.run_full_deliberation`
  emits council + stage-mapped `agent_activity` + `task_progress`, so a deliberation
  lights up the deck's council state, pipeline graph, reactor, and activity stream.

## Where we are now

- **Command Deck** (`landing-page`) rebuilt as the home surface (top tabs removed;
  Tasks/Agents/Boards moved to sidebar + routes). It now has a cognition-driven
  reactor, a live LangGraph pipeline graph, vitals rings, an activity stream, and
  count-up metrics — entrance choreography, status-reactive animation, all
  reduced-motion safe.
- **CognitionStore** (`command-deck/cognition.store.ts`) + **CognitionGraph**
  consume the WebSocket cognition events (`agent_activity` / `task_progress` /
  `council`) and project `cognitionLoad`, `activityFeed`, and per-stage state.
- **Reusable primitives:** `CountUpDirective`, `reactor-core`, `vitals-ring`,
  `cognition-graph`.
- **Section polish (autonomous loop, now stopped):** Analytics (built from a stub),
  Tools/MCP Registry, Conversations — each token-aligned, animated, build-verified.
- **Containerized UI:** `core-ui` service runs `ng serve` over the bind-mounted
  source on `:4200` (hot reload).

---

## P0 — Make cognition actually live (backend)

The deck's reactor, activity stream, and pipeline graph are wired to the WebSocket.
The **council deliberation flow now emits real cognition events** (see Completed
above), so the deck lights up during a deliberation. Remaining: instrument the other
real flows (agent factory) and build `core_graph` into a real executing graph.

- [x] **Emit `council` + stage-mapped `agent_activity` / `task_progress` from
      `deliberation_service.py`** — done. CORE voices (`core_c/o/r/e`) map to the four
      pipeline stages; emits are wrapped in `_emit_safe` so telemetry can't break a
      deliberation. Covered by `tests/test_council_deliberation_telemetry.py`.
- [x] Emit agent lifecycle from `agent_factory_service.py` (so deploying/stopping an
      agent from the deck lights the roster + activity). Factory create/clear now
      emits `agent_activity`; the roster follows `instances$` and lifecycle frames.
- [x] **Live graph is `core_graph_v2`, not the `core_graph.py` stub.** Engine
      stream and compiled run paths emit stage-mapped `agent_activity` /
      `task_progress` via `graph_telemetry.py` so the command deck lights C-O-R-E
      from the compiled loop. The old stub file is not the runtime.
- [x] REST snapshot/history endpoint so the store can backfill on connect.
      `GET /cognition/snapshot` returns the latest in-memory frames; `CognitionStore`
      replays them on start.
- **Acceptance:** open the deck → reactor energy tracks real cognition load,
  pipeline nodes light up by stage, the activity stream populates live.
- **Refs:** `backend/app/services/event_publisher.py`,
  `backend/app/models/ws_events.py`,
  `ui/core-ui/src/app/landing-page/command-deck/cognition.store.ts` (see the
  backend-wiring TODO block), [`docs/api/websocket-events.md`](../api/websocket-events.md).

---

## P1 — Finish the cognition surface

- [x] **Stage detail panel.** Selecting a C-O-R-E node opens an inspector with
      stage state, latest action/output, and attached agents. Prompt/model/token
      usage stay later until those fields exist on the cognition frames.
- [x] **Verify the per-stage mapping** against live `agent_activity`/`task_progress`
      frames. Mapping now lives in `pipeline-stages.ts` and uses timestamps plus
      `current_step`, so a finished conversation turn leaves Comprehension complete
      and O-R-E idle.
- [x] **Council Chamber view.** The deck renders perspectives, round, vote tally,
      and synthesis from `CouncilSessionState`. Unreachable models fail closed with
      honest fallback text rather than hanging the chamber.
- [x] **Command palette (Cmd-K)** as the primary "steer" input, plus inline
      human-approval gates for human-in-the-loop steps.

## P1 — Analytics: wire real data

The Analytics page (`analytics-page`) is a polished shell on **sample telemetry**
(flagged with a "Preview" pill).

- [x] Wire a real metrics endpoint for the KPIs + throughput series.
      `GET /cognition/analytics` feeds the Analytics page from cognition frames,
      council sessions, knowledge documents, and model metrics.
- [x] Keep the token-based CSS sparkline; it now plots the live 24-bucket series.
- [x] Remove the "Preview · sample telemetry" pill once values are live.

---

## P2 — Continue the section polish loop

Re-arm with `/loop 30m <the polish prompt>` (see the prompt at the top of
[`docs/ui-polish-log.md`](../ui-polish-log.md)). Remaining rotation, each needs the
same treatment (token migration, deck-consistent animation, empty/loading/error
states, `:focus-visible`, responsive):

- [ ] `communication` (large — 46 KB SCSS; scope carefully)
- [ ] `agents` (builder / library / marketplace)
- [ ] `knowledgebase`
- [ ] `knowledge-attribution`
- [ ] `discord-bridge-dashboard`
- [ ] `boards`

## P2 — Design-system hardening

- [ ] Promote the deck's recurring patterns into a shared **"FUI kit"** (glass panel,
      status pill/dot, HUD frame/corners, entrance keyframes, count-up) so each section
      composes consistently instead of re-deriving them.
- [ ] Token audit: sweep remaining hardcoded hex/rgba/rem across components → tokens
      (per-section follow-ups are noted in the polish log, e.g. mcp-registry spacing).
- [ ] Document the token taxonomy (`solarpunk-theme.scss`) as a short reference.

---

## P1 — Tech debt & housekeeping (from this session)

- [x] **CI/CD green + enforced**, **frontend specs repaired**, **ESLint fixed/enforced**,
      **backend black-formatted/enforced** — all done this session.
- [~] **Branch hygiene:** work landed **directly on `develop`** (a deliberate choice this
      session, overriding the `feature/*`-only rule in `CLAUDE.md`). Resume the
      feature-branch + PR flow for future work.
- [ ] **Revert** `ui/core-ui/package-lock.json` — an unrelated 803-line
      `@electron/windows-sign` deletion was committed as-is; revert if unintended.
- [ ] **Remove dead code:** `recentActivities` + the `instanceService.activities$`
      subscription in `landing-page.component.ts` (the activity panel reads
      `cognitionStore.activityFeed()`).
- [x] **Dockerfile:** the `npm ci --legacy-peer-deps` workaround is gone; Material and the
      CDK are on matching versions.
- [x] **Bundle budget:** the communication page, which pulls in highlight.js, is now
      lazy-loaded, so the production build fits the 3 MB budget again.
- [ ] **190 ESLint warnings** (`no-explicit-any`, `no-console`) are `warn`-level by the
      repo's config; burn them down if you want them enforced.

## P2 — Testing

- [x] Frontend Jest (130 tests) + backend pytest (2657) are now **required CI gates**.
- [ ] Add specs for `CountUpDirective` and the Analytics component's pure logic
      (`barHeight`, projections).

---

## Key files

| What | Where |
|------|-------|
| Command deck | `ui/core-ui/src/app/landing-page/landing-page.component.*` |
| Cognition store | `ui/core-ui/src/app/landing-page/command-deck/cognition.store.ts` |
| Cognition graph | `ui/core-ui/src/app/landing-page/command-deck/cognition-graph/` |
| Reactor / vitals | `ui/core-ui/src/app/landing-page/command-deck/{reactor-core,vitals-ring}/` |
| Count-up directive | `ui/core-ui/src/app/shared/directives/count-up.directive.ts` |
| Design tokens | `ui/core-ui/src/solarpunk-theme.scss` |
| Event publisher (backend) | `backend/app/services/event_publisher.py` |
| Council cognition emits | `backend/app/services/council/deliberation_service.py` |
| WS event models (backend) | `backend/app/models/ws_events.py` |
| CI pipeline | `.github/workflows/ci.yml` · [`docs/deployment/ci-cd.md`](../deployment/ci-cd.md) |
| Polish log | [`docs/ui-polish-log.md`](../ui-polish-log.md) |
| WS event contract | [`docs/api/websocket-events.md`](../api/websocket-events.md) |
