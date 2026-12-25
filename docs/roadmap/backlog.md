# CORE Backlog

Checked against the code on December 25, 2026. Work top to bottom. Each item says why it exists and when it is done.

Sizes: S is one short session, M is a few, L needs a design first.

## 1. Know if it works

- [ ] **Put the loop benchmark in the repo (S).** Phase 4 of the [comprehension gate design](../architecture/comprehension-grounded-gate.md) ("Measure") has not started, so nothing shows whether a change helps. In a first run of 24 tasks on a 4B model, the loop from PR #43 got 18 right and the model alone got 16, for about 9 times the tokens. That is too close to call.
  - **Done when:** one command compares the model alone with the full loop on at least 100 tasks with checkable answers, and reports correct answers, tokens and time.
- [ ] **Check answers with something other than the model (M).** Final evaluation asks the same model for its opinion. In the first run it approved 21 answers and 3 were wrong. `app/evaluation/step_checks.py` only checks that a step produced output of the right shape.
  - **Done when:** the evaluation node runs fixed checks where they apply (recompute arithmetic, validate a format, find a quote in its source), a failed check blocks `finalize`, and the benchmark shows fewer wrong approvals.
  - Running model-written code as a check is a separate decision. The project keeps a fixed set of capabilities on purpose.

## 2. Spend less on easy requests

- [ ] **Answer easy requests directly (S).** `app/services/mode_router.py` can choose the loop, Catalyst or Council, but not a single model call. Every easy question pays for the whole loop.
  - **Done when:** requests that need no tools and no plan get one call, and the benchmark shows no loss in correct answers.

## 3. What ATLAS needs

- [ ] **Accept memory from the caller (S).** `compose_pipeline_input` passes on the message, history, selected sources, persona and constraints. It drops every other context key, so a caller cannot send memory.
  - **Done when:** `context.memory` accepts a short list of facts, clipped like sources, marked as data and redacted from stored runs like sources.
- [ ] **Report steps that wait for approval (S).** `/engine/run` returns `pending_confirmations`. `/pipeline` does not, so its caller cannot tell that a write is waiting.
  - **Done when:** the `/pipeline` response lists the waiting steps, and they can be approved with `POST /engine/runs/{run_id}/approve`.
- [ ] **Stream progress on `/pipeline` (M).** `/engine/run/stream` exists, `/pipeline` has no streaming. Local models can take more than a minute.
  - **Done when:** a caller sees which stage is running before the answer arrives.
- [ ] **Return version and models from `/health` (S).** It returns status, service, timestamp and uptime. Which models are available is only in `/health/deep`.

## 4. Do more than text

- [ ] **Let a step use an earlier result as a tool parameter (M).** Steps that call the model see earlier results since PR #43. Tool parameters are still fixed when the plan is written.
  - **Done when:** a plan can search first, then read the file it found.
- [ ] **Import MCP tool lists into the registry (S).** Issue #18 has the full description.
- [ ] **Run MCP tools (M).** Depends on issue #18. The backend has no code that calls a tool on an MCP server.
  - **Done when:** a read-only tool from a trusted server runs in a plan, and a write waits for approval.

## 5. Learn from past runs

Start after section 1. Without a benchmark and real checks, the system would learn from its own opinion.

- [ ] **Replay stored runs (L).** `replay_policies` in `app/services/dream_rsi.py` is a placeholder that re-runs nothing and gives every known policy the same score. Its records live in memory and are lost on restart, but runs are already stored in the database.
  - **Done when:** replay reads stored runs, re-runs them and reports a real difference between two policies.
- [ ] **Use what past runs taught (L).** Memory grounding is built but off by default (`CORE_COMPREHENSION_MEMORY_GROUNDING`), and nothing in the loop writes to it.
  - **Done when:** the benchmark shows better results on tasks the system has not seen. Better results on repeated tasks only show recall.

## Upkeep

- [ ] Update the README, `CLAUDE.md` and endpoint list to describe CORE as a headless engine.
- [ ] Add a slim compose file with only the backend, PostgreSQL and a local model.
- [ ] Mark an MCP server as active only after contacting it (`mcp/mcp_registry_service.py`).

## Waiting for a decision

- **Scope (draft PR #7).** It proposes archiving everything outside the engine and a small conversations UI. Decide this before writing wrappers around Council and Catalyst.
- **Graph mode.** Steps in graph mode (`ds_runners.py`, off by default) do not see each other's results. Fix it only if Dynamic Subgraphs becomes the planner for CORE.

## Older UI notes

Kept from the previous version of this file. They depend on the scope decision.

- [ ] Build shared web components, so SCSS files stop repeating values.
- [ ] Show the right icon for each status in the left notification panel: completed (green or blue, circle), waiting for a person (dark orange, exclamation mark), pending (yellow, waiting icon), error (red).
