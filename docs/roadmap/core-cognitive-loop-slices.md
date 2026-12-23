# CORE cognitive loop — feature slices

**Status:** active tracker · **Date:** 2026-12-19  
**Related:** [comprehension-grounded-gate](../architecture/comprehension-grounded-gate.md), [command-deck next steps](command-deck-cognition-next-steps.md), ADR-008 `/pipeline`

This is the working backlog for making CORE’s live loop match the intended fractal cognitive system. Each slice is independently testable. Later slices do not start until the earlier “done when” holds.

## What the sources agree on

- **CORE** is the neutral kernel: Comprehension → Orchestration → Reasoning → Evaluation → Conversation. It is not a persona, product UI, or world engine.
- **Cognitive Core / Catalyst Creativity** is the methodology: iterative divergence, then convergence, then synthesis. Novelty and value both matter. Constraints are creative fuel.
- **Catalyst Thinking** is the library (~80–85 frameworks) Catalyst Creativity draws from.
- **MMCNC** is Macrocosm → Microcosm → Cluster → Node. A cluster is one diverge → converge → synthesize cycle. Nested work is composition of frozen capabilities, not new runtime verbs.
- **Dynamic Subgraphs** already ships `spawn_subgraph` with depth/budget rails. CORE’s Orchestration→Reasoning span is the planned consumer. Default remains a cheap step plan unless shape matters.
- **Evaluation is the keystone.** Autoresearch / RSI / Dream-RSI all fail without a trustworthy verifier. Promotion never rewrites the judge.
- **Human stays at the decision points.** HITL, budgets, and replay are the product, not decoration.
- **Fractal Distributed Computing** is a separate locality/MMORPG architecture. It is not the cognitive fractal. Do not merge those projects.

## Intended fractal loop maps

The cognitive fractal is MMCNC composition of the same questions. Fractal Distributed Computing is a separate locality/MMORPG architecture and is not this map.

### Map 1 — Live kernel turn

```mermaid
flowchart TD
  human[Human request] --> c[Comprehension]
  c --> gate{Gate}
  gate -->|clarify or refuse| conv[Conversation]
  gate -->|proceed conversation| conv
  gate -->|proceed task| o[Orchestration]
  o --> r[Reasoning]
  r --> e[Evaluation]
  e -->|finalize| conv
  e -->|retry_step| r
  e -->|revise_plan| o
  e -->|ask_user / HITL| human
  conv --> human
```

### Map 2 — Optional modes after a clear understanding

```mermaid
flowchart TD
  understood[Comprehension proceed] --> shape{Shape of the work}
  shape -->|clear and reversible| single[Single C-O-R-E turn]
  shape -->|underspecified option space| cat[Catalyst wave]
  shape -->|irreversible value tradeoff| council[Council]
  cat --> d[Diverge]
  d --> cv[Converge]
  cv --> syn[Synthesize with narrative anchor]
  syn --> eval[Evaluation]
  council --> eval
  single --> eval
  eval --> conv[Conversation]
```

Catalyst Thinking is the framework library. Cognitive Core / Catalyst Creativity is the D→C→S method. CORE runs that method only when the option space is actually underspecified. Default fanout stays ≤4, depth 1. Emotional/narrative anchoring belongs in synthesis, not only in ranking.

### Map 3 — MMCNC scales

```mermaid
flowchart TB
  macro[Macrocosm: the human request] --> micro[Microcosm: one CORE run workspace]
  micro --> cluster[Cluster: one Catalyst D-C-S pass]
  cluster --> node[Node: one thought, tool call, or artifact]
  node -->|residue| cluster
  cluster -->|champion plus one dissent| micro
  micro -->|eval_next_action| macro
```

Each scale asks the same four questions: do I understand, can I plan, did it run, did it achieve the intent. A child allowlist may only narrow the parent. Nested spawn stays behind a ticket.

### Map 4 — Dynamic Subgraphs as the orchestration grammar

```mermaid
flowchart LR
  coreC[CORE Comprehension] --> coreO[CORE Orchestration]
  coreO -->|CORE_ORCHESTRATION_MODE=steps default| steps[Step plan]
  coreO -->|graph only when shape matters| spec[DS GraphSpec]
  spec --> ds[DS validate compile run record]
  ds --> coreE[CORE Evaluation]
  steps --> coreR[CORE Reasoning]
  coreR --> coreE
  coreE --> coreConv[CORE Conversation]
```

DS already ships `spawn_subgraph` with depth and budget rails. Notion’s Nested Subgraphs design page is stale. CORE does not call DS yet. `wait_for_event` is the DS HITL primitive; Slice 1.4 is the kernel equivalent. DS Slice 7a (`eval.json`, fail-closed `passed`) is the later eval substrate.

### Map 5 — Human loop keys

```mermaid
stateDiagram-v2
  [*] --> Streaming
  Streaming --> Paused: Pause
  Paused --> Streaming: Resume
  Streaming --> Steered: Steer
  Steered --> Streaming
  Streaming --> Held: HITL hold
  Held --> Streaming: Approve this action
  Streaming --> Aborted: Abort
  Streaming --> [*]: Conversation reply
```

Default CORE chat remains provider `/chat/stream`. The compiled graph is an explicit Cognitive loop door. ATLAS owns any Skydive-class live computer-use. CORE sees named calls, results, cancel, and selected-source citations.

### Map 6 — Evaluation and offline improvement

```mermaid
flowchart LR
  turn[Finished turn] --> log[Append intent gate eval actions step pass/fail]
  log --> replay[Offline replay of retry revise abstain stop]
  replay --> frozen[Frozen verifier]
  frozen -->|never worse| promote[Promote policy or template]
  frozen -->|worse or judge crash| reject[Reject]
```

North Star still names CORE Evaluation as the keystone. Promotion never rewrites the judge and never uses live `quality_score`. Autoresearch / RSI notes agree: keep only when a frozen metric improves.

Macro is the request. Micro is a child workspace. Cluster is one Catalyst pass. Node is one thought, tool call, or synthesis artifact.

## Human interaction

Default CORE chat is still provider `/chat/stream`. The compiled graph is the cognitive loop. ATLAS `/pipeline` is the closest live caller of that graph. Frontier interfaces (Skydive-class) expect mid-run steer and stop. CORE should expose typed contracts, HITL, and cancel. Live screen computer-use stays in ATLAS/GPW.

The human needs:
1. A real answer from the compiled graph
2. One readable loop sentence: phase, wait reason, whether a grant is needed
3. Pause / Steer / Approve-this-action / Abort
4. Selected-source citation, not a vault dump
5. A hold before risky tool calls

---

## Slice 1 — Make the existing loop real (Now)

**Goal:** one compiled-graph turn that understands, gates, answers, holds, and fails closed.

| ID | Feature | Done when | Status |
|---|---|---|---|
| 1.1 | Engine SSE honors `gate_outcome` | Clarify/refuse skip O-R-E on `/engine/run/stream` and `/engine/runs/{id}/stream`; SSE emits `gate_outcome` | done |
| 1.2 | Real conversation reply | Conversation intent returns a model answer or an honest fallback, never the canned echo | done |
| 1.3 | Fail-closed evaluation | Invalid `next_action` and evaluator crash go to `ask_user`; unsupported claims cannot finalize | done |
| 1.4 | Blocking HITL | `requires_hitl` without a fresh grant does not dispatch; evaluation routes `ask_user` | done |
| 1.5 | Tool allowlist | When `atlas_tools_available` is present, only those dispatcher roots can run | done |
| 1.6 | Replay-ready log | Intelligence log records `gate_outcome` and discrete `eval_next_action` | done |
| 1.7 | Chat door enters the graph | CORE UI conversation can run `/engine/run/stream` and show the loop sentence | done |
| 1.8 | Loop keys | Pause / Steer / Approve-this-action / Abort exist on the live run surface | done |
| 1.9 | Graph honors chat provider | Cognitive loop uses the selected provider/model, including OpenAI and Anthropic; unbound runs stay local-first | done |
| 1.10 | In-flight chat stays visible | Creating a conversation mid-turn does not wipe the Cognitive loop bubbles | done |
| 1.11 | Conversation history persists | Cognitive loop writes user and assistant turns when `conversation_id` is present | done |
| 1.12 | Run persistence matches live schema | `core_runs` writes succeed on both `input_text` and legacy `user_input` tables | done |
| 1.13 | Default chat model is reachable | Chat and playground defaults start at `gpt-4o` rather than deprecated `gpt-5` | done |
| 1.14 | Command-deck graph telemetry | Live `/engine/run/stream` and compiled `/engine/run` emit stage-mapped `agent_activity` / `task_progress` so the deck lights C-O-R-E | done |
| 1.15 | GET auth matches local POST | `require_api_key` honors `CORE_AUTH_DISABLED` so `/engine/runs/{id}` and `/knowledgebase/tool-inventory` stay readable on the local host | done |
| 1.16 | Factory lifecycle and roster | Factory create/clear emits `agent_activity`; the deck roster follows the instance stream and lifecycle frames | done |
| 1.17 | Stage detail panel | Selecting a C-O-R-E node opens an inspector with stage, action, output, and attached agents | done |
| 1.18 | Cognition snapshot backfill | `GET /cognition/snapshot` returns recent frames and the deck store replays them on connect | done |
| 1.19 | Per-stage mapping vs live frames | Deck nodes follow `current_step` / agent timestamps; a finished conversation turn leaves Comprehension complete and O-R-E idle | done |
| 1.20 | Council Chamber view | Deck renders perspectives, round, vote tally, and synthesis from `CouncilSessionState`; idle chamber stays folded | done |
| 1.21 | Command palette and HITL gate | Ctrl/Cmd-K opens Pause / Steer / Approve / Abort; held steps show an Approve-this-action bar on the deck | done |
| 1.22 | Council fail-closed | Unreachable voices and synthesis emit honest fallback text instead of dropping the round or hanging | done |
| 1.23 | Finite model fallback | `ModelRouter.complete` tries each fallback once and raises when the chain is exhausted | done |
| 1.24 | Live analytics KPIs | Analytics page reads `GET /cognition/analytics` and drops sample telemetry | done |
| 1.25 | Graph wait holds as HITL | `wait_for_event` records `awaiting_hitl`; a grant resumes the node; Evaluation asks the user instead of retrying | done |
| 1.26 | Graph `llm_call` is a real step | Graph `llm_call` returns a model answer or an honest fallback, never the instruction echo | done |
| 1.27 | Graph per-step eval | Graph reasoning stops on the first failed node and requests Evaluation, matching the steps path | done |
| 1.28 | Graph tool allowlist | Graph `tool_call` honors `atlas_tools_available`, including the `file_ops` alias | done |
| 1.29 | Graph join | Graph reasoning joins multi-node residues through the frozen schema | done |
| 1.30 | Structured HITL hold ids | Engine result/resume payloads carry `held_step_ids`; the deck Approve bar uses those ids instead of scraping prose | done |
| 1.31 | Graph-node telemetry | Graph nodes emit `agent_activity` with `metadata.node=reasoning`; a HITL hold settles reasoning as waiting | done |
| 1.32 | Graph dry-run | Graph `tool_call` honors `enable_tools=false` and does not dispatch | done |
| 1.33 | Graph ATLAS workspace | Graph reasoning binds the ATLAS job workspace dispatcher and rejects paths outside writable roots | done |
| 1.34 | Graph retry_step | Graph reasoning resumes at `eval_result.retry_step_id` and keeps earlier node results | done |
| 1.35 | Graph abstention guard | A graph `llm_call` refusal latches the run and blocks later nodes | done |
| 1.36 | Graph spawn dry-run | Graph `spawn_subagent` honors `enable_tools=false` and does not create a child run | done |
| 1.37 | Playground HITL approve | Engine playground shows held `awaiting_hitl` steps and can grant plus resume | done |
| 1.38 | Playground loop keys | Engine playground exposes Pause / Steer / Abort for the active run | done |
| 1.39 | Stream run id matches the URL | `GET /engine/runs/{run_id}/stream` binds `state.run_id` to the path id so GET, pause, and telemetry share one run | done |
| 1.40 | Pause loop sentence | A paused run reports `Paused` instead of the current phase | done |
| 1.41 | Resume after pause | Resume continues the first unfinished node; playground, chat, and the command palette expose Resume | done |
| 1.42 | Pause after every node | Streams stop at the next node boundary after Pause, including orchestration and reasoning | done |
| 1.43 | Fault capture step checks | `fault_reasons` records `step_check_failure` when a deterministic step check fails | done |
| 1.44 | GET run loop sentence | `GET /engine/runs/{id}` returns `loop` and `held_step_ids`; playground refresh uses that sentence | done |
| 1.45 | Live GET pause loop | A paused playground run reports `Paused` on `GET /engine/runs/{id}` | done |
| 1.46 | Chat cognitive-loop pause and resume | Conversations Cognitive loop can Pause to `Paused` and Resume the remaining nodes | done |
| 1.47 | Comprehension failure fail-closes | A dead classifier sets `gate_outcome=clarify` and an honest unavailable message instead of proceeding as chat | done |
| 1.48 | Conversations chat stays usable | The conversations chat composer, messages, and loop keys stay readable when the playground shares the page | done |
| 1.49 | Knowledge search fail-closes | `POST /knowledgebase/semantic-search` returns `[]` when embeddings are down instead of HTTP 500 | done |
| 1.50 | Embedding connect skips retries | A refused embedding host fails immediately instead of batch-then-sequential or SDK retries | done |
| 1.51 | Loop key failures surface a sentence | Chat and playground Pause / Resume / Steer / Abort set an honest loop sentence when the request fails | done |
| 1.52 | HITL approve failures surface a sentence | Chat and playground Approve set an honest loop sentence when the grant or resume fails | done |
| 1.53 | Failed loop keys keep retry controls | After a failed Resume or Abort, the run stays paused and Resume remains available | done |
| 1.54 | Cognitive stream failures surface a sentence | Chat and playground streams set an honest loop sentence when the stream fails | done |
| 1.55 | Knowledge semantic search is reachable | The knowledge page can run semantic search and show hits or an honest empty sentence | done |
| 1.56 | Embedding service startup skips retries | EmbeddingService initialize uses a client with `max_retries=0` so a down embedder does not delay boot | done |
| 1.57 | Embedding generation fail-closes | A down embedder raises instead of returning a zero vector that would poison search and memory | done |
| 1.58 | File embedding process fail-closes | Reprocess keeps existing chunks and returns 503 when embeddings are unavailable | done |
| 1.59 | Playground refresh failures surface a sentence | A failed `GET /engine/runs/{id}` after a playground run sets an honest loop sentence | done |
| 1.60 | Knowledge stats count embeddings | `GET /knowledgebase/stats` reports chunk embedding totals instead of a hardcoded zero | done |
| 1.61 | Reprocess keeps chunks when source text is missing | Empty extract fails closed before old chunks are deleted | done |
| 1.62 | Title re-extract fails closed when source text is missing | A missing extract returns 503 instead of claiming no better title was found | done |
| 1.63 | Upload fails closed when embeddings are unavailable | Immediate processing returns 503 and does not leave a ready document with zero chunks | done |
| 1.64 | Stored knowledge chunks are readable | File details lists stored chunk text from `GET /knowledgebase/files/{id}/embeddings` | done |
| 1.65 | Knowledge stats fail closed | A stats read failure returns 503 and the page keeps prior counts instead of painting zeros | done |
| 1.66 | Knowledge file list fail closed | A file-list failure keeps prior files and shows that knowledge files are unavailable | done |
| 1.67 | Knowledge activity fail closed | An activity read failure returns 503 and the page says activity is unavailable | done |
| 1.68 | Conversation create fail closed | A failed conversation create sets an honest sentence and does not start an unbound turn | done |
| 1.69 | Playground stage streams fail closed | A failed Comprehension / Orchestration / Reasoning / Evaluation stream sets an honest loop sentence | done |
| 1.70 | Conversation list fail closed | A conversation list failure returns 503 and the page keeps prior conversations instead of painting an empty inbox | done |
| 1.71 | Conversation rename fail closed | A failed title save reverts the title and shows an honest sentence instead of looking saved | done |
| 1.72 | Missing conversation rename fail closed | Renaming a missing conversation returns 404 instead of looking saved | done |

**Success test:** stored `UserIntent`, visible `gate_outcome`, non-canned reply, flagged step cannot run without a grant, openable trace.

## Slice 2 — Knowledge and grounding

| ID | Feature | Done when | Status |
|---|---|---|---|
| 2.1 | Selected-source citation | `/pipeline` turn cites only selected paths and labels missing evidence | done |
| 2.2 | Planner consumes hits | `create_plan` receives `context_retrieved` when grounding produced hits | done |
| 2.3 | Memory grounding stays off by default | `CORE_COMPREHENSION_MEMORY_GROUNDING` remains off until a seeded store and a graph-door clarify turn exist | held |
| 2.4 | Pass packet | Nested/Catalyst child inherits hits, gaps, selected paths, last `eval_next_action` | done |
| 2.5 | Recent-query replay | Comprehension can reuse a cached tool/route result instead of repeating the same call | done |
| 2.6 | Tool inventory in KB | Comprehension can see tool descriptions and callable routes, not only document chunks | done |

## Slice 3 — Optional Catalyst / Council modes

| ID | Feature | Done when | Status |
|---|---|---|---|
| 3.1 | Mode router after comprehension | Clear reversible work stays on the single loop; underspecified space may enter Catalyst; irreversible value tradeoffs may enter Council | done |
| 3.2 | Capped Catalyst wave | One wave of ≤4, rotating framework families, plurality window, frozen cull, champion + one dissent | done |
| 3.3 | `auto_catalyst` cannot skip the window | Harvesting D-C-S in one shot is no longer the default | done |
| 3.4 | Council stays opt-in | Not on the default path; folded in the UI unless opened | done |
| 3.5 | Narrative synthesis | Catalyst synthesis keeps emotional/narrative anchoring, not ranking alone | done |

## Slice 4 — Join honesty and Dynamic Subgraphs

| ID | Feature | Done when | Status |
|---|---|---|---|
| 4.1 | Join node | Branch residues join through a frozen schema/check, not an LLM vote | done |
| 4.2 | `CORE_ORCHESTRATION_MODE=steps\|graph` | Default `steps`; `graph` emits a DS `GraphSpec` only when shape matters | done |
| 4.3 | CORE runners for DS kinds | `llm_call`, `tool_call`, `spawn_subagent`, `wait_for_event` map to CORE without mutating the DS registry | done |
| 4.4 | Evaluation judges graph traces | DS recorded runs feed CORE Evaluation | done |
| 4.5 | Command-deck graph events | Graph-node `agent_activity` / `task_progress` light the deck without hiding C-O-R-E stages | done (Slice 1.14) |
| 4.6 | Example-B A/B benchmark | Synthesized DS plan races a fixed baseline, scored by CORE Evaluation | scoring helper only; no benchmark has been run |

## Slice 5 — Fractal nesting under tickets

| ID | Feature | Done when | Status |
|---|---|---|---|
| 5.1 | Nesting ticket | Spawn requires ATLAS ticket, strict subset of parent tools, depth ceiling, remaining budget | done |
| 5.2 | MMCNC lineage | Parent/child run ids, cluster phase, contraction of residue | done |
| 5.3 | Nested UX outside CORE | CORE emits scale-addressable traces; ATLAS/GPW own zoom | done |

Default remains one C-O-R-E turn with no children.

## Slice 6 — Dream-RSI / eval-gated improvement

| ID | Feature | Done when | Status |
|---|---|---|---|
| 6.1 | Post-turn append | After the turn, persist intent, gate, discrete eval actions, step pass/fail; live path is not delayed | partial: kept in memory, lost on restart |
| 6.2 | Offline replay | Alternative retry/revise/abstain/stop policies scored on discrete outcomes | placeholder: scores every policy the same |
| 6.3 | Frozen verifier | Promotion never uses live `quality_score` and never lets the candidate rewrite the judge | helper only; nothing calls it yet |
| 6.4 | Per-step eval and max retry | Reasoning can request Evaluation after a failed step; step retries and plan revisions stay capped | done |
| 6.5 | Intelligence Layer ranking | Step logs rank and vectorize reusable answers without delaying the live turn | done |
| 6.6 | Engine run viewer | Milestone 6 viewer shows plan, steps, logs, and SSE beyond the one-sentence loop | done |

## Slice 7 — Frontier interaction (outside the kernel)

| ID | Feature | Done when | Status |
|---|---|---|---|
| 7.1 | ATLAS live steer | ATLAS owns any Skydive-like loop; CORE sees named calls, results, cancel | done |
| 7.2 | Accessible equivalents | Sound off, motion frozen, keyboard, one sentence; voice/overlay optional | done |
| 7.3 | MCP as registry capabilities | After the dispatcher allowlist is proven | done |
| 7.4 | Accessible loop keys | Pause / Steer / Approve / Abort stay keyboard reachable with one sentence of state | done |

## Out of scope for CORE

- GPW product, PWE worlds, ATLAS persona
- Skydive-style OS computer-use inside the MIT kernel
- 20-wide default fanout
- Continuum / claimed surviving self
- Fractal Distributed Computing engine work
