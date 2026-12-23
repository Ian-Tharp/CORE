# Side-effect tiers: confirm writes, latch on failed dependencies

**Status:** Implemented (default on) · **Date:** 2026-11-04 · approval flow added 2026-12-17
**Related:** [`abstention-guard.md`](abstention-guard.md) (refusal latch, claim verification),
[`comprehension-grounded-gate.md`](comprehension-grounded-gate.md) (capability registry),
[`../evaluation_spec.md`](../evaluation_spec.md).

## Problem

The capability registry classifies every capability as `none | read | network | write`, but
nothing read the class, and `PlanStep.requires_hitl` was only counted by the cost estimate. A plan
step that wrote a file ran exactly like one that read it.

The refusal latch stops the run when the agent declines, but a plain failure did not stop
anything that depended on it:

- A retry (`retry_step`) ran the retried step with no dependency check, so a write whose
  prerequisite had failed could run on the retry.
- An LLM step whose call errored (or came back empty) was reported as a *success* with the error
  text as its output, so its dependents, writes included, ran on an answer that never came.
- Steps caught in a dependency cycle all ran together in one wave.
- Steps skipped for a failed dependency were not recorded anywhere the response or the fault
  report could see.

## Part 1: confirm tier

Code: `backend/app/core/agents/action_guard.py` (`ActionGuard`), `side_effect_for_step` in
`backend/app/core/registry/builtin.py`, `ReasoningAgent._run_step`.

- **Classification.** Each step the dispatcher would run is resolved to its capability id
  (`capability_id_for_step`) and the registry's `side_effects`. Params can raise the class: a
  `database` call with a method other than GET is a `write`, except the three knowledge-base
  search endpoints. A step that maps to no registry entry counts as a `write` (fail closed).
- **What is held.** A `write` step, and any step the plan marked `requires_hitl`. Reads and network
  fetches run as before. LLM steps and dry runs are never held: they dispatch nothing. (An LLM
  step that *says* it wrote something is caught by the claim verifier instead.)
- **What holding means.** The step is not handed to the dispatcher. It comes back as a failed
  `StepResult` (`error="Awaiting confirmation: <capability id>"`, `dispatched_tool=None`), the
  step is marked `skipped`, and a `PendingConfirmation` (capability id, side effect, reason,
  target path/url/endpoint) goes into `COREState.pending_confirmations`. Its dependents wait too
  (`BlockedAction.kind="awaiting_confirmation"`). Independent steps keep running.
- **No retry or re-plan around it.** `evaluation_node` turns `retry_step`, `revise_plan` and
  `finalize` into `ask_user` while a confirmation is pending, and `route_from_evaluation` sends
  retry/revise to `conversation` as a second check. Retrying would only hold the step again;
  re-planning could route around the user.
- **Response.** "I need your go-ahead before changing anything", the held steps with their
  targets, the steps that waited on them, and which capability ids to approve.
- **How the user approves.** In the UI, on the approval card (see
  [Approving what was shown](#approving-what-was-shown)). API callers can use the same endpoint,
  or send the request again with approvals in `config`.
- **Plan reporting.** After grounding, `orchestration_node` sets `requires_hitl=True` on every
  write step (`mark_confirmation_steps`), so the plan and its cost estimate show the checkpoints.
  The guard holds write steps whether or not the flag is set.
- **Switch.** `CORE_CONFIRM_WRITES=0` turns the confirm tier off, including the
  `requires_hitl` holds (for ablation runs).

**Trust boundary.** Approvals come from the caller of the run API. Anyone who can start a run
(role `agent`) can approve writes, so a client must only send one after the user has said yes.

### Approving what was shown

A new run makes a new plan. Approving a capability for it would let the new plan write a different
file, or different content, from what the user saw. So approval is tied to the held action:

- **`action_id`.** Each `PendingConfirmation` carries a SHA-256 of the step's tool and full params
  (`action_guard.action_id`).
- **`POST /engine/runs/{run_id}/approve`** with `{"approved_actions": ["<action_id>", ...]}` starts
  a new run that *keeps the held run's plan and results*. There is no second comprehension or
  planning. Only the steps that waited are run; earlier steps are not repeated. The guard recomputes
  each `action_id` before dispatch and holds anything that does not match.
- **Waiting steps are not covered.** A write that depended on an approved write was not shown as
  held, so it is held in turn and gets its own card.
- **Once only.** `resumed_by` on the held run and `resumed_from` on the new one link the two. A
  second approval, an unfinished run, or an `action_id` that is not pending returns 409; an unknown
  run 404. Both runs are saved. `"*"` is not accepted.

| | Sends | Plan | What may run |
|---|---|---|---|
| Approve endpoint (the UI) | `approved_actions` | the one shown | exactly the shown actions |
| `config.approved_capabilities` only | capability ids or `"*"` | new | **anything** the new plan does with them |
| `config` with both lists | ids and `approved_actions` | new | the capabilities, limited to those exact actions |

Capability-only approval works as before. Once `approved_actions` is in `config` it can only narrow:
an empty list or `null` approves nothing.

**What clients receive.** Both streaming endpoints send `confirmation_required` just before their
last event (`complete` or `result`), and `POST /engine/run` returns `pending_confirmations`:

```json
{"event": "confirmation_required", "run_id": "...", "waiting_steps": ["Read it back"],
 "steps": [{"capability_id": "file_operations.write", "side_effect": "write", "reason": "write",
            "target": "config.yaml", "effect": "Write or create a file in the workspace, ...",
            "params": {"action": "write", "path": "config.yaml", "content": "..."},
            "step_name": "...", "description": "...", "action_id": "9f2c..."}]}
```

`effect` is registry text. `step_name`, `description`, `target` and `params` come from the model:
show them as plain text, in full.

**The card** (`approval-card.component.ts`, in the engine playground) shows all params, makes
control and bidirectional characters visible, and never approves by itself. Decline sends nothing:
the steps never ran. Chat (`/chat/stream`) and the per-step `/core/*` endpoints only produce text and
dispatch no tools, so they have nothing to hold.

### Graph mode and step grants

With `CORE_ORCHESTRATION_MODE=graph`, tool nodes go through the same guard. A held node ends the
graph pass, and the nodes after it wait. Approval carries on with the plan in a new run, as above.

`POST /engine/runs/{run_id}/hitl/grant` plus `/resume` is for something else: wait nodes
(`wait_for_event`) and other holds that dispatch nothing. A step grant never releases a write.

### Agents that use MCP tools

Code: `_guard_tool` in `services/agent_mcp_service.py`, the one place where agents get their tools.

Agents from the agent factory run in the background when someone mentions them, so there is nobody
to ask. Each MCP call goes through the same `ActionGuard`, and a call that would be held does not
run: the agent is told so, and the posted reply ends with a list of what did not run, whatever the
model wrote.

- **What is a write.** Every MCP tool, except the known read tools of the servers CORE configures
  itself (`_KNOWN_READ_TOOLS`). A server's own `readOnlyHint` counts only if the owner trusts it.
- **`CORE_MCP_TRUSTED_SERVERS`**: comma-separated server ids whose `readOnlyHint` is believed.
  Their other tools are still writes.
- **`CORE_MCP_WRITE_ALLOWLIST`**: comma-separated tools that may run without approval.
  `memory.create_entities` allows it for every agent, `agent_reasoning:memory.create_entities` for
  one agent, `agent_reasoning:*` allows that agent everything.
- `CORE_CONFIRM_WRITES=0` turns this off too.

Set these in `backend/.env` and restart. They are not fields of the agent record, because anyone who
can edit agents could then approve their own writes. The ids are those of the
[configured servers](agent-factory-mcp.md#configuring-mcp-servers-for-agents).

## Part 2: dependency latch

Code: `ReasoningAgent._execute_with_parallelism` / `_dependency_block`, `execute_plan`.

- **Rule.** A step runs only if every dependency that is in the plan has a *successful* result.
  Anything else (failed, refused, blocked, held, or no result at all) keeps it from running.
  Dependency ids that are not in the plan are ignored as before: planners emit placeholders like
  `"step_1_id"`, and grounding already cascade-drops dependents of steps it removes.
- **Retries are checked too.** `reasoning_node` passes the run's earlier results as
  `prior_results`; the retried step's dependencies are checked against them.
- **Retries resume dependents.** When the retried step succeeds, its transitive dependents whose
  last result was a dependency block are re-run (and checked again). Other failures are left to
  the evaluator. The node replaces the results and block records of every re-run step and keeps
  `step_results` in plan order.
- **Cycles do not run.** Steps in a dependency cycle are blocked, since none of them can have its
  prerequisite done first.
- **LLM errors fail the step.** `_execute_with_llm` raises on an API error or an empty answer, so
  the step fails and its dependents are blocked.
- **Recording.** Each block is a `BlockedAction` with `kind="dependency_failed"` (or
  `"awaiting_confirmation"`) and `cause_step_id`. The response lists them under "⚠️ Not run". The
  refusal notice lists only `kind="refusal"` blocks.

There is no switch: running a step without its prerequisite is never the intended behaviour.

## Evaluation layer

- `fault_reasons` does not count a held step, or a step waiting on one, as `step_failure`: holding
  a write is the guard working. Any other failure in the same run still counts.
- Fault reports add `pending_confirmations` to `metadata`; `blocked_actions` entries now carry
  `kind` and `cause_step_id`.

## Limits

- Classification is only as good as the registry. Unregistered capabilities are held as writes.
- `requires_hitl` comes from the planner LLM. A planner that sets it on every step holds every
  dispatchable step; the user can approve with `["*"]`.
- Approval lasts one run. Nothing remembers it across turns, so each request that writes needs
  its own approval. Streaming a stored run again drops the approval it was run with.
- The approval fixes the call, not the world: if the target file changed after the card was shown,
  the approved write still replaces it.
- Runs started by `GET /engine/runs/{run_id}/stream` (the UI) are kept in memory until approved. After
  a backend restart the approval returns 404 and the request has to be sent again.
- A write held in a mention reply cannot be approved from the chat: there is no stored run to
  resume. The owner allows the tool in configuration and mentions the agent again.
