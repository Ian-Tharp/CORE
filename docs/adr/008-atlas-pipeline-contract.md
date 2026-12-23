# ADR-008: ATLAS `/pipeline` cognition contract

**Status:** Implemented
**Date:** 2026-12-18
**Author:** Ian + Cursor

## Context

ATLAS calls CORE for cognition with `POST /pipeline` and a request shaped as
`{message, context, tools_available, constraints, conversation_id, user_id, config}`.
The live CORE checkout exposed `POST /engine/run` with `{input, config, ...}` and
returned `{run_id, status, message}`. `POST /core` is a playground stub, not the
live graph.

CORE persists and logs run input, and `enable_tools` defaults to true. ATLAS
front-door investigations send only explicitly selected Digital Brain sources
and an empty tool list. A URL swap alone would drop context, enable unapproved
tools, and store private note text in the run log.

## Decision

CORE now serves `POST /pipeline` as a wrapper around the live engine graph:

- Compose bounded input from the user message, conversation history, selected
  `digital_brain_sources`, bounded persona fields, and explicit constraints.
- Ignore other context keys so unselected vault material is not included.
- Set `enable_tools` from whether `tools_available` is non-empty. With an empty
  list no tool runs, but steps that need no tool still get a real model answer.
- Hold writes for approval exactly like `/engine/run` (see
  [action confirmation](../architecture/action-confirmation.md)). Listing a tool
  allows it; it does not approve its writes.
- Work in an ATLAS job workspace only if its path is inside
  `CORE_ATLAS_WORKSPACE_ROOTS`, which the owner of CORE sets. The roots in the
  request come from the caller, so they are not enough on their own.
- Persist and webhook a redacted snapshot: original user message plus source
  paths, without selected source bodies.
- Return the ATLAS response shape: `result`, `confidence`, `next_action`,
  intent fields, steps, and execution history.

ATLAS prefers `/pipeline` and falls back to `/engine/run` with the same
composition and tool gate when `/pipeline` is absent. Contract detection treats
either advertised route as compatible.

## Consequences

**Positive:** ATLAS can complete a cognitive turn against current CORE without
dumping unselected vault text or enabling CORE tools by default.

**Notes:** `/engine/run` fallback still sends composed selected-source excerpts
as `input`, because older CORE has no redacting pipeline wrapper. Prefer the
CORE `/pipeline` route when both services are updated together.

**Setup:** to let ATLAS jobs use tools in their workspaces, set
`CORE_ATLAS_WORKSPACE_ROOTS` in `backend/.env` to the ATLAS job workspace folder.
Separate several folders with `;` on Windows and `:` elsewhere. Without it, those
runs continue with tools off and a warning.
