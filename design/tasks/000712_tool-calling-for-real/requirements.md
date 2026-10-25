# Requirements: Real Tool Calling in the Chat Path

## Problem

Kingdon's M2 playtesting (2026-10-25, main @ af38e089) found that with a live model loaded, the model
truthfully reports it has **no tools** — while the UI shows a Tool activity panel whose copy claims tool
execution is "not connected in this build". The truth at HEAD is in between:

- `apps/host/src/app/ContextPanel.tsx` hardcodes: *"Tool execution is not connected in this build.
  Recorded proposals and approvals are examples."* — no longer accurate.
- `apps/host/server/inference.mjs` `proxyCompletion()` POSTs `/chat/completions` with **no `tools` array**,
  so the chat template's `# Tools` block is only injected when the serve-side MCP loop is opted in
  (`"strata_mcp": true`) **and** the engine has MCP servers configured. In the default setup both are false,
  so the model is honest about an empty inventory while the UI copy says something else.
- The UI's "skills" are trigger-word text appends to the system prompt (`skillsUsed` → *"Instructions sent: …"*),
  not function-calling schemas — a conflation worth naming.

The serve side already has a tested MCP client and execution loop (`serve/mcp.py`, `serve/mcp_fake_server.py`,
`serve/test_mcp.py`, `run_with_mcp` in `serve/server.py`). The gap is the host layer: truthful UI copy and
inventory, a forwarded tools contract, and a real proposal → approval → execution → result loop.

## User stories

1. **Truthful inventory (Phase 1).** As a chat user, when my model is loaded I can see which MCP servers and
   tools it actually has (if any), whether this conversation has them on, and the panel never claims tools are
   wired when they are not. Asked "what tools do you have", the model answers from its real inventory.
2. **Real loop (Phase 2).** As a chat user who turned tools on, when the model wants to call a tool I can
   approve or deny the specific call before it runs, see the result on the card, and the model continues with
   that result. The demo proposals retire into clearly-labeled examples.
3. **Honest demo.** As a user without a model, the demo chat's sample proposals stay visibly labeled as
   examples and never read as live activity.

## Acceptance criteria

Phase 1 — truthful inventory:

- **AC1** — With MCP servers configured on the engine and Tools enabled for the chat, the model asked
  *"What tools do you have?"* answers from the real inventory (e.g. the in-repo fake server's echo/add).
- **AC2** — With no MCP servers configured, the model says it has no tools and the UI says the model has no
  connected tools; nothing in the UI implies capability that is not there.
- **AC3** — `ContextPanel.tsx` no longer hardcodes "Tool execution is not connected in this build."; its copy
  is state-aware (see design D5) and demo proposals stay labeled as examples.
- **AC4** — The Tool activity panel lists the connected servers (name, state, tool count) for the loaded
  native model and says whether Tools are on or off for this conversation.
- **AC5** — Naming de-conflation: "skills" always means instruction text ("Instructions sent: …"); the word
  "tools" is used only for function-calling/MCP tools in the composer and panel copy.
- **AC6** — Byte-identical default: a chat with Tools off, and the entire no-MCP-servers path, sends the same
  requests and renders the same cards as today (CONTRIBUTING: default path unchanged).

Phase 2 — the execution loop:

- **AC7** — With the Ask policy on, the model's tool call renders as a real proposal card (existing
  Approve/Deny pattern) and **nothing executes before approval**.
- **AC8** — Approve → the tool runs through the engine's MCP hub, the result appears on the card, and the
  model continues with the result in context. Deny → the model is told the call was denied and continues.
- **AC9** — With the Auto policy (default), behavior matches today: `"strata_mcp": true`, server-side
  auto-run, `native-tool` frames rendered as connected-tool cards.
- **AC10** — The loop round-trips in automated tests against the in-repo fake server (echo / add) and in the
  M2 end-to-end playtest: truthful inventory answer + a scripted echo or add call through the host UI.
  **PASSED (Kingdon, M2, 2026-10-25):** with tools on, Qwen3.6-35B-A3B recognizes them, emits `tool_calls`,
  runs `fake__add`, and finishes with the correct answer — via proposal approval AND via auto-bypass.
- **AC11** — UX composition (Kingdon's guidance + CoS amendment, before landing): the Tools button is a
  symmetric instant toggle (on/off, no modal in either direction); the permission policy is not a stored
  preference — it derives at request time from the existing upstream Mode selector: **Bypass → auto**
  (byte-identical to the pre-task enable), **Manual and Plan → ask** (proposals render as cards; in Plan
  nothing runs until the person approves); the three-choice dialog is retired; the panel copy names the mode.

## Constraints

- Host app + additive serve/ Python only. **Zero `metal/` or engine C++ changes**; fully sandbox-developable
  (serve tests run headless on a scripted engine).
- Upstream alignment (FORK.md standing rule): the contract the host sends is the standard OpenAI tools
  contract plus upstream's existing `strata_mcp` extension. New serve endpoints must be additive and
  recorded in FORK.md (see design D2).
- No coupling to outside projects (no NockNock / Mecris). Tool providers substitute: the in-repo fake server
  (mock), the user's configured MCP servers (local/external).
- The agent (Harness) path is untouched — it already has tools and an approval gate.
- API-connection (remote model) chats stay tool-less; their system prompt already forbids claiming actions.
- Not a benchmark ticket.

## Open Questions

1. **Default tool policy when Tools are enabled:** keep Auto (server-side auto-run — current behavior, byte-identical)
   as the default with Ask as opt-in (recommended, matches CONTRIBUTING's default-path rule), or make Ask the
   default for newly-enabled chats?
2. **The two additive serve endpoints** (`GET /v1/mcp/tools`, `POST /v1/mcp/call`) are a fork-only API
   addition recorded in FORK.md as an upstreamable candidate. Acceptable? (The alternative — no Ask mode,
   Phase 2 reduced to UI truth only — does not deliver the approval loop the finding asks for.)
3. **Demo proposals:** once the real loop ships, keep `proposeTools()`'s fabricated proposals as labeled
   demo-only examples (recommended), or delete them so the demo path has no tool activity at all?
