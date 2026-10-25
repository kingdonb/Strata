## Problem

Kingdon's M2 playtesting (2026-10-25, main @ af38e089) found that with a live model loaded, the model truthfully reports it has **no tools** — while the UI's Tool activity panel hardcodes *"Tool execution is not connected in this build"*. The plain chat route forwards only the `strata_mcp` opt-in; it never forwards tool schemas, and `proxyCompletion()` discarded `tool_calls`/`role:"tool"` history — so the proposal→approval→execution loop existed only as recorded demo examples.

**Result:** the chat path now tells the truth and offers the real loop, with the permission posture governed by the chat's existing upstream **Mode selector**:

- The **Tools button is a plain instant binary toggle** (on/off, no dialog in either direction); the enable dialog is retired.
- **No stored toolPolicy preference exists** — the posture derives at request time from the Mode selector, which already expresses it ("Manual: ask before making changes", "Bypass permissions: skip permission prompts"):
  - **Manual** → the model proposes each call; the chat approves before anything runs (tools array → proposal card → approval → result → continuation).
  - **Bypass permissions** → the engine's own loop runs the call (`strata_mcp:true` — byte-identical to what tools-on always produced).
  - **Plan** → asks as well; proposals render as cards and nothing runs until the person approves.
- The ContextPanel's Tool activity section lists the connected inventory (server · tool count), carries the capability disclosure ("Connected servers can act on the resources you configured."), and names the mode's effect ("Calls ask first — Manual." / "Calls run automatically — Bypass.").

## Approach (align-and-wire, per the fork's standing rule)

- **Upstream survey first** (FORK.md rule): `strata_mcp`, `/mcp`, `McpHub.template_tools()/openai_tools()` and `run_with_mcp` are upstream's serve implementation, already present in the fork. The only fork additions are two thin additive endpoints, recorded in `docs/FORK.md` ("Notes for the next sync") as an upstreamable candidate. The CoS correction is honored: `apps/host/server/agent/` was **not** re-synced (already present); upstream's next known agent surface (`ed4b4db4`, "guide set for 0.2.5") is recorded for the next sync.
- **Serve (2 additive endpoints):** `GET /v1/mcp/tools` → `svc.mcp.openai_tools()`; `POST /v1/mcp/call {name, arguments}` → `svc.mcp.call(...)`, guarded like the other MCP-only endpoints (`_authorized()` / `_own_page`), `_watch_client` cancellation, `McpCancelled` → 499. Unknown names never reach a server (`hub.call` answers them as an error result; the host additionally validates against the live inventory before calling).
- **Host core:** `proxyCompletion()` passes tool history through in the engine's own shape (assistant `tool_calls` + `role:"tool"`), assembles streamed `delta.tool_calls` fragments into one proposal frame (`scope:'connected'`), and a continuation turn brings no user message. `server/tool-run.mjs` is the executor seam (`connectedTools`/`runConnectedTool`); `POST /api/tools/run` wraps it with inventory validation and the instance's key.
- **UI:** the Tools button toggles instantly; `resolveTool` routes connected proposals to a real run + continuation; the ContextPanel lists the connected inventory and describes the actual state in place of the untrue hardcoded line. Skills stay "Instructions sent: …" — the skills/tools conflation is named and separated.
- **Byte-identical where it must be (AC6/AC9):** with tools off, the request body is exactly today's (`strata_mcp:false`); with tools on in Bypass, `strata_mcp:true` — the exact request tools-on always produced. A source assertion locks both.

## UX amendment (2026-10-25, Kingdon's playtest feedback)

Kingdon's M2 session proved the capability end-to-end and flagged the interface: a Tools toggle whose enable opened a three-choice dialog while disable was instant, composing awkwardly beside the existing Mode selector. Resolution (his proposal, adopted): the policy is the Mode selector's to express — no modal, no stored policy, symmetric toggle — with the capability disclosure moved into the panel. The AC10 receipts (`docs/m2-sessions/2026-10-25-session-4/AC10_TOOL_CALLING_PLAYTEST.md`) were captured at the API layer and remain valid: the request shapes per posture are unchanged by the UI amendment. The parallel fix `4f185711` (kept the dialog, synced mode→toolPolicy) was superseded by this design; its docs ride along.

## Validation

- **Passed:** `serve/test_mcp.py` — 32/32 (`Ran 32 tests ... OK`, includes the 7 new endpoint tests; runs headless on the scripted engine; **also green in PR CI**). `apps/host` typecheck clean. Feature tests 9/9 (`native-chat.test.mjs` + `tool-run.test.mjs` + a behavioral store-level continuation test): tools forwarding in the ask posture, proposal assembly, history passthrough, `/tools/run` refusal of unlisted names, engine-refusal mapping, byte-identical auto path, demo-proposals isolation, approval wiring, no-dialog pin.
- **Failed (pre-existing on main, not this PR's):** the host suite's 4 reds fail on a pristine `origin/main` worktree too (method + evidence in the task specs: engine-progress and oversize assert strings absent from main's index.mjs — count 0; `qa1-storage` is the fork's deliberate `0.2.0-beta` vs the desktop's `0.2.3`; timeskip-real is a real time-skip Stop bug). Full numbers in the design doc.
- **Not run:** `tests/terminal` (host-only change; the sandbox lacks `textual`, per docs/ENVIRONMENT.md). M2 re-verification of the new toggle under Manual and Bypass — the playtest recipe is in the tasks doc.

## Limits

- A turn with several proposals resolves one card at a time; the continuation carries every resolved call of that turn (denied ones read "denied by the user"), and a still-pending card can be resolved into a further continuation — not protocol-perfect for multi-call turns, noted as the v1 limit.
- The posture is live per turn — flip the Mode selector and the next turn follows.
- API-connection (remote) chats stay tool-less by design; the agent (Harness) path is untouched.

Commits: `2c008808` (serve endpoints), `14188389` (proxy core), `aa3abb40` (executor seam + route), `7bcd677f` (FORK.md), `492a61b7` (UI truth + approval loop), `26e0c751` (ride-along: the two type fields the drafting UI reads), `62749642`/`f51c12c9` (tests incl. the behavioral continuation), `5896ccb6` (parallel seat: AC10 receipts + Liskov post), `4f185711` (parallel policy hunk — superseded), `40d77517` (Mode selector governs; dialog retired), `f49d3797` (Plan→ask amendment), `2f8912c1` (capability disclosure in the panel).
