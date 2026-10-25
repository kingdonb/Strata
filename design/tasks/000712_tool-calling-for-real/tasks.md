# Implementation Tasks: Real Tool Calling in the Chat Path

Docs and survey:

- [x] Record the CoS survey correction in design.md (agent/ already in fork — no upstream sync of agent/; upstream `ed4b4db4` "guide set for 0.2.5" = next sync's known surface; CoS hypotheses (a)/(b) resolved with dispatch + divergence-list evidence)

Phase 1 — truthful inventory:

- [ ] Retire the hardcoded line in `apps/host/src/app/ContextPanel.tsx` (L44) and replace it with state-aware copy driven by `metrics.mcp` (inventory) + chat preferences (tools on/off, policy): no servers configured / tools off / Auto / Ask — per design D5; demo chats keep the "examples" wording; all strings through `tr()`
- [ ] List the connected inventory (server name, state, tool count) in the Tool activity section from `metrics.dashboard.mcp` (already polled by `supervisor.mjs`); show whether Tools are on or off for this conversation
- [ ] Naming pass (AC5): composer and panel copy use "tools" only for function-calling/MCP tools; skills stay "Instructions sent: …"; no copy calls one the other
- [ ] Verify the demo path's fabricated proposals (`proposeTools`) appear only in demo chats and stay labeled as examples (D6); add/adjust a host test that a real-model chat never emits them
- [ ] Host tests for Phase 1 in `apps/host/tests` (panel copy states, inventory rendering) and confirm AC6 — the Tools-off request body is byte-identical to today's

Phase 2 — the execution loop:

- [x] Add the two additive serve endpoints in `serve/server.py` (D2): `GET /v1/mcp/tools` → `svc.mcp.openai_tools()`; `POST /v1/mcp/call` `{name, arguments}` → `svc.mcp.call(...)`; guard with the same API-key/origin rules as the other MCP-only endpoints
- [x] Add serve tests to `serve/test_mcp.py` for both endpoints (fake server echo/add round-trip, unknown-name error, guard refusals) and run `python -m pytest serve/test_mcp.py` — green: 32/32 (`Ran 32 tests ... OK`)
- [x] Record the fork-only endpoints in `docs/FORK.md` "Notes for the next sync" as a fork delta + candidate upstream PR (per the upstream survey verdict)
- [x] Extend `proxyCompletion()` (`apps/host/server/inference.mjs`): pass through `assistant.tool_calls` and `role:"tool"` history messages in the engine's shape (D4); assemble streamed `delta.tool_calls` fragments into one call and emit a `tool` proposal frame `{id, name, args, scope:'connected', state:'proposed'}` when a turn ends with `finish_reason: tool_calls` — green in `tests/native-chat.test.mjs` (3/3)
- [~] Add `toolPolicy: 'ask' | 'auto'` to chat preferences (`types.ts`, store, composer): Auto keeps `extra:{strata_mcp:true}` byte-identical; Ask sends the `tools` array (schemas fetched from the engine's `GET /v1/mcp/tools`) and no `strata_mcp`; the ComposerControls enable dialog offers the choice instead of forcing `bypass` — types + runTurn ask branch done; composer dialog still to do
- [x] Add the host `POST /tools/run` route (`apps/host/server/index.mjs`): validate the tool name against the engine's `/mcp` inventory, proxy to the engine's `/v1/mcp/call` with the instance's API key, return the hub result; refuse names not in the inventory — as `server/tool-run.mjs` (`connectedTools`/`runConnectedTool`) + the `/api/tools/run` route; green in `tests/tool-run.test.mjs`
- [ ] Wire the approval flow in the UI (`store.ts` + `ToolCard` in `screens/Chat.tsx`): pending proposal cards for `scope:'connected'` get working Approve/Deny; Approve → `POST /tools/run` → card done/error → continuation turn with `tool_calls` + `role:"tool"` history (D4); Deny → `role:"tool"` result "denied by the user" → continuation turn
- [ ] Host tests for the loop in `apps/host/tests/native-chat.test.mjs` (fake engine): tools forwarding in Ask mode, proposal-frame assembly, `/tools/run` proxy + inventory refusal, history passthrough; Auto mode unchanged

Validation and playtest:

- [ ] Run the suites: `python -m pytest serve/test_mcp.py` (serve) and `npm test` in `apps/host` (host); `python -m pytest tests/terminal` to confirm no fallout
- [ ] End-to-end playtest recipe (M2, Kingdon's role): configure `serve/mcp_fake_server.py` in the model's `mcp_servers`, load, ask "What tools do you have?" (AC1/AC2), then echo/add under Auto (AC9) and Ask (AC7/AC8) — record results in the task notes

## Implementation notes (as built)

- Serve tests need the repo venv: system python3 has no pip and lacks `regex`/`jinja2` (docs/ENVIRONMENT.md). Bootstrapped `.venv` with the pinned `requirements.txt`; run serve suites as `.venv/bin/python -m unittest serve.test_mcp -v`. Never recreate an existing `.venv`.
- `MockEngine(tok, scripts)` requires at least one script (`self.scripts[0]` at construction) even when no generation happens — the endpoint tests pass a dummy `["\n\nhi"]`.
- Endpoint placement as built: GET `/v1/mcp/tools` next to `GET /mcp` in `do_GET` (`_authorized()` only, like `/mcp`); POST `/v1/mcp/call` in `_post` after body parse, before the `/v1` dispatch (`_own_page("MCP tools can be run")`; `svc.mcp is None` → 404; `_watch_client(cancel)`; `McpCancelled` → 499). Unknown tool names are answered by `hub.call` as an error result (`ok:false`), not a 404 — the name never reaches a server.
