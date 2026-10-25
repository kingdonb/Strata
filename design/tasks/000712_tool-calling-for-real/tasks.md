# Implementation Tasks: Real Tool Calling in the Chat Path

Docs and survey:

- [x] Record the CoS survey correction in design.md (agent/ already in fork — no upstream sync of agent/; upstream `ed4b4db4` "guide set for 0.2.5" = next sync's known surface; CoS hypotheses (a)/(b) resolved with dispatch + divergence-list evidence)

Phase 1 — truthful inventory:

- [x] Retire the hardcoded line in `apps/host/src/app/ContextPanel.tsx` (L44) and replace it with state-aware copy driven by `metrics.mcp` (inventory) + chat preferences (tools on/off, policy): no servers configured / tools off / Auto / Ask — per design D5; demo chats keep the "examples" wording; all strings through `tr()`
- [x] List the connected inventory (server name, state, tool count) in the Tool activity section from `metrics.dashboard.mcp` (already polled by `supervisor.mjs`); show whether Tools are on or off for this conversation
- [x] Naming pass (AC5): composer and panel copy use "tools" only for function-calling/MCP tools; skills stay "Instructions sent: …"; no copy calls one the other
- [x] Verify the demo path's fabricated proposals (`proposeTools`) appear only in demo chats and stay labeled as examples (D6); add/adjust a host test that a real-model chat never emits them — source test in `native-chat.test.mjs` (proposeTools sits in the demo section; nothing before it calls it)
- [x] Host tests for Phase 1 in `apps/host/tests` (panel copy states, inventory rendering) and confirm AC6 — the Tools-off request body is byte-identical to today's — source assertion on the exact auto opt-in fragment; behavioral coverage via the proxy tests

Phase 2 — the execution loop:

- [x] Add the two additive serve endpoints in `serve/server.py` (D2): `GET /v1/mcp/tools` → `svc.mcp.openai_tools()`; `POST /v1/mcp/call` `{name, arguments}` → `svc.mcp.call(...)`; guard with the same API-key/origin rules as the other MCP-only endpoints
- [x] Add serve tests to `serve/test_mcp.py` for both endpoints (fake server echo/add round-trip, unknown-name error, guard refusals) and run `python -m pytest serve/test_mcp.py` — green: 32/32 (`Ran 32 tests ... OK`)
- [x] Record the fork-only endpoints in `docs/FORK.md` "Notes for the next sync" as a fork delta + candidate upstream PR (per the upstream survey verdict)
- [x] Extend `proxyCompletion()` (`apps/host/server/inference.mjs`): pass through `assistant.tool_calls` and `role:"tool"` history messages in the engine's shape (D4); assemble streamed `delta.tool_calls` fragments into one call and emit a `tool` proposal frame `{id, name, args, scope:'connected', state:'proposed'}` when a turn ends with `finish_reason: tool_calls` — green in `tests/native-chat.test.mjs` (3/3)
- [x] Add `toolPolicy: 'ask' | 'auto'` to chat preferences (`types.ts`, store, composer): Auto keeps `extra:{strata_mcp:true}` byte-identical; Ask sends the `tools` array (schemas fetched from the engine's `GET /v1/mcp/tools`) and no `strata_mcp`; the ComposerControls enable dialog offers the choice instead of forcing `bypass`
- [x] Add the host `POST /tools/run` route (`apps/host/server/index.mjs`): validate the tool name against the engine's `/mcp` inventory, proxy to the engine's `/v1/mcp/call` with the instance's API key, return the hub result; refuse names not in the inventory — as `server/tool-run.mjs` (`connectedTools`/`runConnectedTool`) + the `/api/tools/run` route; green in `tests/tool-run.test.mjs`
- [x] Wire the approval flow in the UI (`store.ts` + `ToolCard` in `screens/Chat.tsx`): pending proposal cards for `scope:'connected'` get working Approve/Deny; Approve → `POST /tools/run` → card done/error → continuation turn with `tool_calls` + `role:"tool"` history (D4); Deny → `role:"tool"` result "denied by the user" → continuation turn — `resolveTool` now routes connected proposals to `resolveConnectedTool`; `sendMessage` gained `toolContinuation` (no user bubble, exchange appended after the photo mapping)
- [x] Host tests for the loop in `apps/host/tests/native-chat.test.mjs` (fake engine): tools forwarding in Ask mode, proposal-frame assembly, `/tools/run` proxy + inventory refusal, history passthrough; Auto mode unchanged — 8/8 green in `native-chat.test.mjs` + `tool-run.test.mjs`; plus a behavioral store-level test (`tests/tool-continuation.test.mjs`, esbuild-bundled store + mocked client) proving the continuation body: `message:''`, `toolContinuation:true`, `agent:false`, and history = prior + assistant `tool_calls` + `role:"tool"` result

Validation and playtest:

- [ ] Run the suites: `python -m pytest serve/test_mcp.py` (serve) and `npm test` in `apps/host` (host); `python -m pytest tests/terminal` to confirm no fallout
- [x] End-to-end playtest (M2, Kingdon's role): **PASSED 2026-10-25** — with tools on, Qwen3.6-35B-A3B recognizes them, emits `tool_calls`, runs `fake__add`, correct answer via proposal approval AND auto-bypass. Recipe kept below for repeats.
- [x] UX composition fix (Kingdon's guidance, AC11): Tools button = symmetric instant toggle (no dialog); the Mode selector governs the policy — Bypass → auto, Manual and Plan → ask (CoS amendment `f49d3797`: Plan maps to ask, not inert); `toolPolicy` preference retired; panel copy names the mode; tests updated; the shared-branch conflict with the parallel seat's `4f185711` resolved in favor of the guidance (see design.md D8) — CoS re-review round 2 (`2f8912c1`): the re-review had inspected the superseded `4f185711`; the tip's one real gap (the capability-disclosure sentence) now lives in the panel's tool section

## Implementation notes (as built)

- Serve tests need the repo venv: system python3 has no pip and lacks `regex`/`jinja2` (docs/ENVIRONMENT.md). Bootstrapped `.venv` with the pinned `requirements.txt`; run serve suites as `.venv/bin/python -m unittest serve.test_mcp -v`. Never recreate an existing `.venv`. `apps/host` needed `npm ci` (node_modules was absent).
- `MockEngine(tok, scripts)` requires at least one script (`self.scripts[0]` at construction) even when no generation happens — the endpoint tests pass a dummy `["\n\nhi"]`.
- Endpoint placement as built: GET `/v1/mcp/tools` next to `GET /mcp` in `do_GET` (`_authorized()` only, like `/mcp`); POST `/v1/mcp/call` in `_post` after body parse, before the `/v1` dispatch (`_own_page("MCP tools can be run")`; `svc.mcp is None` → 404; `_watch_client(cancel)`; `McpCancelled` → 499). Unknown tool names are answered by `hub.call` as an error result (`ok:false`), not a 404 — the name never reaches a server.
- **Gotcha: the host's `baseUrl` already ends in `/v1`** (the convention every proxy call uses) — the tool seams must fetch `${baseUrl}/mcp/tools` and `${baseUrl}/mcp/call`, NOT `${baseUrl}/v1/mcp/...` (first version doubled it; a 3-line diagnostic against a fake server caught it).
- **Gotcha: `edit_file`'s fuzzy matcher can mangle multi-line replacements** (it once left a truncated duplicate line, producing a syntax error). Keep replacements single-line when possible and re-read the file after each multi-line edit. Also: JSON-tool `\n` in parameters becomes a REAL newline in the file — JS string escapes need `\\n` typed.
- **Gotcha: the test suite has many source-regex assertions** (e.g. `thinking-direct`, `card-labels`, `no-model-chat` order rules) — edits to `store.ts`/`index.mjs` must not disturb those exact fragments. The `no-model-chat` order test requires the noModelNotice guard to stay the first side effect in `sendMessage`.
- **Pre-existing reds on main (not this task's) — full evidence in design.md §"Suite baseline":** a pristine worktree of `origin/main` @ `e6f8eb6b` fails exactly 4 of the implicated tests, identical on this branch: oversize (route string absent from main's index.mjs — count 0), engine-progress (wiring string absent — count 0), qa1-storage (fork's deliberate `0.2.0-beta` vs desktop `0.2.3`), timeskip-real (grandchild ended). Two more (model-folder NaN, host-lifecycle parent-kill) fail only under full-suite contention and pass 3× in isolation on BOTH trees — flakes, not baseline. Serve suite: 32/32 green; PR #31 CI passed. Typecheck: clean after adding the two type fields (`dflash2`, `drafting`) the drafting UI reads — a fork-sync gap predating this task, fixed as a ride-along in its own commit per the owner's rule.
- Continuation shape note: one assistant message with N tool_calls must be followed by N results — the continuation carries **every resolved connected call of that turn** (denied ones read "denied by the user"); if a second proposal is still pending when the first resolves, its card stays and can be resolved into a further continuation (v1 limit, noted).
- The chat's Ask/Auto policy is chosen once in the composer's enable dialog (Ask sets mode `manual`, Auto keeps `bypass`); changing it later = turn tools off and enable again (kept simple on purpose).

## Remaining hands-on step

- The M2 end-to-end playtest (AC10) is Kingdon's role by design. Everything automatable was automated (serve 32/32; host feature tests 9/9 including the behavioral continuation test; typecheck clean). Recipe for whoever runs it:

1. **Configure the mock tools.** In the model's run config (`strata-<model>.json` in the Strata data folder — the app also edits it under Settings → native model settings), add:
   ```json
   "mcp_servers": {
     "fake": {"command": "<python>", "args": ["<repo>/serve/mcp_fake_server.py"]}
   },
   "mcp": {"timeout_s": 60, "max_result_chars": 20000, "max_rounds": 8}
   ```
   (`<python>` = the Strata venv's python; `<repo>` = the checkout.) Restart the engine.
2. **Check the inventory is wired:** `curl -s -H "Authorization: Bearer <key>" http://127.0.0.1:<port>/mcp` → each server `"status": "ready"`, tools echo/fail/sleep/big/die/add. The composer's Tools button now appears; the ContextPanel's Tool activity lists `Connected: fake (6).`
3. **Phase 1 (truthful inventory):** with Tools OFF, ask *"What tools do you have?"* — the model must answer it has none (AC2). Toggle Tools on (pick **Ask first**), ask again — it must name the fake tools from its `# Tools` block (AC1).
4. **Phase 2, Ask mode (AC7/AC8):** ask *"Use your echo tool to say: playtest-ok"* — a proposal card appears (`fake__echo`, args visible), nothing runs; **Deny** → the model acknowledges the denial; re-ask → **Approve** → the card shows the tool's text and the model answers with it.
5. **Phase 2, Auto mode (AC9):** re-enable tools with the primary button (Bypass), same ask — the call runs automatically and the connected-tool card shows start → call → result without a prompt.
6. Record the run (both policies) in the task notes; any divergence comes back to this task, not a hotfix PR.
