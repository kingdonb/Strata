# Design: Real Tool Calling in the Chat Path

## Upstream survey (FORK.md standing rule — recorded first)

- **CoS verification correction (2026-10-25):** the three upstream agent commits (a71fd347, 7d555815,
  034f2fde) are **already in the fork's main** — verified HTTP 200 on kingdonb/Strata for all three SHAs.
  `apps/host/server/agent/` is present with the full set (agent-bridge, gateway-client, tools-catalog,
  tools-settings, custom-tools-mcp.mjs, custom-command-run.mjs, profile, preset, plugins). **Do NOT plan an
  upstream sync of agent/** — the architecture is present. Align-and-wire, don't re-sync what is already here.
- **Next sync's known surface:** upstream's newest agent-path commit is `ed4b4db4` (2026-10-25,
  "guide set for 0.2.5") — upstream is at 0.2.5 work.
- The `strata_mcp` opt-in contract, `GET /mcp` status, `McpHub.template_tools()`/`openai_tools()`, and
  `run_with_mcp` (server-side execution) are **upstream's** serve implementation — documented in
  `docs/DETAILS.md` §"Tools from MCP servers" and present in the fork's v0.2.2-era serve.
- Upstream v0.2.3.1's serve slice (drafting, tool aliases PR #3556, engine-version gates) is **skipped** by
  the fork (survey: helix-specs `000696_upstream-sync-survey`, 2026-10-23/25). It contains **no** per-call
  approval or tool-execution endpoint either — so nothing upstream collides with this design.
- Upstream's own web page (`serve/web/app.js`) is the reference client: it sends `"strata_mcp": true` when
  `mcpInfo.tools > 0` and renders `strata_mcp` stream events (`onTool`). The host should behave like that
  client plus an approval layer — **no divergent fork API on the existing surfaces**.

Verdict: align on upstream's contract; the only fork additions are two additive endpoints (D2), recorded in
FORK.md as a candidate upstream PR.

## Where the plain chat route loses the tools (evidence, CoS hypotheses resolved)

The route does not lose tools through a fork edit — the wiring is as upstream built it. The two stories are
separate **by design**:

- **(a) Agent route = separate path on purpose.** `apps/host/server/index.mjs` dispatches an agent turn only
  when the chat asks for one: the Harness path (`runAgentTurn` → agent-bridge, tools-catalog plugins,
  strata-gate approval) is gated on `body.agent !== false && body.tools !== false` plus an agent-capability
  check (index.mjs L1927-1944), and the store's own comment says: *"A chat set to plain talk
  (preferences.agent === false) never runs a tool: the host answers it directly."* The plain chat (`runTurn`,
  L618) is the light path: it opts into the **engine's** MCP loop with `extra:{strata_mcp:useTools===true}`
  (L623). Two tool stories, deliberately: Harness plugins (shell/files/web/goals/…) for agent chats; the
  engine's MCP hub (`mcp_servers` config → `/mcp` → `strata_mcp`) for plain chats.
- **(b) No fork-specific edit unwired it — proven by git archaeology (2026-10-25).** The only fork-local commit touching the three wiring files (`20a55633`, the v0.2.2 host sync) changes none of the wiring: the `strata_mcp:useTools===true` opt-in and `native-tool` forwarding appear only as unchanged context; it appends an `inferenceLine` helper, plainifies one error message, adds a `tps` field, and its only `strata_mcp` hits are comment/string mentions of the unrelated `tools/strata_mcp.py` installer tool (why it fires `git log -S`). `ComposerControls.tsx` has no kingdonb-authored commit at all. Introduction hashes: `0b3299a0` (apps/host wiring), `4c623f1d` (serve MCP, "Tools from MCP servers in the web app's chat"). FORK.md's divergence list (27 files) contains nothing under
  `apps/host/` (14 `metal/`, 7 docs, 4 `tools/qwen35`, gguf_reader, a bench result, `.gitignore`); the host
  app was ported from upstream v0.2.2 (2026-10-23 sync). The M2 finding's "no tools array" is the plain
  route's designed behavior — it forwards only the opt-in; the schemas come from the engine's own hub
  (`svc.mcp.template_tools()` merged server-side). The model reports no tools exactly when no MCP servers are
  configured on the engine (`svc.mcp is None`) — while the panel copy wrongly claims "not connected in this
  build".

So Phase 1 = **connect the existing pieces** (engine-configured `mcp_servers` → `/mcp` poll → Tools toggle →
`strata_mcp` opt-in → `native-tool` frames — every piece already exists) and make the UI tell the truth about
each state. Phase 2 unchanged: Ask mode adds the standard tools contract plus the two additive endpoints.

## What already exists (discovery map, HEAD @ 051f4f11)

Serve (complete, tested):

| Piece | Where |
| --- | --- |
| MCP client: stdio + Streamable HTTP, call/cancel logging, timeouts, truncation | `serve/mcp.py` (`McpHub`, `StdioTransport`, `HttpTransport`) |
| Mock provider: echo, fail, sleep, big, die, add; tools/list pagination | `serve/mcp_fake_server.py` |
| Tests incl. the `"strata_mcp": true` chat loop | `serve/test_mcp.py` (headless, `ScriptedEngine`) |
| Auto-run loop (events `start`/`call`/`result`/`limit`, skipped calls, heartbeats) | `run_with_mcp` `serve/server.py` L5510 |
| Opt-in + schema merge (`strata_mcp is True and svc.mcp is not None`) | `serve/server.py` L6935 |
| Inventory endpoint (`{"servers":[{name,status,tools:[…]}],"tools":N,"settings":{…}}` — names + descriptions, **not** parameter schemas) | `GET /mcp`, `McpHub.status()` |
| Schema helpers | `McpHub.template_tools()` (template form), `McpHub.openai_tools()` (OpenAI form) |

Host (partial wiring, all real at HEAD):

| Piece | Where |
| --- | --- |
| Opt-in sent for native-engine chats | `apps/host/server/index.mjs` `runTurn` L623: `extra:{strata_mcp:useTools===true,…}` |
| `extra` spread into the request body | `proxyCompletion` `apps/host/server/inference.mjs` L259 |
| `strata_mcp` stream events → `native-tool` frames | `inference.mjs` L317 |
| Connected-tool cards (scope `connected`, states running/done/error) | `apps/host/src/lib/store.ts` L1794 |
| Tools toggle, gated on `metrics.mcp.servers.length`; enable dialog forces mode `bypass` | `apps/host/src/components/ComposerControls.tsx` L158-159 |
| Inventory poll: engine `/mcp` → `metrics.dashboard.mcp` | `apps/host/server/supervisor.mjs` L375-380 |
| Engine MCP settings (`mcp_timeout_s`, `mcp_max_rounds`, `mcp_max_result_chars`) + server list save (`mcp_servers`) | `apps/host/server/native-settings.mjs`, `native-control.mjs` |
| Approval card pattern (states `proposed`/`approved`/`denied`, Approve/Deny buttons, `resolveTool`) | `apps/host/src/screens/Chat.tsx` `ToolCard` L696; `ToolState` in `types.ts` L368 |
| Fabricated demo proposals (read_file/run_command/write_file, trigger words) | `proposeTools` `inference.mjs` L441 — demo engine only |
| Hardcoded untrue copy | `ContextPanel.tsx` L44 |

Gaps: (A) panel copy/inventory not state-aware; (B) host never forwards a `tools` array itself; (C) no
execution seam for host-driven approved calls; (D) `proxyCompletion` **drops** `tool_calls`/`role:"tool"`
history entries; (E) skills/tools copy conflation.

## Architecture

```mermaid
flowchart TD
  subgraph Auto policy — default, unchanged
    A1[UI: Tools on, Auto] -->|strata_mcp: true| A2[proxyCompletion POST /v1/chat/completions]
    A2 --> A3[serve: hub tools merged, # Tools in prompt]
    A3 --> A4[model calls → server runs hub.call → strata_mcp events]
    A4 --> A5[native-tool frames → connected-tool cards]
  end
  subgraph Ask policy — new, opt-in
    B1[UI: Tools on, Ask] -->|GET /v1/mcp/tools| B2[host builds tools array]
    B2 -->|tools, no strata_mcp| B3[model proposes → finish tool_calls]
    B3 --> B4[real proposal card: Approve / Deny]
    B4 -->|Approve| B5[UI POST /tools/run → host POST /v1/mcp/call]
    B5 --> B6[card done/error; history + assistant tool_calls + role tool]
    B6 --> B7[continuation turn: model answers with the result]
    B4 -->|Deny| B8[history + tool 'denied by the user' → continuation]
  end
```

Two policies, one preference. `useTools: true` stays the switch; a new `toolPolicy: 'ask' | 'auto'`
per-chat preference picks the path. `'auto'` keeps today's request byte-for-byte (AC6).

### Key decisions

- **D1 — Proposal via the standard tools contract, not stream-pausing.** In Ask mode the host sends the
  schemas as the request's `tools` array (upstream's own-tools path: *"any other call is one of the request's
  own tools and ends the turn as always (the client answers it)"*). The turn ends with `finish_reason:
  tool_calls`; no server-side hold, no SSE backpressure tricks, works with the unmodified auto path untouched.
- **D2 — Execution reuses the serve-side MCP client through a minimal additive seam.** Two endpoints in
  `serve/server.py`, guarded like the other MCP-only endpoints (API key when set; same-origin/content-type
  rules the DETAILS security note describes):
  - `GET /v1/mcp/tools` → `svc.mcp.openai_tools()` (OpenAI-format schemas; `status()` alone lacks parameter
    schemas).
  - `POST /v1/mcp/call` `{name, arguments}` → `svc.mcp.call(...)` → `{ok, text, chars, truncated, ms}`.
  Both are thin wrappers over tested code (~25 lines each incl. guards). Tests in `serve/test_mcp.py`. Record
  in `docs/FORK.md` ("Notes for the next sync") as a fork-only serve addition + upstreamable candidate; when
  serve slices resume, these re-apply trivially (additive block, no upstream file overlap).
- **D3 — Substitutability.** The seam is one pair (schema source, executor). Today: engine hub. The mock
  provider is the engine hub running the in-repo fake server (`mcp_servers` entry pointing at
  `serve/mcp_fake_server.py`); real users configure their own servers the same way. Future providers (local
  workspace tools, other executors) plug the same pair without touching the loop. No outside-project coupling.
- **D4 — History passthrough.** `proxyCompletion()` stops discarding history: assistant messages keep
  `tool_calls: [{function:{name,arguments}}]` and `role:"tool"` messages pass through with their `content`
  (exactly the shape `run_with_mcp` appends — the template pairs them without ids). The store's
  `sendMessage` history builder (`store.ts` L1714) includes them when present.
- **D5 — Truthful, state-aware copy.** `ContextPanel.tsx` derives its tool copy from
  `metrics.mcp` (inventory) + the chat's preferences (on/off, policy):
  1. no servers configured → "No tools are connected to this model." (+ MCP pointing hint);
  2. servers configured, Tools off for this chat → inventory listed + "This conversation has tools off.";
  3. Tools on, Auto → inventory + "Calls run automatically when the model chooses them.";
  4. Tools on, Ask → inventory + "The model proposes each call and asks before it runs."
  Demo-engine chats keep the "examples" wording. All strings through `tr()`.
- **D6 — Real proposals replace fabricated ones where a loop exists.** Demo `tool` frames stay demo-only and
  labeled; with a live model, every proposal card in the panel comes from a real streamed call (Ask) or a real
  execution event (Auto).
- **D7 — De-conflate naming.** "Skills" = instruction appends (unchanged). The composer button keeps the
  label "Tools"; panel copy never calls skills tools, nor tools skills.

### Tool-call streaming detail (Ask mode, R1)

The engine streams the call as OpenAI `delta.tool_calls` fragments. `proxyCompletion()` assembles them
(id/name/arguments fragments by index), emits one `tool` frame `{id, name, args, scope:'connected',
state:'proposed'}` — the store's existing `type === 'tool'` handler appends it as a proposal card, and
`ToolCard`'s pending branch shows Approve/Deny. No new frame type needed.

### Continuation (Ask mode, R3)

On approval the UI: calls `POST /tools/run` (new small host route) → updates the card with the result →
sends a normal follow-up chat turn whose history carries the assistant `tool_calls` message and the
`role:"tool"` result (D4). Denial sends a `role:"tool"` result `"denied by the user"` instead. The
continuation is an ordinary `sendMessage` — no stream held open, no new transport.

### Host route `/tools/run`

`apps/host/server/index.mjs`: body `{name, arguments}`; validates `name` against the engine's current
`/mcp` inventory (never executes an unlisted name), POSTs `engineBase + /v1/mcp/call` with the instance's
API key, returns the hub result. No `serving` entry (the engine already logs the call); errors surface as
`{ok:false}` card state, never as chat text.

## Validation

- **Serve:** `python -m pytest serve/test_mcp.py` — new tests: `/v1/mcp/tools` returns the fake server's
  schemas; `/v1/mcp/call` runs `fake__echo`/`fake__add` and reports errors; auth/origin guard refusals.
  Headless, no GPU.
- **Host:** `npm test` in `apps/host` — extend `tests/native-chat.test.mjs` (fake engine SSE server): tools
  array forwarded in Ask mode; `tool_calls` deltas assembled into a proposal frame; history passthrough of
  `tool_calls`/`role:"tool"`; `/tools/run` against a fake `/v1/mcp/call`, name-not-in-inventory refused.
- **End-to-end playtest (M2, Kingdon's role):** configure the fake server in the model's `mcp_servers`, load,
  ask *"What tools do you have?"* (AC1/AC2), then an echo/add request under Auto (AC9) and Ask (AC7/AC8).
- **Regression:** `python -m pytest tests/terminal` unaffected (host-only change); the Auto path's requests
  byte-identical (AC6) checked in the extended `native-chat.test.mjs`.
