# Design: Add Strata MCP Tools to the Strata Harness

## How the pieces fit

Three MCP surfaces exist in the repo; this task touches only the third:

1. `serve/mcp.py` — the Strata model's own MCP *client* (web chat, `strata_mcp: true`). Untouched.
2. `tools/strata_mcp.py` — the built-in Strata MCP *server* (stdio, stdlib-only, speaks MCP
   2024-11-05/2025-03-26/2025-06-18). Used as-is; no changes in v1.
3. The Harness bridge (`apps/host/server/agent/*`) — agent chats as DeepSeek Harness (DSH
   0.2.1-alpha.3) sessions. The host generates a profile patch whose `@deepseek-ai/dsh-mcp-client`
   rows wire tool servers; their tools appear to the agent as `mcp__<serverName>__<toolName>`.
   The browser and the person's custom servers already ride this path; the Strata MCP is missing.

Integration = generate one more MCP-client row (`serverName: 'strata'`, id `mcp-strata`, transport
`stdio`) pointing at `tools/strata_mcp.py`, plus a Settings → Tools switch (the browser pattern), plus
gate rules for the new tool names. Tools then surface as `mcp__strata__strata_status` etc., with the
existing `agent-tool` cards, approvals and Plan refusals.

```mermaid
graph LR
    Chat[Agent chat] --> Bridge[agent-bridge.mjs]
    Bridge --> Profile[profile.mjs buildProfile]
    Profile -- "mcp-strata row (stdio)" --> DSH[dsh mcp-client]
    DSH -->|spawns| Py[tools/strata_mcp.py]
    Py -->|127.0.0.1| Engine[running Strata engine]
    Gate[strata-gate.mjs] -- ask/deny/allow per tool --> DSH
    Native[native-control.mjs strataToolSpec] -- command spec --> Profile
```

## Key decisions

- **Follow the browser pattern, not the tool-group pattern.** The switch lives in
  `tools-settings.mjs` (`strata: { enabled }`), is rendered as its own Settings → Tools section
  (like "Web browser"), and the profile row joins `ownRows` — always connected when enabled,
  regardless of the chat's per-chat Tools toggle. The browser and the person's instruction/command
  tools already work this way; it keeps "one built-in capability = one Settings switch".
- **The command spec comes from `native-control.mjs`**, the only module that knows how to run the
  control MCP in each mode:
  - packaged: `command = control.control.python`, `args = [<control dir>/tools/strata_mcp.py,
    --root <install folder>, --src <control dir>]`, `cwd = control dir`,
    `env = installerEnvironment(...)` reduced to the names the harness passes through
    (`STRATA_CONTROL_INSTALL=1`, `STRATA_NO_ACQUIRE=1`, `STRATA_COMPONENTS_DIR`,
    `STRATA_SETTINGS_FILE`, `STRATA_CONTROL_DIR`, `STRATA_INSTALL_DIR`, `PYTHONUTF8`,
    `PYTHONUNBUFFERED`, `PYTHONIOENCODING`, `PYTHONNOUSERSITE`).
  - source checkout: `resolvePython({repo})` + `<repo>/tools/strata_mcp.py`, `cwd = repo`,
    env `{PYTHONUNBUFFERED, PYTHONUTF8}`.
  - Returns `null` when unavailable (no control component / no repo / no Python) → no row, switch
    disabled. The probe double-checks the script file exists (mirror of `browser-probe`).
- **Secret-free wiring.** The spec holds no secrets; `mcpRows`' `!!js process.env.` token mechanism
  is reused only if env values must travel (`profile.env` → the agent process env — these names
  survive `agentEnvironment` because the profile's `env` is passed as `extra`).
- **Gate rules in `strata-gate.mjs`** (new `STRATA_SERVER = 'mcp__strata__'` branch before the
  generic `mcp__` fallback):

  | Tool | Manual | Plan |
  | --- | --- | --- |
  | `strata_status` / `strata_models` / `strata_logs` / `strata_connect_info` | no ask | allowed |
  | `strata_install` without `confirm` (plan-only) and with `cancel` falsy | no ask | allowed |
  | `strata_install` with `confirm: true` | ask ("Download and install … N GB …") | denied |
  | `strata_install` with `cancel: true` | ask | denied |
  | `strata_start` | ask ("Start the Strata model …") | denied |
  | `strata_stop` | ask ("Stop the running Strata model and free its memory") | denied |
  | `strata_benchmark` | ask | allowed |

  Rationale: reads are localhost-only (`127.0.0.1`), which is exactly Plan's promise ("only looks and
  changes nothing"); benchmark refuses while the model is busy, so it cannot collide with a request.
  If the owner keeps Plan's "refuse every connected tool" invariant, the Plan column collapses to
  "denied" for all rows (Open Question 2/3).
- **Signature/restart** comes free: the row joins `ownRows`, which feed `toolsSignature`; toggling
  the switch restarts a running agent before its next message (existing mechanism, A2).
- **Default ON when found** (my recommendation, Open Question 1): `strata: { enabled: r.strata?.enabled !== false }`.

## Files to change (all under `apps/host`, plus no Strata-side file)

| File | Change |
| --- | --- |
| `server/native-control.mjs` | add `strataToolSpec()` (spec + `found` probe, packaged and dev branches) to the returned object |
| `server/agent/tools-settings.mjs` | `strata: { enabled }` in normalize/view/update; `createAgentTools({..., strata})` probe; `profileView()` gains `strataEnabled` + `strataSpec` |
| `server/agent/profile.mjs` | build the `mcp-strata` row from `tools.strataSpec` when enabled (id `mcp-strata`, serverName `strata`, transport stdio), append to `ownRows`; drop a model's own server named `strata` in favour of ours (skip + existing notice) |
| `server/index.mjs` | pass `strata: () => native.strataToolSpec()` into `createAgentTools` (native is created before agentTools) |
| `server/agent/plugins/strata-gate.mjs` | the Manual/Plan table above |
| `src/components/SettingsTools.tsx` | "Strata engine" section: toggle + found/not-found copy (browser section as the template) |
| `src/locales/<lang>.json` (8 files) | the new strings (s9038–s9041), same slots everywhere — **learned during implementation:** Settings → Tools strings live in the MAIN catalogs (the browser strings are s2764–s2768 there); `tools-<lang>.json` is only the skipped-server notice catalog |
| `tests/agent-tools-settings.test.mjs` | settings round-trip; profile row present/absent; gate decisions (extend the existing gate test) |
| `tests/agent-bridge.test.mjs` or a new `tests/agent-strata-mcp.test.mjs` | skip-flagged real-Harness test: fake `strata_mcp.py` (pattern: `apps/desktop/scripts/ui-flows.mjs` FAKE_INSTALLER) as the row's command; assert the tool is offered, a read runs unasked in Manual, and a confirm-install produces an approval card |
| `server/agent/README.md` | document the row and the gate table in the Tools section |

No changes to `tools/strata_mcp.py`, `serve/mcp.py`, the engine, or the desktop shell.

## Testing strategy

1. Unit (`node --test`, no harness needed): settings round-trip; `buildProfile` row present when
   enabled+spec, absent when off or spec null; gate decisions per the table; spec composition for
   packaged and dev shapes (fake `control` object).
2. Real-Harness (skip-flagged, `STRATA_HARNESS_DIR`): the existing `rig()` in
   `agent-tools-settings.test.mjs` with a fake strata MCP server proves end-to-end: offered tools,
   no-ask read in Manual, approval card for `confirm: true`.
3. `npm test` in `apps/host` (includes the tools-locale equality check across 8 languages).
4. Not run in CI: a live engine (needs a model + GPU). Manual QA checklist goes in the PR: turn the
   switch on with a running Terminal install, ask for status/logs, confirm a start asks, confirm Plan
   refuses a stop.

## Implementation Notes (recorded during implementation)

- **Approved rulings (chief-of-staff review):** default ON when an installation is found (implemented: `strata.enabled !== false`); Plan exception adopted (the four reads + confirm-less `strata_install` + benchmark run in Plan — implemented and tested); `strata_benchmark` asks in Manual, allowed in Plan (it self-refuses while busy); no port guard for `strata_stop` in v1; `strata_install` shipped in v1.
- **Locale gotcha:** Settings → Tools strings live in the MAIN catalogs `src/locales/<lang>.json` (the browser strings are `s2764`–`s2768` there), not `tools-<lang>.json` (that small catalog is only for skipped-server notices). New ids go at the end (`s9038`–`s9041`, after the highest existing `s9037`); `tr()` looks ids up by the ENGLISH TEXT, so each English string must be unique in `en.json`. `languages-and-catalog.test.mjs` demands exact key parity across all 8 languages.
- **Profile gotcha:** `entriesOf` in the tests JSON-parses the patch, but an env token turns the row into YAML `!!js process.env.NAME` — a test that wants `entriesOf` must build its spec WITHOUT `env` and assert tokens via `profile.env` + `patch.includes('!!js …')` instead.
- **mcpRows order (and a caught bug):** the strata row and the connected rows are tokenized in ONE `mcpRows` call and split afterwards by `serverName` — two calls would both start their env-token indices at `STRATA_MCP_0` and a connected server's env value could overwrite the strata server's (fixed in `fix(host): build all MCP rows in one pass…`, regression-tested). `Object.assign(env, mcpEnv)` runs unconditionally: when the chat's Tools toggle is off the map holds only the strata tokens, so no disconnected server's secrets leak into the agent environment.
- **Token indices:** with the toggle on, map order puts the strata row LAST (after the model's own and the person's servers), so its env tokens get the highest indices — tests assert both orders.
- **native-control probe:** `strataToolSpec()` never throws (both the settings view and every profile build call it); dev mode treats `resolvePython`'s `source: 'fallback'` as not-found so a box without Python wires no row; packaged mode reuses `installerEnvironment` and keeps only the ten names the scrubbed agent env passes through.
- **apps/host/node_modules was not installed in the sandbox** — `npm install` first, then `npm test` works (984 pass / 0 fail / 106 skipped; the skips need a built Harness or a real browser). `STRATA_HARNESS_DIR` is not set here, so `tests/agent-strata-mcp.test.mjs` skips (by design) — the fake-server fixture (`tests/fixtures/strata-mcp-fake.mjs`) runs it wherever a built Harness exists.
- Commits: `feat(host): wire the built-in Strata MCP tools into the agent harness` (18 files) on `feature/000819-add-strata-mcp-tools-to`; `origin/main` already an ancestor (mergeable verified).

## Second integration: the engine's own McpHub (owner-approved, CoS contracts applied)

`serve/mcp.py`'s `McpHub` builds servers only from the config. The built-in row is registered there, ADDITIVE only
(a CoS review removed an earlier design that guarded `tools/strata_mcp.py` with a `STRATA_MCP_OWN_PORT` env —
the file stays byte-identical to the release):

- `serve/mcp.py` gains `builtin_strata_server(root=None)`: `{command: sys.executable, args:
  [<root>/tools/strata_mcp.py, --root <root>], cwd: <root>}` with `root` DEFAULTING to the folder `serve/` lives in
  (contract 2: the serve process's own layout, no host plumbing), or `None` when the script is not there (a trimmed
  runtime: the hub's ordinary start log says so, and the chat works without it).
- `hub_from_config(cfg, mcp_config_path=None, defaults=None)` registers `defaults["strata"]` under the name
  `strata` at the LOWEST precedence, only when no raw block (`config mcp_servers`, `config mcpServers`, the
  `--mcp-config` file) defines any `strata` key — an explicit entry wins, and an explicit `disabled: true` is an
  opt-out, not an absence — and only when `settings_from(cfg)` did not see `mcp.builtin_strata: false` (a new
  validated boolean there).
- `serve/server.py` `main()` passes `defaults={"strata": builtin_strata_server()}` when `not a.offline` (the strict-
  offline check stays about the person's own servers) — that is the whole server.py change.
- **No guards in the tools.** The state tools behave exactly as for any external client (contract 3's parity):
  the direct chat's Manual/ask mode shows a card for every call; Bypass runs them server-side, and the
  stop-your-own-engine and install-under-engine consequences are DOCUMENTED (DETAILS.md, MCP_SERVER.md, the agent
  README) rather than refused — same wording as the harness edge-case table.

The host's direct-chat path picks the engine hub's tools up automatically: `/v1/mcp/tools` feeds the connected-tool
list and `/v1/mcp/call` executes each approved call — the PR #31 ask/auto policy, unchanged. The web page opts in
with its own Tools toggle.

Testing: `serve/test_mcp.py` — `Config.test_builtin_strata_default` (registration, precedence, opt-outs, the None
path) and a `BuiltinRow` class (a fake stdio server plays `tools/strata_mcp.py` in a temp root): offered under the
opt-in (start/call/result events, server "strata"), and the plain request is wire-identical to a no-hub service
(id/created set aside). The tools suite keeps its own tests; `tools/strata_mcp.py` is untouched.

## Implementation Notes (recorded during implementation)
- **Second integration — implementation notes:** the server offers **9** tools, not 8 (there is also `strata_remove`); spec texts updated. The web chat AUTO-RUNS MCP tools on opt-in (`strata_mcp: true` → `run_with_mcp`, no per-call approval). A first implementation guarded the state tools via a `STRATA_MCP_OWN_PORT` env inside `tools/strata_mcp.py`; the CoS scope guard rejected that (ADDITIVE only — the tools file stays release-identical) and ruled approval parity instead (Bypass runs server-side including stop/install; the consequences are documented, not refused). The guards and their tests were removed; `tools/strata_mcp.py` verified byte-identical to `origin/main`.
- **Debugging story worth keeping:** a smoke fixture whose `setup.py` was `time.sleep(999)` made the whole engine look hung — because `tools/list` → `tables()` → `setup_module()` **imports the folder's setup.py on the tools/list request**. Any Strata-folder MCP smoke needs an import-safe (tables-defining) setup.py; the real one imports fine (verified). Diagnosed via the hub's stderr deque + `PYTHONFAULTHANDLER=1` + SIGABRT → the child's traceback named the import chain exactly. Also: a Python TEST fake must read stdin as BINARY lines (`sys.stdin.buffer`) — text-mode `for line in sys.stdin` blocks on a pipe (read-ahead) and stalls the handshake.
- **Sandbox:** python3 has no pip (docs/ENVIRONMENT.md recipe: venv --without-pip + get-pip.py); `serve.test_mcp` needs `regex` + `jinja2` in the venv. 5 pre-existing failures in `tools.test_strata_mcp` (catalog-table drift vs setup.py's current tables: builtin-table match, Qwen3.6 plan/sizes, MacCatalog list, install context enum) — they fail identically on the clean base; not touched.

## Learnings (for future agents)

- The host already runs `tools/strata_mcp.py` twice-over in spirit: as the control client
  (`native-control.mjs startClient`, protocol 2024-11-05) and indirectly through the app's install
  flow (`watchInstall` polls `strata_install`). State is shared via `.strata-mcp/*.json` in the
  Strata root (`--root`), which is why two instances cooperate instead of fighting.
- The generated profile is JSON-as-YAML with `!!js process.env.NAME` secret tokens; `toolsSignature`
  (hash of mcp rows + env) decides agent restarts — any new tool source must feed it.
- The gate (`plugins/strata-gate.mjs`) is the single place Manual/Plan behaviour is defined for
  built-in tools; generic MCP tools fall through to "ask in Manual, deny in Plan", so every new MCP
  server needs an explicit branch if reads should be free.
- Packaged mode redirects every path through the Control component (`control-runtime.mjs`,
  `installerEnvironment`); a source checkout uses `preferences.repo` + `resolvePython`.
- Precedent for faking the installer in e2e flows: `apps/desktop/scripts/ui-flows.mjs` writes a
  FAKE_INSTALLER `tools/strata_mcp.py` — reuse that trick for harness tests.
- Locale strings for Settings → Tools live in `tools-<lang>.json` (8 languages) and are equality-
  checked by `tests/tools-locales.test.mjs`.
