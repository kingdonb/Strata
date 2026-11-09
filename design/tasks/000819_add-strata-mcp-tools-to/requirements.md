# Requirements: Add Strata MCP Tools to the Strata Harness

## Background

Strata ships an MCP server, `tools/strata_mcp.py` (docs/MCP_SERVER.md): eight stdio MCP tools —
`strata_status`, `strata_models`, `strata_install`, `strata_start`, `strata_stop`, `strata_logs`,
`strata_benchmark`, `strata_connect_info` — that let an MCP client investigate and manage the running
Strata engine. Today two consumers exist, but not the one this task is about:

- The desktop app's host (`apps/host/server/native-control.mjs`) speaks to it as its own **control
  client** (install/download, status, GPU probe) — not exposed to chats.
- `serve/mcp.py` is the *opposite* direction (the Strata model calling your MCP servers in web chat).

The **Strata Harness** (the pinned DeepSeek Harness component behind agent chats,
`apps/host/server/agent/*`) connects MCP tool servers through `@deepseek-ai/dsh-mcp-client` rows in
its generated profile — the browser (`mcp__browser__*`) and the person's own tool servers
(`mcp__custom-*`) — but it has no access to the Strata MCP tools. This task integrates them.

## User stories

1. **Ask about the engine.** As a person in an agent chat, I can ask "Is my model running? How much
   VRAM is it using? What does the log say? How do I point another app at Strata?" and the assistant
   answers using the Strata engine tools.
2. **A switch I control.** As a person, in Settings → Tools I can turn the Strata engine tools on or
   off, and the screen says plainly whether a Strata installation was found (the switch is disabled
   with an explanation when none is).
3. **Manual mode keeps asking.** As a person in Manual mode (the default), I am asked before anything
   changes my engine (start, stop, download-install, speed test); pure reads do not ask.
4. **Plan mode keeps its promise.** As a person in Plan mode, the assistant can look at engine state
   but cannot change it.
5. **Nothing breaks without it.** As a person with the tools off, or with no Strata installation, or
   with no Harness component, agent chats behave exactly as before.

## Acceptance criteria

- A1. With the switch on and a Strata installation found, the agent's next message is offered the
  eight `mcp__strata__strata_*` tools; the chat's tool cards (`agent-tool` frames) render them like
  any connected tool.
- A2. Toggling the switch changes the profile's tools signature, so a running agent restarts with (or
  without) the rows from the next message — the existing Settings → Tools mechanism, no new restart
  path.
- A3. Manual mode: `strata_status`, `strata_models`, `strata_logs`, `strata_connect_info` run without
  a question; `strata_benchmark`, `strata_start`, `strata_stop` ask; `strata_install` asks only when
  `confirm: true` (a call without `confirm` is the tool's plan-only read) or when `cancel: true`.
- A4. Plan mode: the four read-only tools and a `confirm`-less `strata_install` (plan only) run;
  every other `mcp__strata__*` call is refused with the existing Plan sentence.
- A5. When no Strata installation is found, no `mcp-strata` row is wired, the switch shows disabled
  with a plain reason, and no error reaches the chat.
- A6. In the packaged app the server is started exactly the way the host's own control client starts
  it (Control's bundled Python, `--root <install folder> --src <control folder>`, installer-mode
  env), so the tools act on the same installation the app manages.
- A7. Settings → Tools strings exist in all 8 locale catalogs (`tools-<lang>.json`) with matching
  slots; `npm test` in `apps/host` passes, including the existing tools/gate/locale suites.

## Edge cases and exceptions (must be handled or documented in the chat copy)

- **The agent stops the model its own chat runs on.** `strata_stop` unloads a running model through
  `POST /unload`; if that is the chat's own route, later model calls fail with a plain error and the
  person reloads from the app. Manual asks first; Bypass does not. (Optional guard: see Open
  Questions.)
- **Packaged app: `strata_start` cannot work.** The install folder has no `.venv`/`serve/` layout
  (models start via Control's `strata runtime start`); the tool answers its own plain error
  ("Strata's Python environment (.venv) is missing…"). The chat copy for this feature should steer
  installs/starts to the app's Download/Load buttons in the packaged app. `strata_install` DOES work
  packaged (same machinery as the Download button), but the app's job card does not show it — the
  chat's tool card does.
- **Two MCP server instances.** The host's control client and the harness row are two
  `strata_mcp.py` processes sharing `.strata-mcp/` state. Installs/starts are guarded by the shared
  job files ("an install is running"), so a UI download and an agent install cannot both run; the
  guard is file-based, not a cross-process lock (tiny race window accepted and documented).
- **Tool call time.** `strata_start` waits up to `wait_seconds` (default 50 s, max 600) and
  `strata_benchmark` takes 10–60 s; a harness-side MCP timeout ends the call, the engine keeps
  loading, and the next `strata_status` shows the truth. No code change planned.
- **Token cost.** Eight verbose tool schemas (~1–2K tokens) join every agent chat's context while
  enabled; the existing context-pressure/compaction machinery absorbs this.
- **Name collision.** A model's own MCP server (native model settings) named exactly `strata` would
  collide with the built-in row's id `mcp-strata`; the built-in row wins and the person's server is
  skipped with the existing skipped-server notice.
- **API-route chats.** The tools manage the local engine regardless of which model route the chat
  runs on — intended.
- **Bypass mode** stays "full access without prompts": the agent may stop or install without asking.
  Documented consequence, unchanged behaviour.

## Out of scope

- No changes to `serve/mcp.py` (the model's own MCP-client feature) or to the `strata_mcp: true`
  opt-in of the direct chat path.
- No new tools, protocol changes or safety-rule changes in `tools/strata_mcp.py` in v1.
- The app's own Download/Load flow remains the primary install/start path; the agent's tools are an
  additional way, gated as above.

## Second integration: the engine's own chat (added after owner review)

The owner wants BOTH harnesses served: keep the DSH host integration above, and also offer
`tools/strata_mcp.py` **by default** in the Strata engine's own McpHub (`serve/mcp.py`), so the engine's
web page (and any client that opts in with `strata_mcp: true`) can call the Strata tools without the
person configuring `mcp_servers`.

**User stories**

6. As a person chatting on the engine's web page, I can ask "is Strata running, what is installed,
   what do the logs say, how do I point another app at it?" and the model answers natively, with no
   configuration.
7. As a person, I am protected from the chat harming itself: the engine's chat cannot stop its own
   model, start another one while it is loaded, or run an install under itself.

**Acceptance criteria**

- B1. A server started without `mcp_servers` offers the built-in `strata__*` tools to `strata_mcp: true`
  requests (GET /mcp lists the server; the web Monitor card shows it).
- B2. A person's own `"strata"` entry (any of `mcp_servers` / `mcpServers` / `--mcp-config`, even
  `disabled: true`) suppresses the default — their entry or their opt-out stands.
- B3. `"mcp": {"builtin_strata": false}` in the run config turns the default off.
- B4. With the default active, `strata_stop`, `strata_start` and a confirmed `strata_install` answer a
  plain refusal naming the port and the way out (stop/load/install from the app). Reads, logs,
  benchmark and the plan-only install behave as always.
- B5. A trimmed runtime install without `tools/strata_mcp.py` beside the config starts without the
  default (one log line), exactly like a server that fails to start.
- B6. The DSH integration is unchanged: its row sets no guard env, so the full tool set keeps working
  there (it can manage a Strata that is not running).

**Edge cases specific to this integration**

- The engine's web chat auto-runs MCP tools (no per-call approval) — the guards + the install tool's
  own plan-then-confirm dance are the mitigation; the page's Tools toggle turns MCP off per chat.
- The guards ride one environment name (`STRATA_MCP_OWN_PORT`), read fresh at call time, so they are
  unit-testable and cannot go stale inside a long-lived server.
- A Terminal install that also runs the desktop app can briefly carry several `strata_mcp.py`
  instances (host control client, DSH row, engine hub) — they share `.strata-mcp/` state; the job-file
  guard keeps installs single. Documented, not code.
- The token cost of the 8 tool schemas now also lands in engine chats that opt into MCP; the page's
  Tools toggle is the per-chat off switch.

## Open Questions

1. **Default state of the switch** when a Strata installation is found: ON (my recommendation — the
   tools are local-only and reads are free) or OFF like the browser? ON costs ~1–2K tokens of tool
   schemas in every agent chat.
2. **Plan mode allowance**: I propose Plan may run the four read-only tools (plus a confirm-less
   `strata_install`, which only returns a plan). This carves an exception into the current "Plan
   refuses every connected tool" invariant (tests updated). Keep the invariant instead?
3. **`strata_benchmark` in Manual**: ask (my proposal — it occupies the running model for up to a
   minute) or treat as look-only since it refuses while busy?
4. **Optional guard**: refuse `strata_stop` for the port the chat's own model is served on (the gate
   can read the session's route)? I propose Manual's ask is enough and Bypass stays unchecked.
5. **Expose `strata_install` at all** (a 58–111 GB download the agent may trigger after one
   approval), or ship the read-only set first and add it later?
