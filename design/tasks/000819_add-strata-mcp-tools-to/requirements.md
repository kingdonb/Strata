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
