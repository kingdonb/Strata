# Design: Remote-Engine Front-End Delegation for the Strata Serve API

## Context: the engine boundary and the three routes

The engine protocol is token-level (`serve/server_parts/engines.py`):
`Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`, plus a bookkeeping
surface (`max_context`, `info`, `alive()`, `batch`). The HTTP layer is on top of a `Service`:

- `svc.prepare(messages, tools, kw, …)` renders + encodes the prompt **locally** (tokenizer +
  template) and checks the context window;
- `svc.run(ids, …)` generates via the engine, parses reasoning/tool-call markup (the local parser),
  and yields an internal event protocol;
- `run_with_mcp(svc, hub, …)` wraps `svc.run` with the MCP tool loop: it appends
  `assistant{tool_calls}` + `role:"tool"` messages to `messages`, re-prepares, and loops
  (`hub.settings["max_rounds"]`, default 8; MCP-named calls are suppressed from the client stream and
  replaced by `("mcp", {...})` events; a round that also contains the client's own tool calls is not
  run — its MCP calls are reported `skipped`);
- the three route handlers turn that protocol into wire shapes:
  `openai_chunks(...)` (accepts a `run=` override — the seam already exists),
  `anthropic_events(...)` (calls `svc.run` directly — needs an additive `run=` parameter),
  and `_responses`'s local `events()` (calls `svc.run` directly — same small seam).

## Decision: delegate at the message level (proxy + orchestrator)

The front-end does **not** render prompts, tokenize, or parse model output. It forwards each client
request to the matching upstream endpoint (`/v1/chat/completions` → upstream chat-completions,
`/v1/messages` → upstream `/v1/messages`, `/v1/responses` → upstream `/v1/responses`), which owns the
real template, tokenizer, reasoning parsing and tool-call parsing, and returns structured
`reasoning_content` / `tool_calls` / content blocks that the front-end maps back into the same
internal event protocol the local pipeline already produces. No prompt is ever rendered twice.

Rejected alternatives:
- *Token-level `RemoteEngine.generate()` re-encoding upstream text with a local tokenizer* — needs a
  raw-prompt endpoint the upstream does not have; forwarding the rendered prompt into the upstream's
  chat API would wrap it in a second template. Broken for real engines.
- *Adding a raw-prompt endpoint to the upstream* — grows the engine/API surface for a need the
  message-level proxy does not have.

The upstream needs zero changes (AC10): it is today's server.

## Components

New module `terminal/serve/remote.py` (sibling of `mcp.py`, `responses.py`, `prometheus.py`;
`server.py` imports it):

- **`RemoteEngine`** — the engine shell for `Service`: `max_context` (from the upstream, 0 until the
  first successful probe), `info` (upstream version/model), `alive()` (cached probe), `batch` (from
  upstream `/props`, default 1), `generate()` raises a clear `EngineDied`-style error ("the engine is
  remote") if ever reached — a bug guard, since remote handlers branch before `svc.run`.
- **Health probe** — `GET <url>/health`, timeout ≈ 2 s, thread-safe cache with a short TTL (≈ 5 s);
  carries reachable?, model, family, max_context, vision, loaded, and the last error text. Data
  routes re-probe when the cache is stale; `/health` serves the cached answer.
- **HTTP client** — stdlib `urllib.request` (the codebase's existing dependency-free choice);
  streaming reads with `response.readline()`; every call sends `Authorization: Bearer <key>` when a
  key is configured.
- **`remote_events(...)`** — the orchestrator/generator yielding the existing event protocol:
  `("event", Event)`, `("mcp", {...})`, `("ping", None)`, `("done", {finish, completion_tokens,
  prompt_tokens})`.

`server.py` changes: argparse (`--engine` choices += `remote`, `--engine-url`, `--engine-api-key`,
env `STRATA_ENGINE_API_KEY`, config key `"remote_url"`), a remote branch in `main()` (build
`Service(RemoteEngine(...), ByteTokenizer(), default template)`, skip engine start/GPU/idle-unload
machinery, start McpHub and `serve()` as usual), the three route branches, and the status-surface
branches listed below. `strata_cli/cli.py`: add `remote` to `serve --engine` choices and pass
`--engine-url` / `--engine-api-key` through into the server args.

## Request flow (remote mode)

1. Client request arrives → existing auth, Host guard, Origin/own-page checks, admission
   (`reserve_inference`) all run unchanged. `check_model` is skipped (the upstream validates and its
   404 is proxied). `with_shared` and the front-end's `sampling_defaults` merge onto the request as
   today (no model-card layer — that is the upstream's job for fields nobody sent).
2. `strata_mcp: true` + local hub + own tools: MCP schemas are injected (OpenAI schemas) exactly as
   in `_openai` today, and `strata_mcp` is **stripped** from the forwarded body (so the upstream's
   own hub never engages).
3. `remote_events` loops (one round when no MCP tools engaged; up to `max_rounds` with the hub's
   skip/limit rules): POST the body to the upstream with `stream: true` internally (even for
   non-streaming clients — uniform cancellation; the existing `openai_collect` / `anthropic_collect` /
   `responses_api.collect` aggregate for non-streaming clients), plus
   `stream_options.include_usage` on the OpenAI leg so real usage arrives.
4. Upstream SSE deltas map to events: `delta.content` → `Event("content")`, `delta.reasoning_content`
   → `Event("reasoning")`, streamed `tool_calls` (OpenAI) / `tool_use` blocks (Anthropic) /
   `function_call` items (Responses) → `Event("tool_start"/"tool_args"/"tool_call")` with
   aggregated `ToolCall`s — the exact protocol `openai_chunks`, `anthropic_events` and the Responses
   assembler already consume.
5. Round end: MCP-named calls are executed locally (`hub.call` with the client cancel event,
   heartbeats via `("ping", None)` while a slow tool runs — same worker-thread pattern as
   `run_with_mcp`), results appended **in the client's dialect** (OpenAI `role:"tool"` +
   `tool_call_id`; Anthropic `tool_result` blocks; Responses `function_call_output` items) and the
   loop continues; the client's own tool calls pass through and end the turn (finish
   `tool_calls`/`tool_use`).
6. `("done", …)` carries the upstream's usage (prompt + completion tokens, summed across rounds), so
   the front-end's metrics record the engine's real numbers.

Anthropic `message_start` needs `input_tokens` before generation: the front-end pre-computes it with
the upstream's `POST /v1/messages/count_tokens` (fast, no generation) — `anthropic_events` gets an
additive parameter for it instead of `len(ids)`.

## Cancellation, heartbeats, stalls

- The existing `_watch_client(cancel)` watch stays. On `cancel.set()`, `remote_events` closes the
  upstream response object from the reader side; closing the socket unblocks the read, and the
  upstream's own disconnect watch then cancels its engine — that close **is** the propagation.
- The upstream read runs on a worker thread feeding a bounded queue; the generator polls the queue
  with a short timeout, checks `cancel` each poll, and yields `("ping", None)` keep-alives while
  nothing arrives (so a long upstream prompt read keeps the client stream alive).
- `engine_silence_s` (the config key that bounds a local engine's silence, default 300 s, 0 = off)
  is honored in remote mode as the idle-read watchdog: no upstream line for that long ends the
  request with a clear 503 (and closes the upstream connection).
- Front-end→upstream timeouts: connect ≈ 5 s; probe ≈ 2 s; status/count_tokens calls ≈ 5 s.
  Generation has no total timeout (the silence watchdog bounds it).

## Honest status surfaces (healthy vs unreachable)

| Route | Engine reachable | Engine unreachable |
| --- | --- | --- |
| `GET /health` (+`/api/health`) | 200 `status:"ok"`, upstream model/family/context/vision | 200 `status:"degraded"`, `engine:{reachable:false}`, model/context `null` |
| `GET /props` | upstream `/props` proxied, `models_autoload:false` overridden | 503 + reason |
| `GET /v1/models` (+`/v1/models/{id}`) | upstream body proxied verbatim | 503 + reason |
| `GET /slots` | upstream `/slots` proxied | 503 + reason |
| `POST /v1/messages/count_tokens` | upstream count proxied (`{"input_tokens": N}`) | 503 + reason |
| generation routes | delegated, real usage | dialect error, 503 before the stream starts / dialect error event after it started |
| `GET /metrics` & `?format=prometheus`, `/metrics/prometheus` | front-end counters (tokens from upstream usage) + `strata_engine_up 1` | still 200, front-end counters, `strata_engine_up 0` |
| `GET /v1/telemetry` | front-end snapshot, `topology.mode:"remote"`, no stages/devices | front-end snapshot with the probe's last error noted |

`/metrics` keeps its front-end-local meaning (requests, admission, disconnects, latencies, token
totals from upstream usage). The front-end never merges upstream exposition lines in v1; the
upstream's own `/metrics` stays scrapeable on the engine host. Never a silent mock fallback: an
unreachable engine cannot be answered from the front-end — every generation route fails loudly.

Local-only routes keep their local meaning in remote mode: web UI, `/mcp`, `/v1/mcp/tools`,
`/v1/mcp/call`, `/settings`, `/config` (as today when no `--config` was given), `/status`,
`/api/requests`, `/api/expert-heat`. Engine-control routes (`/load`, `/unload`, `/v1/load`,
`/v1/unload`, `/v1/vram`, slot save/restore, `/v1/images/generations`) answer 503 with a sentence
naming the engine host (redacted URL). Upstream non-200 answers are proxied with their status and
mapped into the dialect's error shape; upstream transport failures (refused, reset, timeout) become
a 503 "engine unreachable" family of messages with one log line (no key, no userinfo).

## Security and public hygiene

- Upstream key from `--engine-api-key` or `STRATA_ENGINE_API_KEY` only — never accepted from the
  config JSON (AC: secrets stay out of files). Key redaction: any code path that prints the URL or
  an upstream error strips userinfo (`user:pass@` → redacted) and never prints the key; add a test
  asserting the key is absent from `/props`, `/status`, `/config`, health output and captured logs.
- Host-header guard, Origin/own-page checks, front-end API key, admission and drain keep working on
  the front-end unchanged (they are route-level today, not engine-level).
- All new code, tests and docs name hosts as `127.0.0.1`, `localhost`, or DNS-style service names
  (`http://chudmax-engine:8080`) — no RFC1918 literals anywhere.
- The front-end pod needs the repo's `terminal/serve/web` assets for the web UI (deployment note in
  the docs; no code change).

## Test architecture (`terminal/serve/test_remote.py`)

Pattern of `test_mcp.py` / `test_server.py`, one process, no GPU, no pack:

- **Upstream**: a full local server — `Service(ScriptedMockEngine(tok, scripts), ByteTokenizer(),
  ChatTemplate(...))` + `serve(port=0)`; `ScriptedMockEngine` records `cancel` / prompts (subclass of
  `MockEngine`, `delay_s` makes turns cancellable). Started without `--mcp-config` (AC5 proves the
  front-end's MCP never touches it).
- **Front-end**: `Service(RemoteEngine(url=upstream_base, api_key=...), ByteTokenizer(),
  ChatTemplate(...))` + `serve(port=0)`, `hub = McpHub({"fake": {"command": sys.executable,
  "args": [mcp_fake_server.py, ...]}})` for the MCP case.
- Cases: streaming chat; non-streaming chat; Anthropic stream + non-stream; Responses stream +
  non-stream; disconnect mid-stream → upstream's engine observed the cancel; MCP loop end-to-end
  (scripted call → fake-server execution on the front-end → `strata_mcp` chunks → final answer;
  upstream's engine saw no MCP fields); bearer auth happy + wrong-key; unreachable upstream matrix
  (AC7 table); flag/config validation; key-redaction assertions; `strata serve --plan` with
  `--engine remote`.

## Learnings for future agents (codebase patterns found)

- `server.py` is ~9.9k lines; extracted parts live in `serve/server_parts/`, features in sibling
  modules (`serve/mcp.py`, `serve/responses.py`, `serve/prometheus.py`). New feature code goes in a
  sibling module; keep `server.py` edits to wiring.
- The `run=`/events seams on the three routes are the integration point — do not re-implement
  chunk builders; feed them the event protocol (`Event(kind, text, call)`, kinds `reasoning`,
  `content`, `tool_start`, `tool_args`, `tool_call`).
- `strata_cli serve` builds the raw server's argv (`_launch_plan`) — any new server flag needs the
  CLI pass-through there, not just argparse in `server.py`.
- `MockEngine` honors `cancel` between tokens and takes `delay_s`; tests cancel by reading some
  chunks then closing the connection.
- The existing test convention uses loopback `127.0.0.1` with `serve(svc, port=0)` and `urllib`;
  keep new tests in that style. `docs/DETAILS.md` documents the serve API — add the remote mode
  there and a short entry in `docs/FORK.md` (fork addition).

## Implementation Notes (what actually shipped)

- **Final tree (feature branch):** `terminal/serve/remote.py` (new, ~770 lines), `server.py`
  (delegation wiring), `prometheus.py` (`engine_up` row), `strata_cli/cli.py` (`strata serve`
  flags + plan pass-through), `terminal/serve/test_remote.py` (new, 30 tests),
  `docs/DETAILS.md` + `docs/FORK.md` (docs). 4 commits (ac6d1fd6d, f062532c0, 615da3608,
  955a9aab5); open as kingdonb/Strata PR #52.
- **Naming that matters:** the flags belong to `strata serve --profile CONFIG.json` (not
  `strata launch`): `--engine remote --engine-url URL`, `--engine-api-key TOKEN` (env
  `STRATA_ENGINE_API_KEY`, never read from the config file), config key `remote_url`. Prometheus
  exposition name is `strata:engine_up` (colon naming, like the other `strata:` rows); absent
  `engine.engine_up` in local mode emits no sample at all.
- **Hygiene fix found during the sweep:** `_launch_plan` embedded `server_argv` raw in the plan,
  so a `user:pass@` userinfo `--engine-url` would have been printed by `--plan`. Fixed by
  redacting only the plan's copy (`serve.remote.redact`); the real argv keeps the raw URL. New
  test `test_plan_redacts_userinfo_in_the_url` (suite went 29 → 30 tests).
- **Gotchas hit (see also the handoff):** `UpstreamStatus(status, body=None, message="")` is
  status-first (the base `UpstreamError` is message-first); round readers must forward
  `("ping", None)` unchanged; anthropic stop_reason is mapped to the local vocabulary inside
  `_anthropic_round` (`max_tokens`→`length`, `tool_use`→`tool_calls`); `run_them` must accept
  finish `tool_calls`/`function_call`, not only `stop`; the local `anthropic_events` path needs
  the real `ids`/`thinking` (passing `None` there broke ThinkingBudget tests once).
- **Doc placement:** the new section is `### A front-end without an engine (--engine remote)`
  in `docs/DETAILS.md`, between Network access and Connecting apps; `remote_url` also got a row
  in the config-keys table. FORK.md's additions table got the row after the Inkling one.
- **Validation at close:** test_remote.py 30 passed; the 581-test regression set
  (`test_server`+`test_mcp`+`test_responses`+`test_stream_terminal`) and the 106-test set
  (`test_web_api_key`+`test_anthropic_tool_results`+`test_v1_origin`+`test_security`+
  `test_frontend`) passed baseline-identical earlier; RFC1918 grep over all added lines = 0 hits,
  secret-pattern hits are synthetic test values only (negative assertions).
- **Merged:** kingdonb/Strata PR #52 landed on main (merge commit e0a7a7464) with a review fix
  699390ee0: two doc anchors corrected (a heading with em-dashes anchors as `...-engine---engine-remote`)
  and `("serve/remote.py", "urlopen")` added to NETWORK_ALLOWED in
  `terminal/tests/terminal/test_no_acquisition.py`. Learning for future agents: that test
  allowlists every module allowed to open network connections — a new network-using module must
  add itself there with a plain-words reason. After the merge, `test_no_acquisition.py` +
  `test_remote.py` on main = 42 passed (9 subtests).
