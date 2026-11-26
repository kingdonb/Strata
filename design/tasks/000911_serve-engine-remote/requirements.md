# Requirements: Remote-Engine Front-End Delegation for the Strata Serve API

## Background

Today `terminal/serve/server.py` is one process that both hosts the HTTP surface (OpenAI
`/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI Responses `/v1/responses`, `/props`,
`/v1/models`, `/slots`, `/health`, `/metrics?format=prometheus`, the web UI, McpHub, Host-header
guard, API keys) and owns the model: `--engine strata` spawns the C++ engine from a run config,
`--engine mock` replays scripted tokens. In a Kubernetes-style split, the GPU host should stay a
plain resident engine server while a small stateless front-end pod serves the whole HTTP surface.

This task adds a third engine mode, `--engine remote --engine-url <http-url>`, where the
front-end keeps every local, stateful capability (web UI, McpHub with its own `--mcp-config`,
Host/Origin guard, auth, admission, metrics) and delegates generation, model identity, props,
slots, token counting and health over HTTP to a resident Strata server (started with
`--engine strata` or `--engine mock`) running at `--engine-url` (for example
`http://chudmax-engine:8080` in Kubernetes, or `http://127.0.0.1:<port>` in tests). Bearer-protected
upstreams are supported via `--engine-api-key` or the `STRATA_ENGINE_API_KEY` environment variable,
and the URL may come from the config JSON (`"remote_url"`). The upstream needs **no changes**: it is
today's server, unchanged.

## User Stories

- As a **platform engineer**, I start a lightweight front-end pod with
  `--engine remote --engine-url http://chudmax-engine:8080` and it serves the full Strata web UI,
  MCP tools and API routes, so clients get one address and the GPU pod stays a plain engine server.
- As a **web-UI user** chatting through the front-end, requests with `"strata_mcp": true` discover
  and execute the front-end's own `--mcp-config` tools, so the GPU host never needs to reach
  cluster-internal MCP Services.
- As an **OpenAI / Anthropic / Responses client**, streaming and non-streaming requests behave
  exactly as against a local engine (including `reasoning_content` and `tool_calls` passthrough and
  real usage numbers), and when I disconnect mid-stream the remote generation is cancelled, so I am
  never billed for orphaned tokens.
- As an **operator** scraping `/metrics?format=prometheus`, I see the front-end's honest counters
  plus an engine-reachability gauge; when the engine is unreachable, `/health` reports degraded and
  `/props`, `/v1/models`, `/slots` and the generation routes fail with clear errors instead of any
  silent mock fallback.
- As a **security reviewer**, I find no RFC1918 LAN IPs or credentials anywhere in the new code,
  tests, docs or log output; the upstream API key is read from a flag or environment variable only
  and is redacted in every echo.

## Acceptance Criteria

- **AC1 — Flag and config surface.** `serve/server.py` accepts `--engine remote`; `--engine-url` (or
  the config's `"remote_url"`) is required with it and must be an `http(s)://` URL. `--engine-api-key`
  / `STRATA_ENGINE_API_KEY` set the upstream bearer token. Engine-side flags that make no sense on a
  front-end (`--gpu`, `--parallel`, `--batch-groups`, `--replicas`, `--split-serve`, `--lazy`,
  `--idle-unload`, `--min-free-vram-mib`, `--before-load`, `--slot-save-path`, `--script*`,
  `--batch-telemetry`) are refused with an argparse error. `strata serve` (strata_cli) accepts the
  same `--engine remote` + `--engine-url` + `--engine-api-key` and passes them through.
- **AC2 — OpenAI parity.** Through the front-end, `/v1/chat/completions` streams and answers
  non-streaming with the same chunk/shape contract as a local server: role chunk, content deltas,
  `reasoning_content` deltas, streamed and collected `tool_calls`, finish reasons, keep-alives,
  `stream_options.include_usage` splitting and `[DONE]`; usage tokens are the upstream's real usage.
- **AC3 — Anthropic parity.** `/v1/messages` streams (`message_start` … `message_stop`, thinking/text/
  tool_use blocks, stop_reason) and answers non-streaming; `input_tokens` in `message_start` is the
  real prompt count (delegated to the upstream's `/v1/messages/count_tokens`); `tool_calls` from the
  client's own tools pass through for the client to answer.
- **AC4 — Responses parity.** `/v1/responses` streams (`response.created` … `response.completed`)
  and answers non-streaming, with output text, reasoning and function calls passing through; usage
  comes from the upstream.
- **AC5 — MCP stays local.** With `strata_mcp: true` on the front-end (which has `--mcp-config`),
  the front-end injects its MCP tool schemas, streams the model's text, executes MCP-named calls on
  the front-end's own hub (rounds bounded by the hub's `max_rounds`, the web app's `strata_mcp`
  event chunks preserved, same skip/limit rules as `run_with_mcp` today) and never forwards
  `strata_mcp` upstream — the upstream runs with no `--mcp-config` and never sees or runs any tool.
- **AC6 — Cancellation and stalls.** A client disconnect mid-stream sets the front-end's cancel
  event, aborts the front-end's upstream HTTP read (closing the connection, which the upstream's
  existing disconnect watch turns into an engine cancel), and ends the client stream with the
  established cancelled shape; while the upstream is quiet the front-end still emits SSE
  keep-alives; an upstream that stops answering for `engine_silence_s` (default 300 s, 0 = off)
  ends the request with a clear error instead of hanging.
- **AC7 — Honest status surfaces.** Engine reachable: `/health` 200 `status: "ok"` with the
  upstream's model/context/vision facts; `/props`, `/v1/models` (list and per-id), `/slots`,
  `/v1/messages/count_tokens` proxy the upstream. Engine unreachable: `/health` still answers 200
  with `status: "degraded"` and `engine.reachable: false`; `/props`, `/v1/models`, `/slots` and
  `count_tokens` answer 503 with a clear reason; every generation route fails with the dialect's
  error shape (OpenAI error body / Anthropic error event / Responses `response.failed`) — never
  fabricated content, never a local mock fallback; `/metrics?format=prometheus` still renders 200
  with the front-end's own counters and `strata_engine_up 0`.
- **AC8 — Auth and hygiene.** Every upstream call carries `Authorization: Bearer <key>` when
  configured; the key never appears in logs, errors, `/config`, `/props`, `/status` or any echo
  (URLs are printed with any userinfo redacted). The front-end's own API-key auth, Host-header guard,
  Origin/own-page checks and admission (`max_queue`, drain) keep working unchanged in remote mode.
- **AC9 — Automated tests.** A new suite (for example `terminal/serve/test_remote.py`) spins up an
  in-process `--engine mock` Strata server as the upstream and an `--engine remote` front-end on
  loopback and verifies: streaming chat, non-streaming chat, Anthropic and Responses streaming +
  non-streaming, client-disconnect cancellation reaching the upstream's engine, the MCP tool loop
  (tool executed on the front-end, results looped, final answer streamed), bearer auth to the
  upstream, and the unreachable-upstream behaviors of AC7. It runs with the existing serve test
  runner and no GPU or pack.
- **AC10 — Zero upstream changes, no regressions.** No file outside `terminal/serve/` (plus
  `terminal/strata_cli/cli.py` flag plumbing and docs) changes engine behavior; existing
  `--engine mock` and `--engine strata` behavior is byte-identical (existing serve suites pass
  unchanged); the mock/strata engines do not grow new endpoints.
- **AC11 — Public hygiene.** The new code, tests, docs and log lines use loopback (`127.0.0.1`,
  `localhost`) or DNS-style host names only — no RFC1918 (10/8, 172.16/12, 192.168/16) addresses —
  and contain no credentials.

## Non-Goals

- Any change to the engine (`--engine strata`) or to the upstream server's routes; the upstream is
  today's server as-is.
- MCP tool loops on `/v1/messages` or `/v1/responses` (local mode does not support them either;
  those routes pass client tools through).
- Logprobs in remote mode (v1 refuses with a clear 400); image generation
  (`/v1/images/generations`) is refused honestly in remote mode rather than proxied.
- Multi-upstream load balancing, upstream-side metrics merging into the front-end Monitor, and
  Kubernetes manifests — possible follow-ups.
- Remote-mode changes to `/load`, `/unload`, `/v1/load`, `/v1/unload`, `/v1/vram` or slot
  save/restore: these control the local engine and are refused with an honest 503 pointing at the
  engine host.

## Open Questions

1. **`/health` when unreachable** — proposed: 200 with `"status": "degraded"` (the front-end process
   is alive; readiness probes can still use the data routes). Alternatives: 503, or a separate
   `/ready`. Which do you want?
2. **Logprobs in remote mode** — proposed v1: refuse with a clear 400 rather than forward (the local
   spelling path has no tokenizer on the front-end). OK, or should they forward when the upstream
   supports them?
3. **`/v1/images/generations` in remote mode** — proposed: refuse with a clear 503 (not in the
   delegated list) rather than proxy to the upstream. OK?
4. **Front-end `aliases`** — proposed: in remote mode `/v1/models` is the upstream's list verbatim
   and the front-end's own `aliases` config is ignored. OK?
5. **`remote_url` only, or also `remote_api_key` in the config JSON?** — proposed: URL yes, key
   never (env/flag only, keeping secrets out of JSON files).
