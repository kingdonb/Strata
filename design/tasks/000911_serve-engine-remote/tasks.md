# Implementation Tasks: Remote-Engine Front-End Delegation for the Strata Serve API

## remote.py module

- [x] Create `terminal/serve/remote.py`: `RemoteEngine` (bookkeeping surface: `max_context`, `info`,
      `alive()`, `batch`, defensive `generate()` error; health probe with thread-safe TTL cache)
      and the stdlib HTTP client (bearer header, timeouts, SSE line reader, userinfo-redacted URL).
- [x] Implement `remote_events(...)`: per-dialect upstream calls with internal streaming (aggregate
      via the existing collectors for non-streaming clients), upstream deltas → internal event
      protocol, usage capture, keep-alive pings from a worker/queue reader, `engine_silence_s`
      idle-read watchdog, and dialect-appropriate error mapping for upstream non-200/transport
      failures.

## server.py wiring

- [x] Argparse: `--engine` choices += `remote`; add `--engine-url`, `--engine-api-key` (+
      `STRATA_ENGINE_API_KEY` env); read `"remote_url"` from the config; refuse engine-side flags
      (`--gpu`, `--parallel`, `--batch-groups`, `--replicas`, `--split-serve`, `--lazy`,
      `--idle-unload`, `--min-free-vram-mib`, `--before-load`, `--slot-save-path`, `--script*`,
      `--batch-telemetry`) with `--engine remote`.
- [x] `main()` remote branch: build `Service(RemoteEngine(...), ByteTokenizer(), default template)`;
      skip engine start, GPU monitoring, idle-unload/vram/slot-save setup; start McpHub and `serve()`
      as usual; startup banner names the engine host (redacted).
- [x] Route branches in remote mode: OpenAI (`run=` override into `openai_chunks`, MCP injection +
      `strata_mcp` strip), Anthropic (additive `run=`/`input_tokens` parameter on
      `anthropic_events`; `count_tokens` proxied), Responses (`run=` seam in `_responses`'s
      `events()`).
- [x] Status surfaces per the design table: `/health` ok/degraded + `engine` block; `/props`,
      `/v1/models` (list + per-id), `/slots`, `/v1/messages/count_tokens` proxied or 503;
      `/metrics` + Prometheus exposition with `strata_engine_up`; `/v1/telemetry` remote snapshot;
      engine-control routes (`/load`, `/unload`, `/v1/load`, `/v1/unload`, `/v1/vram`, slot
      save/restore, `/v1/images/generations`) refused with a clear 503.
- [x] Metrics/accounting: record upstream usage (prompt/completion tokens per request) into the
      existing `begin_request`/`metrics`/totals flow.

## CLI plumbing and docs

- [x] `terminal/strata_cli/cli.py`: `serve --engine` choices += `remote`; pass `--engine-url` /
      `--engine-api-key` (env fallback) through `_launch_plan`; plan validation for the new flags.
- [x] Docs: `docs/DETAILS.md` section for the remote front-end (flags, config key `remote_url`,
      honesty table, deployment note about `serve/web` assets); short entry in `docs/FORK.md`.
      (duplicate of the item under Docs below — same work, commit 615da3608)

## Tests

- [x] New `terminal/serve/test_remote.py`: loopback upstream (`ScriptedMockEngine` full local
      server) + front-end (`RemoteEngine`); streaming + non-streaming chat parity (shapes, usage,
      `[DONE]`); Anthropic stream/non-stream (count_tokens-delegated `input_tokens`); Responses
      stream/non-stream.
- [x] Tests: client-disconnect mid-stream → upstream engine observed cancellation; silence/timeout
      path (short `engine_silence_s` against a stalling upstream).
- [x] Tests: MCP loop end-to-end with `mcp_fake_server` (tool runs on the front-end, `strata_mcp`
      chunks preserved, `max_rounds`/skip rules hold, upstream saw no `strata_mcp` and has no MCP
      config).
- [x] Tests: unreachable-upstream matrix (health degraded, 503s on props/models/slots/count_tokens,
      dialect errors on all three generation routes, `/metrics` 200 with `strata_engine_up 0`, no
      fabricated content anywhere).
- [x] Tests: bearer auth (env + flag) happy path and upstream-401 mapping; key/userinfo redaction
      assertions; flag/config validation (missing URL, bad URL, conflicting engine-side flags, config
      `remote_url`); CLI `--plan` carries the URL and never the key.
- [x] Run the new suite plus the existing serve suites (`serve.test_server`, `serve.test_mcp`,
      `serve.test_responses`, `serve.test_stream_terminal`, `serve.test_web_api_key`,
      `serve.test_security`, `serve.test_frontend`) and confirm no regressions (581 + 106 passed,
      baseline-identical).

## Docs

- [x] Docs: `docs/DETAILS.md` section for the remote front-end (flags, config key `remote_url`,
      honesty table, deployment note about `serve/web` assets); short entry in `docs/FORK.md`.

## Hygiene sweep

- [x] Grep the new/changed files for RFC1918 literals (`10.`, `172.16`–`172.31`, `192.168.`) and any
      credential-looking strings; fix to loopback or DNS-style names; confirm no key ever reaches a
      log or response body.
