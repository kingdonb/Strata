# Design: M2 Validation Session #4 (the three merged fixes on post-toolchain main)

## Deliverable and home

The card anchors hypotheses, gates and evidence; the owner (with gemini/agy following) executes the
hardware steps on the M2. The session's home is the in-repo archive under the #26-amended form:
`docs/m2-sessions/2026-10-25-session-4/` — runbook, results table, gate outputs, telemetry lines, engine
log (gzipped over ~256 KiB), never an API key. Base: `main` @ `af38e089`, the first main carrying all of
this week's fixes together. Not a benchmark cycle: no re-baselines, no new matrices; a FAIL captures its
artifacts and stops — the diagnosis is a follow-up ticket.

## The three hypotheses and where each gate lives in the code (verified on `af38e089`)

- **H1 — the 4K+ prompt Metal fix (PR #22, merge `9e52cbad`, fix `986064ec`) still holds.** The fix forces
  `k = 0` under `#if defined(STRATA_GPU_METAL)` at `src/program/generate.cpp:15390` (the prompt path's
  expert-cache loan block), so on Metal the run prints `prompt path allocates its own buffers (no cache
  slots to borrow)` and the refill into given-back allocations (`fill_slot_queued`,
  `generate.cpp:15450`, its abort line at `:15451`) can never fire. Gate: a 4,201-token prompt (> 4,096;
  the pre-toolchain validation's size) through live prefill/decode via the recorded bench tool
  (`tools/qwen35/q36_prefill_bench.py`, the runbook's §3 S2 form), then four zero-count greps plus the
  fix's own line ≥ 1 in `engine-prefill-512.log`. Instrument seat: the tool drives the engine's `--serve`
  line protocol directly — same `generate.cpp` prompt path the fix guards; no server in the loop.
- **H2 — the rootless Apple-Silicon thermal telemetry (PR #24, merge `0a3027a6`; reader `1710a845`,
  HID dictionary lifetime `9413e02c`, truthful note `bb3e2304`) renders in the interactive monitor during
  a sustained decode.** Reading path on the M2 (one GPU): `serve/telemetry.py` `_AppleSiliconThermal`
  (IOHIDEventSystemClient, rootless, `tdie`/`tdev` names, 10–125 °C plausibility band) → `_Metal.read()`
  `temp` → the sampler's 1 s `gpu_temp` → `/v1/telemetry`'s single-device row (`devices[0].temp`, the
  single-GPU fallback built in `strata_cli/client.py` from `hardware.gpu_temp`) → the monitor's Overview
  GPU-temperature tile (60-sample sparkline, `strata_cli/overview.py`) and the Hardware view's
  `temp C` card row (`strata_cli/dashboard.py`). Gate: ≥ 3 temp-bearing samples inside a streaming-decode
  window, the monitor rendering captured (screenshot; `tmux capture-pane -p` text where available), the
  truthful `gpu_note` line (`hardware_static.gpu_note` on `/metrics`) captured. The monitor itself runs
  from the packaged bundle via PR #24's schema-6 import fix (`1ff83498`) — the same PR's ride-along.
- **H3 — the stabilized lifeline watcher (PR #25, merge `73f652a2`, fix `455c3276`) ends engine children
  under a hard server kill.** On macOS the mechanism is the portable watcher (`serve/lifeline.py`:
  a `python -S -c` process holds a pipe to the server; EOF → identity check (start time only — PR #25
  dropped the racing state letter) → SIGTERM, 10 s, SIGKILL). The server under `strata launch` is the
  managed runtime host's child (`python -m serve.server`, `strata_control/runtime.py:863`); the engine is
  the server's child via `lifeline.popen` (`serve/server.py:93`). Gate: `kill -9` the `serve.server` PID
  mid-decode; at +15 s no `serve.server`, no `build-metal/strata`, no `import os, signal` process (child
  gone, no orphan, watcher exited clean), the host stopped with its server, the port closed.

## The seats and the sequence

Terminal seat throughout (the TUI `strata launch` opens is H2's interactive monitor; the server it starts
is H3's kill target; the app is not used — recorded as such, no empty app-diagnostics file). Sequence:
S0 state → S1 build + compile test → S2 (H1, server not yet started — one engine at a time on 24 GB) →
S3 (H2: launch + sustained decode + capture) → S4 (H3: kill mid-decode) → S5 state after + results fill +
the `mkdir -p` capture. Clock ≈ 60–75 min, hard stop start + 120 min.

## Recorded before the sitting (sandbox pre-gates, 2026-10-25)

On this base, in the Helix Linux sandbox: `serve.test_lifeline` 6/6 (the portable-watcher path — PR #25's
own instrument), `serve.test_server.MacTelemetry` 5/5 (`test_thermal_reading_apple_silicon` — the reader's
plumbing, fake reader + IOREG fixture), and the fix-in-tree static check (labeled static analysis). They
prove the wiring on main; the hardware gates are the sitting's S2–S4. Files:
`docs/m2-sessions/2026-10-25-session-4/gates/pregate-*.txt`.
