# Requirements: Cascade-3 Prefill Progress and Prompt STOP Cancellation

One small focused PR on top of `kingdonb/Strata` `main` (which already has PR #118,
skip-prefill-lm_head). Scope: `engine/src/cascade3/` (mainly `c3_main.cpp` and
`serve/c3_serve_proto.hpp`) and `terminal/serve/` (the `cascade3_kind.py` flag builder and
its tests). No unrelated changes, zero ggml.

## Background (verified on `main`, commit `1a24be6b4`)

- The Cascade-3 engine's prompt prefill runs as **one blocking `step_` call** that reads the
  whole prompt token by token (`CpuEngine::step_impl`, `engine/src/cascade3/c3_main.cpp:710-711`;
  GPU loop at `c3_main.cpp:1903-1906`). `C3ServeSession::run_gen`
  (`serve/c3_serve_proto.hpp:283-356`) checks its STOP flag only before/after that call.
- The session is single-threaded (`run()` reads stdin itself, `c3_serve_proto.hpp:271-280`), so
  a `STOP` line written by `server.py` mid-request sits unread in the stdin pipe until the
  entire prefill (and decode) finishes. `server.py` does send STOP (it sets `can_stop` from the
  `READY <ctx> stop` banner, `server.py:1035`, and writes `STOP\n` on cancel,
  `server.py:3122-3127`). Cancelling a long prompt today waits minutes and then does nothing.
- The main engine and q4lite emit prefill progress as `PP <done> <total> <ms> <tok_s>` lines on
  stdout (`engine/src/program/generate.cpp:17850`, `engine/src/q4lite/q4_serve_batch.hpp:112`).
  `server.py` parses that format generically in `generate()` (`server.py:3082-3094`) and
  `_control` (`server.py:1860-1863`) into live Monitor progress (`prompt_read`/`prompt_total`),
  a silence-deadline heartbeat, and chunk pacing. Cascade-3 emits no PP lines today.
- `cascade3_kind.engine_args()` (`terminal/serve/cascade3_kind.py:68-74`) inserts `--serve`
  into the returned list, while the caller `StrataEngine.__init__` spawns
  `[exe, "--serve", *args]` (`server.py:1002`) — so the real command line is
  `strata-cascade3 --serve --serve --pack ...`. The sibling NemoChonk kind instead **strips**
  `--serve` and lets the caller add exactly one (`nemochonk_kind.py:370-374`, docstring:
  "`--serve` is put first by the caller").

## User stories

1. **As a user watching a long Cascade-3 prompt read** (Monitor tab or engine log), I see live
   prefill progress: a `[c3] pp:` log line on stderr every 64 prompt tokens and one at
   completion, plus protocol `PP` lines on stdout that the server's existing parser turns into
   live `prompt_read`/`prompt_total` in `/metrics`.
2. **As a user who cancels a request while a long prompt is being read**, the engine aborts the
   prefill at the next chunk boundary (≤64 tokens later, sub-second on the GPU path) and
   replies `DONE 0 <pt> <ms> 0.00 stopped`, so the slot frees and the next request starts
   immediately instead of after the full prefill.
3. **As a maintainer reading the engine's start log**, I see `--serve` exactly once on the
   spawned `strata-cascade3` command line.
4. **As a maintainer of the tests**, I have unit/harness checks covering the progress-line
   format and the no-duplicate `--serve` args, and the default decode path stays byte-identical.

## Acceptance criteria

1. During prefill, for prompts longer than 64 tokens, stderr shows
   `[c3] pp: <done>/<total> (<ms> ms, <tok_s> tok/s)` at done = 64, 128, … and once at
   done = total; stdout shows the protocol line `PP <done> <total> <ms> <tok_s>` at the same
   points (ms `%.0f`, tok/s `%.1f`, cumulative mean rate — the family's format). A prompt
   shorter than 64 tokens produces only the completion line. Prefill-only requests
   (`GEN 0 prefill=1`) emit the same lines. Both the CPU and the CUDA serve paths emit them.
2. With a GEN running, a `STOP` written to the engine's stdin while the prompt is being read
   ends the request within one chunk: stdout gets `DONE 0 <total> <ms> 0.00 stopped` (no
   `ERR`), the session stays alive, and the next GEN works. A STOP between requests is still
   dropped by the next GEN (unchanged rule). A STOP during decode behaves as today.
3. `cascade3_kind.engine_args(cfg)` returns the config args with every `--serve` removed and
   never adds one (the caller adds it). The spawned command line contains `--serve` once.
   Setup-written configs (which store `--serve` via `cascade3_fit.engine_args`) keep working.
4. New/updated tests pass: C++ `c3_serve_proto_test` cases for the stopped-prefill DONE
   mapping, the PP line format helper, and a simulated mid-prefill stop; Python
   `terminal/serve/test_cascade3_kind.py` covers the strip; the existing
   `terminal/tests/terminal/test_cascade3_control.py` expectation for `engine_args` is updated
   to the stripped form.
5. The decode path is untouched: no changes to decode loops, sampling, or the 5-field DONE
   other than the new stopped-prefill case. `python tools/check_no_ggml.py --sources` stays
   clean.
6. Validation runs: the cascade3 CPU ctest tree (see design for the command), and
   `python -m pytest terminal/serve/test_cascade3_kind.py` plus
   `python -m pytest terminal/tests/terminal/test_cascade3_control.py` (or unittest) pass.
   CUDA compile check only if the toolkit is present on the build machine.

## Non-goals

- No server.py protocol changes: the PP parser and STOP plumbing already exist and are
  engine-agnostic. (server.py appears in scope only because `cascade3_kind.py` lives in
  `terminal/serve/`.)
- No conversation-cache / prefix-reuse (RESUME) emulation, no chunked prefill API rewrite of
  `C3StepFn`, no batch (BGEN) path for Cascade-3, no sampling work.
- No docs beyond a short protocol note in `docs/CASCADE3.md` and the header comment.

## Open Questions

1. **Reader thread in the engine**: making mid-prefill STOP work requires the shipped
   `strata-cascade3` to read stdin concurrently with a running GEN (a small reader thread in
   `c3_main.cpp`, mirroring NemoChonk's `nc_main.cpp:240-278` shape). The request only said
   "check for STOP between prefill chunks in `c3_main.cpp`" — we read that as approving this
   thread (without it, no mid-prefill STOP can ever be observed, because the single-threaded
   session cannot read stdin while a GEN runs). Confirm, or accept a reduced scope where STOP
   is only honored between the session-level steps (which does not fix the long-prompt wait).
2. **QUIT mid-request**: with the reader thread, a `QUIT`/`EXIT` arriving while a GEN runs
   would cancel the running request (finish `stopped`) and then exit 0, matching NemoChonk.
   Today it takes effect only after the request ends. Keep the NemoChonk behavior?
3. **Cadence knob**: is a fixed 64-token cadence fine, or should it be env-tunable (e.g.
   `STRATA_C3_PP_CHUNK`)? The plan assumes fixed 64 per the request, with the constant in one
   place (`c3_serve_proto.hpp`) so a knob is a follow-up.
