# Design: Cascade-3 Prefill Progress and Prompt STOP Cancellation

## Current shape (verified on `main`, `1a24be6b4`)

```
server.py (StrataEngine)                strata-cascade3 (c3_main.cpp)
  GEN <max_new> ... <ids>  ────────────▶ C3ServeSession::run()      (single thread)
                                          └─ handle_line("GEN …")
                                              └─ run_gen()
                                                  └─ step_(req, {}, first, err)   ← ONE blocking call
                                                      └─ CpuEngine::step_impl / GpuEngine::step
                                                          └─ for (tok : req.prompt) …  ← whole prompt
  STOP                      ────────────▶ (sits unread in the stdin pipe until the request ends)
  ◀────────────────────────────────────  T … / DONE <made> <pt> <pms> <dms> <finish>
```

- `C3ServeSession` (`serve/c3_serve_proto.hpp`) documents its own extension points: a host that
  learns of a STOP another way calls `request_stop()`; a host that owns stdin drives
  `handle_line()`/`handle_eof()` instead of `run()` (header comment, L48-53).
- The family's threaded pattern already exists: `engine/src/nemochonk/nc_main.cpp:225-302` —
  a stdin reader thread + a small command queue; a STOP records against the running GEN and the
  generation loop polls an `is_stopped()` between chunks.
- The family's PP line: `PP <done> <total> <ms> <tok_s>` with `%.0f ms`, `%.1f tok/s`
  (`program/generate.cpp:17850`, `q4lite/q4_serve_batch.hpp:112`). `server.py` reads it in
  `generate()` (L3082-3094) and `_control` (L1860-1863): sets `progress`, `progress_ms`,
  `prefill_tok_s_mean`, resets the silence deadline, and paces the next allowance via
  `PP_SLACK * chunk / rate`. Any PP line also counts as progress in `_drain_control`
  (L1909-1945), so a drain after STOP no longer times out while the engine is winding down.

## Key decisions

### D1 — Progress: two lines per point, one cadence constant

- Add `inline constexpr size_t kC3PrefillChunk = 64;` to `c3_serve_proto.hpp`.
- Format helpers in the header (pure, unit-testable):
  - `c3_pp_line(done, total, ms, tok_s)` → `PP <done> <total> <ms> <tok_s>` (snprintf
    `PP %zu %zu %.0f %.1f`) — the protocol-compatible line, printed to stdout.
  - `c3_pp_log_line(...)` → `[c3] pp: <done>/<total> (<ms> ms, <tok_s> tok/s)` (same numbers,
    `%.0f ms`, `%.1f tok/s`) — the human log line, printed to stderr (where the `[c3] perf:`
    line already goes, `c3_main.cpp:2676`).
- ms is elapsed since the prefill started (steady_clock), tok_s the cumulative mean
  `done / (ms/1000)` — same basis as q4lite.
- Emission points: the engine's prefill loops fire a progress hook after every 64 tokens and
  once at completion (skip the boundary duplicate when `total % 64 == 0`: fire the boundary or
  the completion, not both). Both serve paths (CPU `run_serve_cpu`, CUDA serve) get it.
  Rationale: stdout keeps the protocol channel machine-readable (server.py needs zero changes);
  stderr keeps stdout clean of `[c3]` lines mid-request (today only startup `[c3]` lines share
  stdout, all before INFO).

### D2 — STOP mid-prefill: hooks in `C3SessionOptions`, reader thread in `c3_main.cpp`

- `C3SessionOptions` gains two optional hooks (same pattern as the existing `on_gen_done`):
  - `std::function<bool()> prefill_stop;` — polled by the prefill loop every chunk.
  - `std::function<void(size_t done, size_t total, double ms, double tok_s)> prefill_progress;`
- The engines (`CpuEngine`, `GpuEngine` — both local to `c3_main.cpp`) get a
  `set_prefill_hooks(stop, progress)` setter storing the two `std::function`s (defaults:
  never-stop, no-op), and their prefill loops:
  - CPU (`c3_main.cpp:710-711`): index-based loop; every `kC3PrefillChunk` tokens fire the
    progress hook and test the stop hook.
  - GPU (`c3_main.cpp:1903-1906`): same checks between `decode_tok_` enqueues. After PR #118
    the mid-prompt tokens are enqueue-only (no D2H sync), so the checks are free; the abort
    branch must quiesce the stream once (`cudaStreamSynchronize`) before returning so the next
    request's `reset_slot_` never interleaves with still-running kernels.
- Wiring in both serve paths, after the session is constructed (the flag must exist):

  ```cpp
  c3serve::C3ServeSession session(std::cin, std::cout, opts, step_lambda);
  engine.set_prefill_hooks(
      [&session] { return session.stop_requested(); },   // one flag: STOP, request_stop(), all sources
      [](size_t d, size_t t, double ms, double ts) {     // PP → stdout, [c3] pp → stderr, flushed
          …c3_pp_line / c3_pp_log_line…
      });
  return run_session_with_stop_reader(session);          // replaces session.run()
  ```

- `run_session_with_stop_reader(session)` — one shared helper in `c3_main.cpp`, the NemoChonk
  shape simplified to one request at a time:
  - reader thread: `getline(std::cin)`; `STOP` → `session.request_stop()` (never queued);
    `QUIT`/`EXIT` → `session.request_stop()` + enqueue + break; anything else → enqueue; EOF →
    eof flag + notify.
  - main thread: pop → `session.handle_line(line)` (GEN runs here and blocks; STOP never
    reaches it queued) → `false` (QUIT) → break; empty queue + eof → break. Join the reader
    before returning; exit 0 as today.
  - The session's existing rules carry the semantics unchanged: the idle-STOP drop at the next
    GEN (`handle_line`, L259), the pre-request stop check (L295-298), the between-decode-steps
    check (L335-338). A mid-request QUIT cancels the running request then exits 0 (NemoChonk
    semantics; see Open Questions 2).

### D3 — Mid-prefill abort signaling: reserved error `"stopped"`

- Named constant in the header: `inline constexpr const char* kC3StoppedErr = "stopped";`
  (the word is already a protocol finish name, `c3_finish_name(C3Finish::Stopped)`).
- When a prefill aborts on the stop hook, the engine's `step` returns `false` with
  `err = kC3StoppedErr` (no partial sampling; `cur_pos_`/slot state left for the next request's
  reset to clear, as a failed step already does).
- `run_gen` maps it — instead of the generic ERR — to the same shape the existing post-step
  stop path emits (`c3_serve_proto.hpp:307-311`):
  `DONE 0 <pt> <elapsed> 0.00 stopped` + `fire_gen_done(0, pt, 0.0)`.
  Race-free: only the engine sets the sentinel when its own poll fired; a real failure
  (`token_out_of_range`, `non_finite_logits`, …) still prints `ERR` even if a stop races in.
- Header grammar comment (L14-32) gains: mid-prefill progress `PP` lines on stdout and the
  prompt-stop rule.

### D4 — `--serve` dedupe: strip in the kind, caller adds it

`terminal/serve/cascade3_kind.py::engine_args` follows the NemoChonk pattern
(`nemochonk_kind.py:374`):

```python
def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Return the engine CLI arguments for a Cascade-3 run config (--serve is put first by the caller)."""
    del exe, announce
    return [str(a) for a in cfg.get("args") or [] if str(a) != "--serve"]
```

Verified safe for every consumer: the only spawn path is `StrataEngine.__init__`
(`server.py:1002`, `[exe, "--serve", *args]`), retries re-enter the same constructor
(`server.py:1069,1084-1095`), `mtp_retry_args`/`nodraft_retry_args` return `None` for c3
(no `--draft`/`--mtp` in the list), and the two `announce=False` callers only diff lists.
The setup-written config keeps its stored `--serve` (`cascade3_fit.engine_args` is untouched);
the strip is serve-side only.

### D5 — Decode path unchanged

No edit to any decode loop, the sampler, the 5-field DONE format, EOS handling, or the
`on_gen_done` perf line. The only new stdout lines during a request are `PP` lines from the
prefill phase; the only new DONE case is the mid-prefill `stopped`.

## Alternatives considered

- **Change the `C3StepFn` signature** to carry a stop predicate per call: ripples through both
  engines, `c3_serve_proto_test.cpp` and every future step impl for what two `std::function`
  members express. Rejected.
- **Poll stdin non-blockingly inside the prefill loop** (no reader thread): not portable over
  `std::istream`, duplicates the queue logic the family already solved with a thread. Rejected.
- **Put the reader thread inside `C3ServeSession::run()`**: would change the header's
  single-threaded contract its tests rely on; the header already documents the threaded-host
  mode for the main binary. Rejected.
- **server.py-side workaround** (kill/restart the engine on cancel): heavy, loses the loaded
  model, and the family answer (engine honors STOP) already exists. Rejected.

## Tests

- `serve/c3_serve_proto_test.cpp` (extends the existing cases/helpers):
  1. `DONE 0 <pt> <ms> 0.00 stopped` mapping: a step fn that fails with `kC3StoppedErr` on the
     first call → exactly one DONE-stopped line, no ERR, session stays alive, next GEN works.
  2. Exact strings of `c3_pp_line` / `c3_pp_log_line` (the progress-format check).
  3. Simulated mid-prefill stop: a fake step fn that loops 256 chunks polling the session's
     `stop_requested()` (a helper thread calls `session.request_stop()`), returns
     `kC3StoppedErr` → the DONE-stopped arrives and a following GEN still runs (proves the
     protocol shape `c3_main.cpp` implements).
- `terminal/serve/test_cascade3_kind.py`: `engine_args` strips `--serve` (present and absent
  cases; values still stringified).
- `terminal/tests/terminal/test_cascade3_control.py` (L57-64): expectation updated to the
  stripped list (`["--pack", "/m/x.c3q", "--ctx", "4096"]`).
- The real-engine cadence (emission every 64 in `c3_main.cpp`) is compile-checked and exercised
  by the ctest tree only structurally — no weights exist in CI to drive a real prefill; the
  loop mirrors the tested proto shape. Mark any hardware-only observation accordingly
  (CONTRIBUTING rule).

## Validation

```sh
# CPU tests (no GPU, no toolkit, no network) — the tree's own documented command:
cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && \
  ctest --test-dir build-cascade3 --output-on-failure
# CUDA compile check only where the toolkit exists (CI's cuda-compile step; not on this sandbox):
#   cmake -S engine/src/cascade3 -B build-c3-cuda -DSTRATA_CASCADE3_CUDA=ON && cmake --build build-c3-cuda -j
python -m pytest terminal/serve/test_cascade3_kind.py terminal/tests/terminal/test_cascade3_control.py
python tools/check_no_ggml.py --sources
```

## Learnings for the next agent

- `C3ServeSession` is deliberately single-threaded; the threaded-host mode (reader thread +
  `handle_line`/`request_stop`) is the header's documented extension point, and NemoChonk's
  `nc_main.cpp` `run_serve` is the reference implementation to copy from.
- The PP line is the family's cross-engine progress contract; `server.py` parses it generically
  (no per-kind work) in both `generate()` and `_control`, and treats any line as drain
  progress — so emitting PP from a sibling engine needs no server.py change.
- `--serve` ownership: kind builders must NOT include `--serve` in the args they return;
  `StrataEngine.__init__` adds it at spawn. NemoChonk strips it; Cascade-3's kind must too.
  Setup-side `cascade3_fit.engine_args` legitimately stores `--serve` in the config.
- The `[c3]` runtime lines (perf, pp) go to stderr; only startup `[c3]` lines share stdout, and
  only before the INFO banner. Keep mid-request stdout protocol-clean.
- PR #118 made GPU prefill tokens enqueue-only (no D2H sync before the last token) — host-side
  per-token checks there are free, but an early exit must sync the stream once before handing
  the slot to the next request.
- c3 has no standalone serve e2e with real weights in CI; protocol behavior is pinned by
  `c3_serve_proto_test.cpp` (fake step fns), the same seam this PR extends.
