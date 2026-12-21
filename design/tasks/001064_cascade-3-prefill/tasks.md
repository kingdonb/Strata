# Implementation Tasks: Cascade-3 Prefill Progress and Prompt STOP Cancellation

Branch from `main` (`1a24be6b4`). Files touched: `engine/src/cascade3/serve/c3_serve_proto.hpp`,
`engine/src/cascade3/c3_main.cpp`, `terminal/serve/cascade3_kind.py`,
`terminal/serve/test_cascade3_kind.py`, `terminal/tests/terminal/test_cascade3_control.py`,
`docs/CASCADE3.md`. Nothing else; zero ggml.

## Engine: protocol header (`serve/c3_serve_proto.hpp`)

- [x] Add `inline constexpr size_t kC3PrefillChunk = 64;` and
      `inline constexpr const char* kC3StoppedErr = "stopped";` in
      `namespace strata::cascade3::serve`.
- [x] Add the pure format helpers `c3_pp_line(done, total, ms, tok_s)` →
      `"PP <done> <total> <ms> <tok_s>"` (`PP %zu %zu %.0f %.1f`) and
      `c3_pp_log_line(...)` → `"[c3] pp: <done>/<total> (<ms> ms, <tok_s> tok/s)"`.
- [x] Extend the prefill-stop contract with the reserved `kC3StoppedErr` mapping in `run_gen`
      (the two `std::function` hooks live on the engines, not in `C3SessionOptions` — the session
      is built after the engines, so `main()` wires them with `set_prefill_hooks`).
- [x] In `run_gen`: when the first (prefill) `step_` call fails with `err == kC3StoppedErr`,
      emit `DONE 0 <pt> <elapsed_ms> 0.00 stopped` via `emit_done(0, pt, C3Finish::Stopped, …)`
      and `fire_gen_done(0, pt, 0.0)` — mirroring the existing post-step stop path (L307-311) —
      instead of `say_err`. Every other failed step keeps printing `ERR`.
- [x] Update the header's grammar/rules comment block (L14-32): mid-request `PP` lines on
      stdout at the chunk cadence, and the prompt-stop rule (a STOP while the prompt is read
      says `DONE 0 … stopped` promptly).

## Engine: prefill hooks + threaded STOP (`c3_main.cpp`)

- [x] Add `set_prefill_hooks(std::function<bool()> stop, std::function<void(size_t,size_t,double,double)> progress)`
      to `CpuEngine` (defaults: never-stop / no-op) and the same to the GPU engine facade class.
- [x] CPU prefill loop (`step_impl`, L710-711): convert to an index loop; every
      `kC3PrefillChunk` tokens fire the progress hook (done, total, elapsed ms, cumulative
      tok/s) and test the stop hook; on stop return `false` with `err = kC3StoppedErr` without
      sampling. CPU-only path; no timing/behavior change otherwise.
- [x] GPU prefill loop (L1903-1906): same per-chunk progress + stop checks between
      `decode_tok_` enqueues; in the abort branch quiesce the stream once
      (`cudaStreamSynchronize`) before returning `kC3StoppedErr`, so the next request's
      `reset_slot_` cannot interleave with enqueued kernels.
- [x] Wire the hooks in both serve paths after the session is constructed:
      `engine.set_prefill_hooks([&session]{ return session.stop_requested(); }, printer)` where
      `printer` writes `c3_pp_line` to stdout (flush) and `c3_pp_log_line` to stderr (flush);
      skip the boundary/completion duplicate when `total % kC3PrefillChunk == 0`.
- [x] Add the shared threaded runner (NemoChonk `nc_main.cpp:225-302` shape, one request at a
      time): stdin reader thread (`STOP` → `session.request_stop()`; `QUIT`/`EXIT` →
      `request_stop()` + enqueue + break; else enqueue; EOF → eof flag), main loop pops and
      calls `session.handle_line()` / exits on `false` or queue-empty+eof, joins the reader,
      returns 0. Replace both `session.run()` calls (CPU L2760, GPU L2687) with it.
- [x] Confirm the decode paths, sampler, DONE format and `on_gen_done` perf line are untouched
      (CPU-only `g++ -O2 -std=c++20 -Wall -Wextra` build clean; no nvcc in this sandbox, so the
      GPU-engine block waits for CI's toolkit compile check).

## Serve kind: no duplicate `--serve` (`terminal/serve/cascade3_kind.py`)

- [x] `engine_args`: return `[str(a) for a in cfg.get("args") or [] if str(a) != "--serve"]`
      (never insert; the caller `StrataEngine.__init__` puts `--serve` first), docstring noting
      the caller adds it (NemoChonk wording).
- [x] Leave `cascade3_fit.engine_args` (setup-side, stores `--serve` in the config) untouched
      (verified: the only spawn path is `StrataEngine.__init__`; retries re-enter it; the two
      `announce=False` callers only diff lists; `setup.py` writes the stored config and stays).

## Tests

- [ ] `serve/c3_serve_proto_test.cpp`:
  - [ ] stopped-prefill mapping: step fails with `kC3StoppedErr` on first call → exactly one
        `DONE 0 <pt> … 0.00 stopped`, no `ERR`, session alive, following GEN works.
  - [ ] exact strings of `c3_pp_line` / `c3_pp_log_line` (progress format).
  - [ ] simulated mid-prefill stop: fake chunked step polling `session.stop_requested()` with a
        helper thread calling `session.request_stop()` → DONE-stopped, then a normal GEN.
- [ ] `terminal/serve/test_cascade3_kind.py`: new case — `engine_args` with `--serve` present
      and absent in `cfg["args"]` returns the list without `--serve` (values still stringified).
- [ ] `terminal/tests/terminal/test_cascade3_control.py` (L57-64): update the expected list to
      `["--pack", "/m/x.c3q", "--ctx", "4096"]`.

## Docs

- [ ] `docs/CASCADE3.md`: short note in the serve/bring-up area — Cascade-3 now emits the
      family's `PP` prefill-progress lines (Monitor live prompt progress) and honors a
      mid-prefill `STOP` at the 64-token chunk boundary; `--serve` is added by the launcher.

## Validation (run in order)

- [ ] `cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure` — all targets green, incl. `c3_serve_proto_test` and `c3_e2e_test`.
- [ ] CUDA compile check where a toolkit exists: `cmake -S engine/src/cascade3 -B build-c3-cuda -DSTRATA_CASCADE3_CUDA=ON && cmake --build build-c3-cuda -j` (skip + say so if no toolkit).
- [ ] `python -m pytest terminal/serve/test_cascade3_kind.py terminal/tests/terminal/test_cascade3_control.py`.
- [ ] `python tools/check_no_ggml.py --sources` clean.
- [ ] `python tools/check --list` reviewed; run the steps the changed folders belong to (`py-serve`, `py-tests`) if the full check is too slow locally, and say which steps were not run.
