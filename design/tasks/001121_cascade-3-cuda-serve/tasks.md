# Implementation Tasks: Cascade-3 CUDA serve prefill in 1,024-token chunks (opt-in)

## Setup

- [x] Read `docs/FORK.md` ("Carrying a fix across engines") and the 001118 artifacts: PR #182's
      docs branch (`831c10e08`) and `helix-specs/design/tasks/001118_benchmark-cascade-3-cuda/`.
      PR #182 has merged (`main` = `d99c81fa8`); branch created from it.
- [x] Grep for plan-line parsers (reviewer note 1): nothing in `terminal/`, `tools/`,
      `strata_cli/`, `strata_control/`, `app/` parses the `[c3] PLAN` or "largest prompt"
      lines — only `cascade3_host_snap_parity.py` parses the unrelated `host_snap hit` line.
      Default plan line may start subtracting scratch; before/after numbers go in the PR body.
- [~] Create the feature branch from a fresh `main`; push it empty so early steps land.
- [ ] Recreate the scratch tooling under `.scratch/` (LCG id generator for 4,608 and 32,768
      ids, the serve driver, `vram_hog`); record every command in a `.scratch/` log as it runs.

## Engine (`gpu/c3_gpu_engine.{hpp,cu}`)

- [~] Raise `kC3GpuPrefillMaxTokens` 512 → 1024 with a comment naming it the largest allowed
      ask (the parse validates 512/1024; this clamp is the engine's guard).
- [ ] Retire `kC3GpuPrefillScratchBudget` (192 MiB) and its cap logic; add
      `kC3GpuServeFixedScratchBytes` (78,198,784 B) and `c3_gpu_serve_scratch_bytes(int chunk)`
      next to `kC3GpuPrefillPerTokenScratch`.
- [ ] Add `int prefill_chunk_tokens = 512;` to `C3GpuConfig`.
- [ ] In init, set `max_chunk_` from the config ask (clamp 1..1024) and size the chunk scratch
      from it; keep the allocation path otherwise identical.

## Serve (`c3_main.cpp`)

- [ ] Add `Args.prefill_chunk` (default 512), `--prefill-chunk` parse + usage text, and the
      `STRATA_C3_PREFILL_CHUNK` env read (flag wins; reject other values with a clear error).
- [ ] Pass the ask into `C3GpuConfig` at `init_engine`; set `serve_prefill_chunk_ =
      min(ask, prefill_chunk_cap_)` after init and use it at all three chunk sites (L2854,
      L3039, L3291). Update the stale comment block at L2360-2376.
- [ ] Replace `kGpuScratchBytes` at `compute_resident_slots` (L4133) and
      `largest_holdable_tokens` (L4155) with `c3_gpu_serve_scratch_bytes(ask)`.
- [ ] Implement the fallback inside `compute_resident_slots`: plan 1024, floor check
      (pool(1024) ≥ 90% of pool(512)), one clear log line on fallback, re-plan at 512. Never
      fail startup from this option.

## Plan (`plan/c3_memory_plan.{hpp,test.cpp}`)

- [ ] Add `uint64_t scratch_bytes = 0;` to `C3PlanInput`; subtract it beside the reserve in
      `plan_c3_memory` (underflow-guarded); pass it from `plan_line(Args)` for serve and
      `--plan-only`.
- [ ] Extend `c3_memory_plan_test.cpp`: scratch accounting (512 → today's numbers with
      scratch passed, 1024's slot count, the underflow guard, and `0` = today's print), plus
      the fallback floor's arithmetic.

## Validate (policy §3; skip the Python suite)

- [ ] CMake + CTest for `engine/src/cascade3` — all green; `python3 tools/check_no_ggml.py
      --sources` — 0 problems.
- [ ] Docker CUDA compile at `sm_89` (and once at `sm_120`), `-Wall -Wextra`; copy the binary
      + runtime libs to `.scratch/cudalibs/`.
- [ ] Default parity: `--path-parity --parity-dump-dir` on `main` and on the branch,
      4,608-token LCG ids; byte-compare the dumps, report the command and max abs (expect 0).
- [ ] 1024 parity: 512 vs 1024 dumps at 4,608 and 32,768; report max abs, mean abs, top-1
      agreement.
- [ ] Speed matrix: 3 fresh runs per cell (512/1024 × 4,608/32,768 × stock/room-limited),
      prefill + decode (first 200 tokens); `nvidia-smi` gate before each, `timeout` on
      everything, model loaded only while measuring. Report every run; reconcile printed pool
      slots against the scratch delta.

## Docs and PR

- [ ] `docs/CASCADE3.md`: short section after "Where prefill time goes" — tables (speed,
      parity, pool), machine + commands, the plain default sentence (no default change here).
- [ ] Push the branch, merge `main` (say which commit), propose the PR titled
      `[Engine] Cascade-3 CUDA: serve prefill in 1,024-token chunks (opt-in)`; body uses
      `.github/pull_request_template.md` verbatim with the run/no-run lists (not run: RTX 5060
      Ti, Metal).
