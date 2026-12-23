# Implementation Tasks: Cascade-3 CUDA serve prefill in 1,024-token chunks (opt-in)

## Setup

- [x] Read `docs/FORK.md` ("Carrying a fix across engines") and the 001118 artifacts: PR #182's
      docs branch (`831c10e08`) and `helix-specs/design/tasks/001118_benchmark-cascade-3-cuda/`.
      PR #182 has merged (`main` = `d99c81fa8`); branch created from it.
- [x] Grep for plan-line parsers (reviewer note 1): nothing in `terminal/`, `tools/`,
      `strata_cli/`, `strata_control/`, `app/` parses the `[c3] PLAN` or "largest prompt"
      lines — only `cascade3_host_snap_parity.py` parses the unrelated `host_snap hit` line.
      Default plan line may start subtracting scratch; before/after numbers go in the PR body.
- [x] Create the feature branch from a fresh `main`; push it empty so early steps land.
- [x] Recreate the scratch tooling under `.scratch/` (LCG id generator for 4,608 and 32,768
      ids, the serve driver, `vram_hog`); record every command in a `.scratch/` log as it runs.
      Pack `cascade3-q4g32-bf16trunk.c3q` downloading from HF (19.5 GiB; disk 119 GB free,
      RAM 49 GB available — the pinned store fits).

## Engine (`gpu/c3_gpu_engine.{hpp,cu}`)

- [x] Raise `kC3GpuPrefillMaxTokens` 512 → 1024 with a comment naming it the largest allowed
      ask (the parse validates 512/1024; this clamp is the engine's guard).
- [x] Retire `kC3GpuPrefillScratchBudget` (192 MiB) and its cap logic; add
      `kC3ServeFixedScratchBytes` (78,198,784 B) and `c3_gpu_serve_scratch_bytes(int chunk)`
      next to `kC3PrefillChunkScratchPerToken` — both in `plan/c3_memory_plan.hpp` (one
      source; the plan test pins the values CPU-side too).
- [x] Add `int prefill_chunk_tokens = 512;` to `C3GpuConfig` (from
      `plan::kC3PrefillChunkDefault`).
- [x] In init, set `max_chunk_` from the config ask (clamp 1..1024) and size the chunk scratch
      from it; keep the allocation path otherwise identical.
- [x] Reviewer note 2: `static_assert`s in `gpu/c3_gpu_engine.hpp` pin scratch(512) = 240 MiB
      and scratch(1024) − scratch(512) = 512 × per-token, plus the same pins in the plan test.

## Serve (`c3_main.cpp`)

- [x] Add `Args.prefill_chunk` (default 512), `--prefill-chunk` parse + usage text, and the
      `STRATA_C3_PREFILL_CHUNK` env read (read first, flag wins; reject other values).
- [x] Pass the ask into `C3GpuConfig` at all four `GpuEngine` constructions; set
      `prefill_chunk_serve_` (ask after the fallback, capped post-init) and use it at all
      three chunk sites. Rewrote the stale comment block (the 86.7 figure was the old
      256-token chunk in decimal MB).
- [x] Replace `kGpuScratchBytes` at `compute_resident_slots` and `largest_holdable_tokens`
      with `c3plan::c3_serve_scratch_bytes(...)`.
- [x] Implement the fallback inside `compute_resident_slots`: plan 1024, floor check
      (pool(1024) ≥ 90% of pool(512), `plan::pick_prefill_chunk`), one clear log line on
      fallback, re-plan at 512. Never fails startup from this option.

## Plan (`plan/c3_memory_plan.{hpp,test.cpp}`)

- [x] Add `uint64_t scratch_bytes = 0;` to `C3PlanInput`; subtract it beside the reserve in
      `plan_c3_memory` (underflow-guarded); pass it from `plan_line(Args)` for serve and
      `--plan-only`.
- [x] Extend `c3_memory_plan_test.cpp` (`test_chunk_scratch`, 12 checks): scratch pins, plan
      accounting (2,592 kept at scratch 0, the 512/1024 losses), the underflow guard, and
      the fallback picker (stock passes, starved fires, exact 90% floor holds).
- [x] CPU CTest: 18/18 passed (`.scratch/build-c3`, Unix Makefiles — host ninja is the venv
      shim; the plan test's 12 new checks all ok). Cleanroom: 0 problems. Commit `8c1302796`
      pushed (+214/−60 across 6 files; docs is the 7th).

## Validate (policy §3; skip the Python suite)

- [x] CMake + CTest for `engine/src/cascade3` — all green; `python3 tools/check_no_ggml.py
      --sources` — 0 problems. (Host CPU build: Unix Makefiles, 18/18 ctest.)
- [x] Docker CUDA compile at `sm_89` **and** `sm_120` (`nvidia/cuda:13.0.2-devel-ubuntu24.04`,
      CMake's `-Wall -Wextra`), both rc=0; binary + cudart/cublas/cublasLt/libstdc++ staged in
      `.scratch/cudalibs/`. One fix on the way: `c3_serve_scratch_bytes` had to be `constexpr`
      for the header's static_asserts under nvcc (commit `78ca0e1b9`).
- [x] Default parity: `--path-parity --parity-dump-dir` on `main` and on the branch,
      4,608-token LCG ids; byte-compare the dumps, report the command and max abs (expect 0).
      **All 4,609 rows byte-identical on both paths (max abs 0, top-1 agreement 1.0).**
- [x] 1024 parity: 512 vs 1024 dumps at 4,608 and 32,768; report max abs, mean abs, top-1
      agreement. **4,608: 8.107 / 0.0755 / 93.0%. 8,192 (the sandbox RAM ceiling for dumps): 7.574 /
      0.0821 / 91.6%. 32,768 full-rows dumps do NOT fit (host vectors + 15.4 GiB store ≈ 89 GB > 62 GB
      RAM; OOM SIGKILL at ~45 s, twice reproducible) — the 32,768 story is the within-run pair (512:
      7.772/0.1386; 1024: 8.641/0.09426, same envelope) + the first-token argmax agreement (1758 =
      1758, stock and room-limited) from the serve runs. Cross-chunk diff does not accumulate along
      the prompt and is the same order as the within-run chunked-vs-sequential delta (6.3-8.6).**
- [x] Speed matrix: 3 fresh runs per cell (512/1024 × 4,608/32,768 × stock/room-limited),
      prefill + decode (first 200 tokens); `nvidia-smi` gate before each, `timeout` on
      everything, model loaded only while measuring. Every run reported. **Prefill medians:
      4,608 stock 5,374 → 4,608 ms (+16.6%); 4,608 room-limited 6,572 → 5,197 (+26.5%); 32,768 stock
      71,993 → 62,913 (+14.4%); 32,768 room-limited 80,770 → 67,920 (+18.9%). Decode 0.5-1.8%
      slower at 1024 (pool 31 slots smaller). 1024 faster on prefill in all four cells.**
- [x] Reviewer note 3: the fallback line shown firing live (`vram_hog 0 13312`: "--prefill-chunk
      1024 would leave the expert pool at 107 slots (512's plan holds 138); serving with 512") —
      startup survived and the serve completed a full GEN on the 107-slot pool. Why 90 stated in
      the docs (measured cost ~2-3% of the pool; 3× headroom).
- [x] Reviewer note 4: room-limited rows measured — 1024 is FASTER there (+26.5% / +18.9%),
      not slower; said plainly in the docs.

## Docs and PR

- [x] `docs/CASCADE3.md`: section "Serving prefill in 1,024-token chunks, opt-in (2026-12-23)"
      after "Where prefill time goes" — tables (speed all runs, decode, parity, plan-line
      before/after), machine + commands, the fallback demo + why-90, the plain default sentence
      (no default change here), the not-run list (commit `0fc38757c`).
- [~] Push the branch, merge `main` (say which commit), propose the PR titled
      `[Engine] Cascade-3 CUDA: serve prefill in 1,024-token chunks (opt-in)`; body uses
      `.github/pull_request_template.md` verbatim with the run/no-run lists (not run: RTX 5060
      Ti, Metal). **Done: merged `origin/main` @ `186f13ee8` (PR #178) as `969aa906d` (docs
      conflict kept both sections), rebuilt (ctest 18/18, cleanroom 0, Docker sm_89 rc=0),
      re-verified default parity vs the NEW main byte-identical, re-ran one speed cell
      post-merge (+18.4% prefill, decode −1.3% — story holds). Branch pushed; PR proposal
      `prp_01majh245n0q54n9mpqfz8wa8t` awaiting approval.**
