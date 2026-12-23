# Design: Cascade-3 CUDA serve prefill in 1,024-token chunks (opt-in)

## 1. Current state (verified on `main`, commit 5f91acda9)

The chunk is fixed at 512 by three compile-time constants that must agree, and today they are
coupled by hand:

- **Serve loop**: `kC3ServePrefillChunk = 512` (`c3_main.cpp:2368`), read at three sites —
  the streaming serve (L2854), `--prefill-parity` (L3039) and `--path-parity`'s chunked pass
  (L3291). Each takes `min(kC3ServePrefillChunk, prefill_chunk_cap_)`; the streaming serve
  additionally clips every chunk to the checkpoint grid (`take = min(chunk, grid - i % grid)`,
  L2874).
- **Engine**: `kC3GpuPrefillMaxTokens = 512` (`gpu/c3_gpu_engine.hpp:563`); init computes
  `max_chunk_ = min(512, kC3GpuPrefillScratchBudget / kC3GpuPrefillPerTokenScratch)` — budget
  192 MiB / 338,788 B per token = 594, so the 512 constant binds (`c3_gpu_engine.cu:2136-2141`)
  — and allocates the chunk scratch once: `max_chunk_ × 338,788 B` = 165.4 MiB at 512,
  330.9 MiB at 1024. The bridge exposes the cap post-init (`c3_gpu_bridge_prefill_chunk_max`,
  read into `prefill_chunk_cap_` at `c3_main.cpp:4185`).
- **Pool sizing**: `kGpuScratchBytes = 240 MiB` (`c3_main.cpp:2362`) is the estimate c3_main
  subtracts from measured free VRAM in `compute_resident_slots` (L4132-4136) before sizing the
  expert pool, and passes to `c3plan::largest_holdable_tokens` (L4154). Its parts: 165.4 MiB
  chunk scratch + 74.6 MiB step scratch + 4 MiB cuBLAS workspace + margin.
- **The printable plan line** (`plan_line`, `c3_main.cpp:563-574` → `c3plan::plan_c3_memory`)
  subtracts only the 512 MiB `vram_reserve_bytes` from a nominal card; it ignores the scratch
  entirely. The engine's real pool (`compute_resident_slots`) does subtract it.
- PR #182's uncommitted patch (the measured +9.6%/+12.4%, −82 slots) changed all four
  constants: budget 192→384 MiB, `kGpuScratchBytes` 240→432 MiB, both max-tokens → 1024.

The startup order the design must fit: `compute_resident_slots` (L2690) → `init_engine`
(L2691) → the bridge init takes `C3GpuConfig` by value, so a new config field needs no bridge
signature change.

## 2. The chunk plumbing (one ask, validated once)

- `Args` gains `int prefill_chunk = 512;`. Parse: `--prefill-chunk N` and
  `STRATA_C3_PREFILL_CHUNK` (read in `parse_args`, flag wins, precedent
  `STRATA_C3_CUDA_GRAPHS`). Only 512 and 1024 pass; anything else is a parse error naming the
  allowed values.
- `gpu::C3GpuConfig` (`gpu/c3_gpu_engine.hpp:101-112`) gains
  `int prefill_chunk_tokens = 512;` — set from the parsed ask at both `init_engine` call
  shapes. No bridge signature change (gcfg already carries the config).
- Engine init (`c3_gpu_engine.cu:2136-2141`) replaces the constant-and-budget pair with the
  ask: `max_chunk_ = clamp(cfg_.prefill_chunk_tokens, 1, kC3GpuPrefillMaxTokens)` where
  `kC3GpuPrefillMaxTokens` becomes **1024** (the largest allowed ask — the clamp is the
  engine's guard, the parse is the user's). The 192 MiB `kC3GpuPrefillScratchBudget` is
  retired: it existed to cap a constant ceiling, and the ceiling is now explicit and
  accounted for in the pool sizing. The chunk scratch allocates `max_chunk_ ×
  kC3GpuPrefillPerTokenScratch` exactly as today, just sized by the ask.
- `c3_main.cpp` replaces `kC3ServePrefillChunk` with a member `serve_prefill_chunk_` set right
  after `init_engine` returns: `min(ask, prefill_chunk_cap_)`. The three chunk sites read the
  member. The grid clip (L2874) is untouched; with 1024 every chunk but the tail lands on the
  grid naturally, as 512's do today.

## 3. Scratch sized from the chunk (one formula, both sides)

One inline helper beside the per-token constant in `gpu/c3_gpu_engine.hpp`:

```cpp
// The serve's scratch estimate for a chosen chunk: the chunk scratch plus the fixed part
// (step scratch + cuBLAS workspace + margin).  512 -> exactly today's 240 MiB.
inline constexpr uint64_t kC3GpuServeFixedScratchBytes = (uint64_t)78'198'784;  // 240 MiB - 512*338,788
inline uint64_t c3_gpu_serve_scratch_bytes(int chunk);
```

- `compute_resident_slots` (L4133-4134) and `largest_holdable_tokens` (L4155) call it with the
  parsed ask. The default ask keeps `kGpuScratchBytes`' value exactly (240 MiB), so the
  default pool sizing is byte-for-byte today's; the name `kGpuScratchBytes` goes away in favor
  of the helper (the stale "256-token chunk / 86.7 MiB" comment at L2360-2361 is rewritten
  while touching it).
- The engine's actual chunk allocation and the estimate share `kC3GpuPrefillPerTokenScratch`,
  so plan and engine can no longer disagree about the chunk part.

## 4. The plan prints the truth, and the fallback

- `c3plan::C3PlanInput` gains `uint64_t scratch_bytes = 0;` (0 = today's print — the
  `--plan-only` line and every existing test keep their numbers unless the caller passes a
  chunk). `plan_c3_memory` subtracts it beside the reserve (underflow-guarded), so the printed
  `resident_experts` matches what the engine will really hold for the chosen chunk.
- `plan_line(Args)` passes `c3_gpu_serve_scratch_bytes(a.prefill_chunk)` — for both the serve
  startup and `--plan-only`, so a user can check the cost before serving.
- `compute_resident_slots` implements the fallback: with the ask at 1024, it first plans 1024,
  then the floor check (§5); on a miss it logs one line and re-plans at 512. `init_engine`
  then receives the surviving chunk via `C3GpuConfig`, so engine and pool always agree.
- `largest_holdable_tokens` already takes `scratch_bytes`; it just gets the helper's value, so
  PR #180's "this plan holds prompts to N tokens" line stays correct at 1024.

## 5. The fallback floor (my proposal — see Open Question 1)

Plan both chunks on the measured free VRAM. Allow 1024 only if

```
pool_slots(1024) >= floor_ratio * pool_slots(512),  floor_ratio = 0.90
```

On the sandbox's stock 20 GB the measured cost is −3.2% (allowed); the room-limited 16 GB
shape loses ~2.6% (allowed); a card where the extra 165.4 MiB eats 10% of the pool falls back.
On a fall-back the serve prints one line, e.g. `gpu: --prefill-chunk 1024 would leave the
expert pool at 1,203 slots (512's plan holds 1,336); serving with 512`. Never a startup
failure: the floor check runs before `init_engine`, and a 512 plan that does not fit is
today's existing failure mode, not this option's.

## 6. What stays exactly as it is

- `kC3CheckpointGrid = 1024` untouched (requirement 4 of the ticket).
- No Metal file is touched (`docs/FORK.md` rule; the reviewer builds Metal on a Mac).
- With no flag: `C3GpuConfig.prefill_chunk_tokens = 512`, `max_chunk_ = 512`, allocations and
  order identical, so logits are byte-for-byte `main`'s. The plan line is the one intended
  exception (it now subtracts the 240 MiB).
- The comment in `c3_gpu_cublas_drift_test.cu:37` that names `kC3ServePrefillChunk` is updated
  if the constant is renamed away.

## 7. Validation (policy §3 — C++/CUDA change; skip the Python suite)

1. `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake
   --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3
   --output-on-failure` — includes the extended `c3_memory_plan_test`.
2. `python3 tools/check_no_ggml.py --sources` — 0 problems.
3. Docker CUDA compile in `nvidia/cuda:13.0.2-devel-ubuntu24.04`
   (`-DCMAKE_CUDA_ARCHITECTURES=89`; `-Wall -Wextra`); also compile once at `sm_120` for the
   Blackwell release build. Binary + `libcudart/libcublas/libcublasLt/libstdc++` copied to
   `.scratch/cudalibs/`, run directly on the host (`docker run --gpus all` fails under
   rootless Docker; `/dev/nvidia0` is direct).
4. Parity on the sandbox GPU (shared card: `nvidia-smi` gate before every run, never kill a
   foreign process, `timeout` on everything):
   - Default-vs-main dumps: `--path-parity --pack cascade3-q4g32-bf16trunk.c3q
     --parity-tokens-file <ids> --parity-dump-dir D` on `main` and on the branch; byte-compare
     `rows_prefill*` (expect max abs 0).
   - 512-vs-1024: same command with and without `--prefill-chunk 1024` at 4,608 and 32,768
     LCG ids (default seed `0x2545F4914F6CDD1D`, `c3_main.cpp:3031`); report max abs, mean abs
     and top-1 agreement across the two `rows_prefill` dumps.
   - Speed: serve runs, three fresh processes each cell — 512/1024 × 4,608/32,768 ×
     stock/`vram_hog 0 4096 3600` (build from `tools/release_grid/vram_hog.cu`); `STRATA_CPU_EXPERTS=0
     STRATA_CPU_PREFILL_MAX_TOKENS=0`; prefill from the PP lines, decode = first 200 generated
     tokens. Every run reported, none cherry-picked. Reconcile the printed pool slots against
     the scratch delta each time (Open Question 3).

## 8. Implementation notes (what actually happened, 2026-12-23)

- The helper had to be `constexpr`, not merely `inline`: nvcc (C++17 for .cu TUs) rejects a
  static_assert calling a non-constexpr function (`cannot call non-constexpr function`, note
  #2703-D). GCC's host build compiled it fine, so the Docker CUDA build is the one that catches
  this — commit `78ca0e1b9`.
- The plan-line parser grep (reviewer note 1) came back clean: the only `[c3]`-line parser in
  the Python side is `cascade3_host_snap_parity.py`, which parses the unrelated `host_snap hit`
  line. Default plan line numbers: 2,717 (main) → 2,672 (branch default) → 2,641 (1024).
- The 32,768 full-rows dump compare is impossible in this sandbox: the dump mode's host vectors
  (`rows_a` is allocated unconditionally in `path_parity`; rows_b/blocks_a/b under
  `--parity-dump-dir`) are sized n × vocab / n × 53 × d_model, ≈ 89 GB with the 15.39 GiB pinned
  store on a 62 GB box. The OOM killer SIGKILLs at ~45 s (rc=137), twice reproduced — do not
  mistake it for a timeout. What stands in: the no-dump within-run pair (fits; 22 min each at
  32,768) and the serve runs' first-token argmax agreement.
- The 32,768 no-dump `--path-parity` wall time is ~22 min (the sequential decode pass slows
  with position; budget timeout ≥ 1,500 s), and stdout is block-buffered so a killed run's log
  ends at the last flush, not where it died.
- Post-merge re-verification paid off: `origin/main` moved to PR #178 (smaller routed experts)
  mid-task; the docs conflict was two new sections after the same anchor line (kept both), and
  the default-parity dump compare was re-run vs the new main — still byte-identical.
- The speed rows (medians, all runs in docs/CASCADE3.md): 4,608 stock +16.6%, room-limited
  +26.5%; 32,768 stock +14.4%, room-limited +18.9%; decode −0.5%…−1.8% at 1024. The reviewer's
  room-limited question (note 4) answered: 1024 is faster there, not slower.
- The forced fallback demo: `vram_hog 0 13312` → pool 512-plan 138 slots, 1024-plan 107 < 90%
  → the line fires, startup survives, a full GEN completes on the 107-slot pool. The 90% floor
  trips at pool_512 < 310 slots on this card (scratch delta 165.4 MiB ≈ 31 slots).
- Gotcha: the `helix-specs` push chains must run with `cd /home/retro/work/helix-specs` — run
  from Strata, the same chain fetches the fork's stray `helix-specs` ref and rebases the feature
  branch onto it (stopped on conflicts mid-replay). `git rebase --abort` restores the branch
  cleanly; verify with `git --no-pager log --oneline -2` before continuing.
- `.scratch/` tooling for the next ticket: `gen_ids.py` (the LCG recipe), `run_speed.sh` (the
  serve driver: nvidia-smi gate, hog, GEN 200), `cmp_rows.cpp/.cmp_rows` (dump compare),
  `cudalibs/` (branch + main binaries + CUDA 13 runtime libs), `results.md` (the raw numbers).
  All gitignored; recreate from this spec when `.scratch/` is cleaned.

## Notes for the implementer (learnings)

- `.scratch/` is cleaned between sessions: the LCG id generator, the driver and the vram_hog
  binary must be recreated from this spec; record each command in the docs section as you run
  it.
- The parity comparisons ride `--path-parity`'s existing max/mean-abs machinery
  (`c3_path_parity.hpp`); the cross-run dump compare is a tiny `.scratch/` host script, not a
  new engine feature.
- PR #182's docs branch (`feature/001118-cascade-3-cuda-prefill`, commit 831c10e08) carries
  the "Where prefill time goes" section this ticket's section extends; if it has not merged
  when this lands, put the new section after it in the same slot (before "Status") and rebase
  onto `main` — say which commit you rebased onto.
- The docs write-up must state the parity deltas plainly (a 1024-chunk GEMM batches different
  shapes; a small non-zero difference is expected and honest), and end with the plain sentence
  on the default — with the 5060 Ti run explicitly named as the missing input to that decision.
- Size: ~180 changed lines across ≤7 files (`c3_main.cpp`, `gpu/c3_gpu_engine.hpp`,
  `gpu/c3_gpu_engine.cu`, `plan/c3_memory_plan.hpp`, `plan/c3_memory_plan_test.cpp`,
  `docs/CASCADE3.md`, the cublas test's comment) — inside the ticket's budget.
