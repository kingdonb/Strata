# Requirements: Cascade-3 Wire Concurrent AVX2 CPU-Miss MoE into decode_step

## Background

Part 1 (PR #140, merged) shipped the cleanroom AVX2+FMA+F16C Q4G32 `dot_x4` kernel
(`engine/src/cascade3/quant/c3_q4g32_avx2.hpp`) and the spin-then-park CPU worker pool
(`engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp`), both unused by the engine so far. Part 2
(this task) wires them into `C3GpuEngine::decode_step()`: when a routed expert a token wants
is not resident in the VRAM pool, the CPU pool computes that expert's up/down chain in host
RAM **while** the GPU serves the resident hits and the shared expert — instead of always
stalling the 5.35 MiB PCIe H2D copy upstream in the critical path (PR #131's overlap path).

This mirrors upstream v0.2.37's Universal Concurrent CPU-Miss MoE architecture (the
`STRATA_CPU_EXPERTS` contract in `engine/src/core/cpu_moe_pool.cpp`) for the Cascade-3 GPU
engine, following the agreed architecture with zero extra stream syncs and zero new LRU race
conditions.

## User Stories

1. **As an engine operator** on a card too small to hold all 2944 Q4G32 routed experts
   (the common case: ~500 resident slots on 16 GB), I want missed routed experts computed
   on my CPU cores concurrently with the GPU's hits, so my decode token rate stays higher
   than the PCIe-copy-then-compute path and each token streams less over PCIe.
2. **As an operator with a big card** (all experts fit in VRAM) or a BF16-expert model, or
   who sets `STRATA_CPU_EXPERTS=0`, I want the engine to stay exactly on today's GPU-only
   path with zero worker threads and zero measurable overhead.
3. **As a benchmark maintainer**, I want a `cpu_experts` counter in the `[c3] perf` line so
   I can verify CPU-miss offloading and the reduced `h2d_mib_per_tok` on chudmax.
4. **As an operator tuning behavior**, I want `STRATA_CPU_EXPERTS=N` to pin the worker
   count and repeated misses of the same off-card expert to promote into VRAM after a few
   misses, so a hot working-set shift does not thrash PCIe with one-off cold misses.

## Acceptance Criteria

1. Dormancy — a `C3GpuEngine` stays dormant (0 worker threads spawned, 0 pinned staging,
   today's decode path bit-for-bit) whenever **any** of: `resident_slots_ >= total_experts_`;
   `expert_dtype != Q4G32`; `STRATA_CPU_EXPERTS` parses to off (`0`/`off`/`false`/`no`);
   `lru_.capacity() < E::kTopK`.
2. Activation — otherwise `init()` spawns `min(hardware_concurrency, 8)` threads (explicit
   `N` wins, capped at 16) and allocates only pinned host staging (`h_x_norm_` 10,752 B,
   `h_cpu_moe_out_` 64,512 B) plus 5,888 B of `uint16_t miss_count_[total_experts_]`. No
   extra VRAM.
3. The D2H input piggyback (`h_x_norm_ <- d_x_norm_`) is enqueued on the caller's stream
   before the gate GEMV and completes by the block's **existing** `cudaStreamSynchronize` —
   the change adds zero extra syncs per step.
4. Routing per (block, top-k slot): resident → GPU hit, `miss_count_` reset; non-resident
   with `++miss_count_ < 4` → CPU pool (no LRU eviction, no PCIe H2D); non-resident with
   `miss_count_ >= 4` (or CPU-miss disabled) → existing PR #131 GPU H2D overlap path,
   `miss_count_` reset.
5. CPU-miss experts run via one `cpu_pool_.start_async(...)` for all of the step's CPU
   misses, launched before the GPU enqueue; `cpu_pool_.wait()` runs after the GPU enqueue;
   then one `d_model * sizeof(float)` H2D copy per CPU miss into its `d_moe_obuf_` row, and
   the unchanged `c3_gpu_launch_moe_combine()` finishes the block.
6. Outputs are correct: greedy decode with `STRATA_CPU_EXPERTS=auto` matches
   `STRATA_CPU_EXPERTS=0` token-for-token on the smoke prompts (the routed-expert math
   carries the existing Part-1 Q4G32 CPU-vs-CUDA tolerance).
7. `C3GpuPerfStats` gains `cpu_expert_runs`; the `[c3] perf` line logs it; `expert_misses`
   keeps its acquire-outcome meaning (miss = not resident) while `h2d_bytes` keeps counting
   only PCIe-streamed bytes, so `h2d_mib_per_tok` stays a pure PCIe measure.
8. Validation: CPU cmake+ctest suite passes 100%; `python3 tools/check_no_ggml.py --sources`
   reports 0 problems; the CUDA Docker compile is clean (0 warnings); ONE quick GPU parity
   check per criterion 6 (official multi-round benchmarks run later on chudmax).

## Scope / Non-Goals

- In scope: `engine/src/cascade3/gpu/c3_gpu_engine.{hpp,cu}`, the `[c3] perf` line in
  `engine/src/cascade3/c3_main.cpp`, a small CPU-testable policy unit test, cascade3
  CMakeLists test registration. PR to kingdonb/Strata only, title starting `[Engine]`.
- Out of scope: prefill's expert path (keeps its double-buffered scratch), the other engine
  families (`engine/src/core`, qwen4, nemochonk, …), PCIe-share self-calibration (upstream's
  online calibrator — Cascade-3 uses the fixed hybrid threshold instead), batch/concurrent
  slots, an env knob for the promote threshold (fixed constant 4).

## Open Questions

1. **Perf counter semantics**: I plan to count `expert_misses` for *every* non-resident
   acquire (CPU-run ones included, PCIe bytes only for GPU-streamed ones), so `hit_rate`
   keeps meaning "expert was resident". The alternative is `expert_misses` = GPU-streamed
   only, with CPU misses visible solely via `cpu_expert_runs`. Preference?
2. **GPU parity harness**: for criterion 6/8's one quick GPU check, is there a preferred
   smoke harness/prompt set on chudmax (e.g. a `strata-cascade3 --backend cuda` serve run
   with a fixed prompt vs. an existing ctest-style CUDA test), or should the implementer
   just run the engine binary with a short fixed prompt both ways and diff the token ids?
3. **Auto thread floor**: on a box whose `hardware_concurrency()` is unknown/0, I plan to
   fall back to 1 worker thread rather than going dormant. OK?
