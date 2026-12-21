# Design: Cascade-3 Wire Concurrent AVX2 CPU-Miss MoE into decode_step

## Context (what exists after Part 1)

`C3GpuEngine::decode_step_impl_()` (`engine/src/cascade3/gpu/c3_gpu_engine.cu`, the
`BlockKind::MOE` case, ~L1708-1867) currently: runs the gate GEMV/sigmoid/top-k, syncs once
per MoE block to read `d_expert_ids_` into pinned `h_stage_`, then either the small-pool
inline path (`lru_.capacity() < E::kTopK`) or the PR #131 overlap path: seat misses up front
(LRU `acquire` + `pin_slot`), start the first two 5.35 MiB H2D copies on `h2d_stream_`, run
hits + shared expert while PCIe fetches, run each miss behind its `ev_copy_done_[m & 1]`
event, then `c3_gpu_launch_moe_combine()`.

Part 1 (merged, currently unused by the engine): `C3CpuMoePool` (`gpu/c3_cpu_moe_pool.hpp`,
header-only, std-only, zero CUDA types; `start(n)`, `start_async(jobs, n_jobs, x_norm,
d_model, moe_inter, up_bytes)`, `wait()`; one dispatch in flight; dormant pool runs both
passes serially on the calling thread) and the AVX2 Q4G32 row-tiled GEMV
(`quant/c3_q4g32_avx2.hpp`; `c3_q4g32_gemv_rows_cpu`, fused squared-ReLU).

Shapes: `d_model` 2688, `kMoeIntermediate` 1856, `kTopK` 6, `kNExperts` 128, 23 MoE blocks →
`total_experts_` 2944; Q4G32 expert slot 5,612,544 B; store stride `expert_bytes_`, up
matrix `expert_up_bytes_ = moe_inter * c3_q4g32_row_bytes(d_model)`.

## Wiring (the MOE case, in execution order)

```mermaid
sequenceDiagram
    participant H as Host (decode_step_impl_)
    participant S as caller's stream
    participant P as C3CpuMoePool workers
    H->>S: 1. D2H piggyback h_x_norm_ <- d_x_norm_ (10.75 kB, only if active)
    H->>S: 2. gate GEMV, sigmoid, top-k, h_stage_ D2H, cudaStreamSynchronize (existing)
    H->>H: 3. classify 6 slots: hit / cpu-miss (++miss_count_<4) / gpu-miss (>=4 or reset)
    H->>P: 4. start_async(all cpu misses) — returns immediately
    H->>S: 5. existing GPU enqueue: seat gpu-misses, first-2 H2D, hits, shared, gpu-miss runs
    H->>P: 6. wait() — CPU misses done into h_cpu_moe_out_
    H->>S: 7. per cpu-miss: H2D h_cpu_moe_out_[k] -> d_moe_obuf_ row (10.75 kB each)
    H->>S: 8. c3_gpu_launch_moe_combine (unchanged)
```

1. **D2H piggyback**: top of the MOE case, before the `f32_to_bf16` + gate GEMV —
   `cudaMemcpyAsync(h_x_norm_, d_x_norm_, d_model * sizeof(float), D2H, stream)` guarded by
   `cpu_miss_active_`. It reads the exact FP32 `d_x_norm_` the Q4G32 CUDA GEMV reads
   (`run_expert_k` feeds `d_x_norm_` directly, no BF16 cast on the routed path), and it
   completes before the block's existing sync (stream order) → zero extra syncs.
2. **Classification** (replaces the overlap branch's first loop when active; the two
   branches and all existing loops stay byte-identical when dormant):
   - resident (`lru_.slot_of(gid) >= 0`): `acquire` + `pin` as today, `++expert_hits`,
     `miss_count_[gid] = 0`.
   - else if `++miss_count_[gid] < kPromoteThreshold` (4): a **cpu-miss** — no LRU touch, no
     H2D; `++perf_.expert_misses; ++perf_.cpu_expert_runs`.
   - else: `miss_count_[gid] = 0`, a **gpu-miss** → the unchanged seat/pin/copy machinery
     over the reduced miss list.
   The route kernel guarantees the six ids distinct (comment at c3_gpu_engine.cu L1721), so
   each `(k, gid)` is one classification.
3. **Pool launch before GPU enqueue**: build `C3CpuExpertJob` per cpu-miss —
   `expert = h_expert_store_ + gid * expert_bytes_`, `out = h_cpu_moe_out_ + k * d_model` —
   then one `cpu_pool_.start_async(jobs, n_cpu, h_x_norm_, d_model, E::kMoeIntermediate,
   c3_q4g32_row_bytes(d_model))`.
   **Trap**: `up_bytes` is the up matrix's *row* size (`c3_q4g32_row_bytes(2688)`), NOT
   `expert_up_bytes_` (which is `moe_inter` rows) — the pool computes the down-matrix offset
   as `moe_inter * up_bytes`.
4. **wait() after all GPU enqueue**, then one H2D `d_model * sizeof(float)` per cpu-miss
   into `d_moe_obuf_ + k * d_model`, then the unchanged combine. The routing-weight multiply
   stays on the GPU in the combine kernel, matching the pool contract.

**Staging-buffer safety across the 23 MoE blocks per step** (why single buffers suffice):
`h_x_norm_`/`h_cpu_moe_out_` are written by workers only during a dispatch, and every
dispatch's `wait()` returns before the next MoE block's enqueue. The next block's D2H
overwrite is itself stream-ordered behind the previous block's H2D copies, and the next
block's existing `cudaStreamSynchronize` (h_stage_ readback) completes them before the next
`start_async`. The pool's one-dispatch contract plus the existing per-block sync make this
safe with no double-buffering and no new syncs.

## Changes per file

- `gpu/c3_gpu_engine.hpp`
  - Non-CUDA (CPU-checkable) section: `enum class C3CpuExpertsMode { Auto, Off, Fixed }`,
    `c3_parse_cpu_experts_env(const char*)` (upstream `parse_cpu_experts_env` contract:
    unset/`''`/`auto`/`default` → Auto; `0`/`off`/`false`/`no` → Off; integer → Fixed;
    garbage → Auto), `c3_cpu_miss_default_threads()` = `min(hardware_concurrency, 8)`, ≥ 1,
    `c3_cpu_miss_active(env, resident_slots, total_experts, dtype, pool_slots)`, and
    `kC3CpuMissPromoteThreshold = 4`. New `uint64_t cpu_expert_runs = 0` in `C3GpuPerfStats`
    (plain struct; crosses the bridge verbatim — no bridge signature change).
  - CUDA section: `#include "c3_cpu_moe_pool.hpp"`, members `C3CpuMoePool cpu_pool_`,
    `float* h_x_norm_`, `float* h_cpu_moe_out_`, `std::vector<uint16_t> miss_count_`,
    `bool cpu_miss_active_`, `int cpu_miss_threads_`; accessors
    `cpu_miss_active()/cpu_miss_threads()` for the startup log.
- `gpu/c3_gpu_engine.cu`
  - `init()` (after `lru_.reset`, where `resident_slots_`/`total_experts_` are known): parse
    env, compute active; when active `cudaHostAlloc` the two staging buffers (tracked in
    `pinned_bytes_`), `miss_count_.assign(total_experts_, 0)`, `cpu_pool_.start(threads)`.
  - `destroy()`: `cpu_pool_.start(0)` (joins; never a dispatch in flight outside
    decode), free both staging buffers, clear `miss_count_`, reset flags.
  - `decode_step_impl_()` MOE case: the 8-step wiring above. The `lru_.capacity() <
    E::kTopK` inline branch and every dormant loop stay untouched.
- `c3_main.cpp`: `[c3] perf` line gains `cpu_experts=%llu`; a startup line when active
  (`[c3] cpu-miss pool: N threads (STRATA_CPU_EXPERTS=...)`) via the new accessors.
- `CMakeLists.txt` (cascade3) + new small `c3_cpu_miss_policy_test.cpp` (env parse + dormant
  matrix, CPU-only, registered like `c3_cpu_moe_pool_test`).

## Memory budget

| Buffer | Size | Where |
|---|---|---|
| `h_x_norm_` (pinned) | 10,752 B | init, when active |
| `h_cpu_moe_out_[6 * 2688]` (pinned) | 64,512 B | init, when active |
| `miss_count_[2944]` uint16_t (host) | 5,888 B | init, when active |
| Workers | min(hw, 8), cap 16 threads | init, when active |
| VRAM | 0 extra | — |

## Key decisions

1. **Zero-extra-sync piggyback** over the existing per-block `h_stage_` sync rather than a
   dedicated event/sync: the task's agreed architecture; costs ~1.6 µs of PCIe D2H per MoE
   block and nothing else.
2. **Hybrid promote threshold (4)** prevents the cold-miss thrashing a "CPU-miss always"
   policy causes on working-set shifts, while never evicting an LRU slot or paying 5.35 MiB
   PCIe for a 1-off miss. Fixed constant, not a knob (no unrequested config surface).
3. **CPU misses never touch the LRU** — the only writer to LRU state remains the calling
   thread, so zero new races; the pool workers read only `h_expert_store_` bytes.
4. **Env contract reuses upstream's parse semantics** (`core/cpu_moe_pool.cpp`) so the
   variable means the same thing across engines, with two deliberate Cascade-3 differences:
   the Fixed cap is 16 (upstream allows 256) and there is no PCIe-share calibration —
   cascade3 is a self-contained tree (its CMake target does not link `core/`), so the parse
   helper is reimplemented inline there, not linked from upstream's core.
5. **Perf semantics**: `expert_misses` keeps acquire-outcome meaning (miss = not resident;
   CPU misses count), `h2d_bytes`/`h2d_mib_per_tok` remain pure PCIe, `cpu_expert_runs`
   isolates the CPU work (see requirements Open Question 1).
6. **Auto thread count** follows the agreed architecture (`min(hw, 8)`) rather than
   upstream's `default_auto_cpu_miss_workers` (which goes dormant on small boxes) — the
   activation decision here is the explicit dormancy matrix instead.

## Risks

- **nvcc host pass vs. the AVX2 header**: Part 1 compiled `c3_cpu_moe_pool.hpp` (which
  includes the `target("avx2,fma,f16c")` attributed code and `__builtin_cpu_supports`) only
  with g++; this task makes it a member of the CUDA TU (host code → gcc host compiler, so
  expected fine). The CUDA Docker compile verifies; if nvcc rejects it, the fallback is
  forward-declaring a tiny wrapper TU compiled only in CPU context — escalate before
  reshaping.
- **Greedy near-ties**: the CPU Q4G32 dot differs from the CUDA one in FP32 addition order
  (tolerance class, not bitwise) — a top-1 logit near-tie could flip a token. Acceptance is
  token equality on the smoke prompts with any diff reported; official parity runs later on
  chudmax.
- **Merge-base**: start from main after #140/#141 (both already merged at `1b3f51606`);
  fork-only work, never upstream.

## Learnings / notes for future agents

- The Cascade-3 GPU engine is a single TU (`c3_gpu_engine.cu`); header members must sit
  inside its `#if defined(__CUDACC__)` block, but anything CPU-checkable (LRU, perf struct,
  the new policy helpers) belongs in the non-CUDA section so `c3_gpu_lru_test`-style tests
  cover it without a toolkit.
- Every test target is registered twice (gpu/ standalone CMakeLists and cascade3/
  CMakeLists); the cascade3 registration is the one the plain CPU-only build runs.
- The engine prints nothing itself; all logging lives in `c3_main.cpp` (`[c3] PLAN`,
  `[c3] perf`). Expose accessors, keep the engine silent.
- The whole-check gate is `python3 tools/check` (steps: cmake-cpu, cmake-metal,
  cuda-compile, hip-compile, py-tests, py-serve, py-tools, py-optional, host-typecheck,
  host-test, host-build, snapshot, docs, app-gate) — run it before the PR, not just the
  changed folder's tests. There is no `python` on this box, only `python3`.
- `STRATA_CPU_EXPERTS` upstream contract lives in `engine/src/core/cpu_moe_pool.cpp`
  (`parse_cpu_experts_env`): `''`/auto/default → Auto, 0/off/false/no → Off, integer →
  Fixed, garbage → Auto. Match it when reimplementing per-engine.
