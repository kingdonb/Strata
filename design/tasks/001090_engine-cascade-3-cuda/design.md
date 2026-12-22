# Design: Cascade-3 CUDA Graph Capture for Decode Dense Subgraphs

## Problem recap

`C3GpuEngine::decode_step_impl_` (`engine/src/cascade3/gpu/c3_gpu_engine.cu`, L2801)
enqueues ~300 launches per token and synchronizes 24 times (23 MoE routing readbacks +
1 tail readback). The GEMVs are small (d_model 2688; lm_head is the big one), so on a
modern card the host cannot enqueue fast enough — the loop is launch-bound. Every
launch between two consecutive syncs is static except four scalars (token id, pos,
cache_pos, and the small/split attention branch), so the static stretches can be
captured once and replayed with one `cudaGraphLaunch` each.

What must stay OUTSIDE the graphs (dynamic, per step):

- the host's expert-cache decision after each routing sync (LRU acquire/pin, miss
  seats, `cpu_pool_.start_async`),
- the miss copies on `h2d_stream_` + `cudaStreamWaitEvent` + the per-expert GEMV
  chains (pointer bundles change per step),
- the three sampler kernels (params/u by value) on the `SampleGpu` tail,
- `ensure_kv_capacity_` (tier gate) before segment 0.

## Segment map

`cfg_.block_kinds` (the 52-letter pattern `MEMEM*EMEMEM*...`, static per engine)
splits the trunk into 23 segments + 1 tail. Segment boundaries sit exactly at the
existing syncs, so the graphed launch sequence is today's launch sequence, cut at the
syncs:

```mermaid
flowchart TD
    S[H2D scalars: tok_id, pos, cache_pos<br/>one tiny cudaMemcpyAsync] --> G0
    G0["Graph seg 0: embed_gather(d_tok_) + blocks to MoE[0]<br/>rmsnorm_dual → mixers → gate GEMV → sigmoid → route_topk → D2H ids"] --> X0[stream sync + host expert run for MoE 0]
    X0 --> G1["Graph seg 1: MoE[0] combine + mixers to MoE[1] gate/topk + D2H ids"]
    G1 --> X1[sync + expert run MoE 1]
    X1 --> DOTS[... segments 2..22 identical ...]
    DOTS --> G23["Graph tail: MoE[22] combine + final_norm + lm_head<br/>+ argmax kernels + D2H token  (4 tail variants)"]
    G23 --> T[stream sync, read token / logits row]
```

- **Segment 0:** embed (BF16 row → FP32 stream) + every block before MoE[0] + MoE[0]'s
  pre-part (`rmsnorm_dual` + gate GEMV + sigmoid + `route_topk` + D2H ids node).
- **Segments 1..22:** MoE[i-1] combine + the mixer blocks after it (1-3 M blocks,
  some with a `*` attention block) + MoE[i]'s pre-part + D2H ids node.
- **Tail (segment 23):** MoE[22] combine + one of 4 tail variants keyed by
  `C3DecodeTail`: `NoLogits` (standalone `residual_add`, no sync), `Argmax` (final
  norm + lm_head + 2-kernel argmax + 4-byte D2H node), `LogitsHost` (final norm +
  lm_head + full-row D2H node), `SampleGpu` (final norm + lm_head only — the sampler
  kernels launch uncaptured right after).

Per token: 1 scalar H2D + ≤24 graph launches + the unchanged dynamic expert sections
+ 24 syncs. The MoE sync count and the sync/launch order relative to the expert work
are exactly today's.

## Components (all inside `engine/src/cascade3/gpu/c3_gpu_engine.{hpp,cu}` unless noted)

### 1. Segment walker — refactor of `decode_step_impl_`

Split the body into an enqueue path per piece so the graphed and uncaptured roads emit
**the same launches in the same order from the same code**:

- `enqueue_segment_(slot, pos, token, seg, tail, stream)` — walks `cfg_.block_kinds`
  for the segment's block range, emitting: the per-block `rmsnorm_dual` + mixer
  launches (Mamba-2/attention cases verbatim from today's switch), and at the segment's
  MoE boundary either the pre-part (gate/sigmoid/topk/D2H ids) or the combine (post-part
  of the previous MoE). Boundaries derive on the fly: next-MOE scan + a tail flag; no
  new plan header or table (the pattern is a compile-time-shaped constant, and a
  CPU-checkable plan would duplicate it).
- `run_expert_section_(...)` — the existing dynamic body between syncs (LRU seat, miss
  copies + events, hits/shared/misses, CPU-miss dispatch), moved verbatim.
- `decode_step_impl_` becomes: validate → tier gate → write scalars → loop
  `for seg in 0..22 { launch_or_capture(seg); sync; run_expert_section_(seg); }`
  → `launch_or_capture(tail)` → tail sync/read. The no-logits tail returns after its
  graph like today's early return.

**Invariant for review:** with graphs off, the emitted call sequence is unchanged from
`main@03e62b8a9` — this is what makes AC2/AC3 bitwise claims cheap.

### 2. Per-step scalar block (device) + embed reuse

```cpp
struct C3StepScalars { int tok_id; int pos; int cache_pos; };  // 12 B, 16-B aligned alloc
float-free members: C3StepScalars* d_step_scalars_;  C3StepScalars* h_step_stage_;  // pinned
```

One `cudaMemcpyAsync(h_step_stage_ → d_step_scalars_, H2D)` per step before segment 0
(both modes — the uncaptured path needs `tok_id` on device too, see embed). Members:
`const int* d_step_tok_ = &d_step_scalars_->tok_id` style views passed to kernels.

- **Embed:** reuse the existing `c3_gpu_embed_gather_kernel` (it already reads token
  ids from device memory) with a 1-token buffer — no new kernel; BF16→FP32 conversion
  is elementwise-exact, so it is bitwise-equal to today's `bf16_to_f32` row copy.

### 3. Device-scalar kernel variants (captured path only; originals untouched)

New file-local `_dev` kernels beside the originals in the same TU, each identical math
but reading its scalar from `d_step_scalars_` instead of a kernel argument:

| Original (stays for the uncaptured path) | `_dev` variant (captured path) | Change |
|---|---|---|
| `c3_gpu_kv_append_bf16_kernel` | `..._dev` | reads `pos` (slot/layer/capacity stay args) |
| `c3_gpu_kv_append_q_kernel<B>` | `..._dev` | reads `pos` |
| `c3_gpu_kv_attn_decode_small_q_kernel<B>` | `..._dev` | reads `cache_pos` |
| `c3_gpu_attn_decode_split_kernel` (BF16) | `..._dev` | reads `cache_pos`, `n_splits`; early-exit when `blockIdx.y >= n_splits` |
| quant split kernel (+ reduce `c3_gpu_attn_decode_reduce_kernel`) | `..._dev` | same; reduce's split loop bound from device |
| `c3_attn_decode_kernel` (attn header, small BF16 path) | `c3_attn_decode_launch_dev` added to `attn/c3_attn_cuda.cuh` | same kernel template, `cache_pos` from device pointer; original entry unchanged |

Split-path grid: captured **once with the max grid** `dim3(kNKVHeads, 32)`; the kernel
reads the real `n_splits` (== `min(ceil(cache_pos/128), 32)`, the uncaptured formula)
and idle blocks exit before touching anything; the reduce reads only `sp < n_splits`.
Partials scratch fits (`32 × kNHeads × (kHeadDim+2)` = 133k floats ≤ the
`max_chunk_ · kQDim` buffer at the ≥64-chunk gate). Small-vs-split branch flip at
`cache_pos > 256`: two graph variants per attention segment (lazy capture on first use
of each).

`rmsnorm_dual`, sigmoid, `route_topk`, combine, all Mamba-2 kernels, argmax kernels,
`residual_add`, and every cuBLAS GEMV in the segments are captured **unchanged** (all
args static per graph).

### 4. Graph cache + invalidation

```cpp
struct C3GraphSet {                     // one per engine slot
    cudaGraphExec_t seg[C3GpuGraphSegs][2];  // 23 segments × {small, split} variant
    bool captured[C3GpuGraphSegs][2];
};
// members: std::vector<C3GraphSet> graphs_;          // sized n_slots at init
//          cudaGraphExec_t tail_exec_[4];             // per C3DecodeTail, slot-independent
//          bool graphs_wanted_, graphs_live_;
```

- Lazy capture: first `launch_or_capture_` for (slot, seg, variant) runs
  `cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)` → the walker's
  enqueues → `cudaStreamEndCapture` → `cudaGraphInstantiate` → `cudaGraphLaunch`.
  Capture records without executing; the immediate graph launch executes the step, so
  state advances exactly once. First-token cost ≈ 23-25 captures (~ms), once per slot.
- `invalidate_graphs_()` (`cudaGraphExecDestroy` all, mark uncaptured): called on KV
  tier growth (device pointers + `kv_tier_` change), in `destroy()`, and after any
  capture failure. Snapshot restore / `set_kv_pos` / `reset_slot_` need **no**
  invalidation (pos is a device scalar; pointers unchanged).
- Tail execs are slot-independent (they touch only global scratch + pinned stages) but
  live in the same invalidation sweep for simplicity.

### 5. cuBLAS under capture

- The GEMV helper's per-call `cublasSetStream` is capture-safe; keep it.
- Pre-allocate a ≤4 MiB device workspace and `cublasSetWorkspace` it at init so no
  cuBLAS-internal allocation can happen during capture (capture forbids allocs; gemv
  shapes usually need none, this makes it unconditional). Same workspace serves the
  uncaptured path (scratch only, no behavior change).

### 6. Env flag, logging, fallback

- `c3_graphs_env_parse(const char*)` beside `c3_parse_cpu_experts_env` (same contract,
  default on). Parsed in `init` → `graphs_wanted_`; `graphs_live_ = graphs_wanted_`.
- Any capture/instantiate error: `invalidate_graphs_()`, `graphs_live_ = false`, log
  once, then run the current segment uncaptured via the walker and continue — the step
  still completes. `graphs_live_ == false` short-circuits all future capture attempts.
- The serve startup line in `c3_main.cpp` gains a `graphs: on|off` note (pattern of the
  host-snapshot line). `C3GpuPerfStats` gains `uint64_t graph_launches` (plain struct —
  crosses the bridge verbatim, no bridge signature change) so a DONE line can show the
  counter when wired.

### 7. Parity mode — `--graphs-parity N` in `c3_main.cpp`

Runs the same N-token greedy decode twice through the GPU engine (two fresh engines or
reset slots; graphs force-enabled then force-disabled internally, env ignored), then
diffs: the token stream, the final hidden row, the logits row, and the Mamba-2 states —
expecting bitwise equality, printing max |ulp| per check (reporting shape mirrors
`--prefill-parity`). This mode is the PR's parity evidence and the future regression
gate.

## Key decisions

- **D1 — Cut at the syncs, not across them.** The 23 routing syncs stay; only the
  static stretches between them are captured. This keeps the expert cache, miss
  pipeline (events on `h2d_stream_`) and CPU-miss dispatch exactly as they are — no
  capture-across-streams, no changes to cache semantics.
- **D2 — One scalar block, one memcpy.** token id / pos / cache_pos go through one
  12-byte H2D per step; kernels read them from device memory. No
  `cudaGraphExecKernelNodeSetParams` bookkeeping, no recapture as `kv_pos` advances
  (the original note's mechanism).
- **D3 — Max split grid (32) with early-exit, not `{1,4,16,32}` buckets.** Bucketing
  would change the effective `n_splits` and with it the reduction order (parity by
  tolerance instead of bitwise); `SetParams` updates would keep the args dynamic per
  step. The max-grid variant keeps the uncaptured reduction exactly and needs one graph
  per attention segment. Idle-block cost: ≤31 no-op blocks/layer (~μs).
- **D4 — Captured-path-only `_dev` kernels; originals untouched.** The verified
  uncaptured path stays bit-identical by construction and its tests keep passing
  unchanged; the variants live beside their originals under one contract comment.
  Folding a variant back into its original (single kernel for both paths) is a
  deliberate non-goal this PR.
- **D5 — Per-slot graph sets, lazy capture.** `--slots N` round-robins slots per
  request, so per-slot sets amortize captures across requests; the set is small
  (23 segments × ≤2 variants). Tier growth invalidates everything (pointer change is
  rare and logarithmic in context).
- **D6 — Sampler outside the tail graph.** 3 launches per sampled token (vs new
  device-side params plumbing through the sort kernel) — noise next to the 24 graph
  launches and the syncs; greedy/parity paths are fully graphed.
- **D7 — Fail-open.** Graphs are an optimization: any capture problem disables them
  for the run and the engine keeps serving exactly as before. No request ever fails.
- **D8 — Capture hygiene.** `cudaStreamCaptureModeThreadLocal` (the CPU-miss worker
  pool makes no CUDA calls, but the mode costs nothing); capture never spans a sync or
  an h2d event wait; `cublasSetWorkspace` pre-set (D6 of AC7: the only VRAM besides
  metadata).

## Validation plan (sandbox RTX 4000 SFF Ada, `sm_89`)

1. Compile: `cmake` preset for cascade3 with CUDA in Docker
   (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89`), plus a
   `sm_120` compile check for the release shape. `-Wall -Wextra` clean.
2. CPU tests: `ctest` for the CUDA-free targets (config, e2e, sampling, LRU, pool,
   policy, caches) directly in the sandbox.
3. GPU tests on the host (compile in Docker, copy binary + `libcudart/libcublas/
   libstdc++` into `.scratch/cudalibs/`, run with `LD_LIBRARY_PATH` + `timeout 30`):
   the full cascade3 ctest GPU set.
4. Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
5. Parity: `timeout 300 strata-cascade3 --graphs-parity 64 ...` — bitwise token stream,
   hidden, logits, states.
6. Smoke (once): short serve run, graphs on vs off, report tok/s delta in the PR. No
   sweep — official numbers belong to `chudmax`.
7. Skip `tools/check --only py-tests` and the full `tools/check` per the fork's
   validation-scope policy (pure engine change; the unrelated Python suite is not
   affected).

## Learnings / notes for future agents

- The decode loop's per-token syncs are exactly the MoE routing readbacks (23) + one
  tail readback; `h_stage_` is `[top_k + 1]` — ids at `[0..top_k)`, argmax token at
  `[top_k]`, reused by every block (overwritten per block, read after each sync — a
  graph's D2H node can share it).
- Residual adds are folded into the NEXT block's `rmsnorm_dual` (prev `d_m_out_` arg);
  there is no per-block add launch except the no-logits tail's standalone one.
- The batched Q4G32 hit GEMVs take a pointer bundle by value rebuilt per step → they
  (and every miss/`h2d_stream_` event operation) can never live in a static graph; the
  shared expert and the combine can (combine reads only static buffers).
- `ensure_kv_capacity_` reallocates the KV buffers on tier growth → any captured graph
  holding `d_kv_*` pointers or the `kv_tier_` arg must be dropped then; `kv_tier_` is
  engine-global (per-slot positions differ, allocation does not).
- `c3_gpu_embed_gather_kernel` already reads ids from device memory — the natural
  dynamic-token embed for graphs; BF16→FP32 is exact, so it is bitwise-equal to the
  row copy it replaces.
- Env parsing precedent: `c3_parse_cpu_experts_env` in `gpu/c3_gpu_engine.hpp`
  (CPU-checkable, unit-tested by `c3_cpu_miss_policy_test.cpp`); `--slots N` defaults
  to 1 but is real (round-robin per GEN), so slot-keyed graph state, not a single
  global set.
- Docker CUDA compile + host-run pattern for this sandbox (rootless Docker cannot
  `--gpus all`): compile with `-DCMAKE_CUDA_ARCHITECTURES=89` inside
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, copy the binary and
  `libcudart/libcublas/libcublasLt.so.13*` + `libstdc++.so.6*` into `.scratch/cudalibs/`,
  run on the host with `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 30 ...`.
