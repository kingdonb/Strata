# Design: Cascade-3 On-GPU Sampled Decode (4-Byte D2H)

## Approach

`GpuEngine::sample_next_` (`engine/src/cascade3/c3_main.cpp` L2226-2249) today calls
`c3_gpu_bridge_decode_step_sample` → `C3GpuEngine::decode_step(..., want_logits_host=true)`
(`gpu/c3_gpu_engine.cu` L1628-1640), which D2H-copies the full 512 KiB logits row into the
pinned `h_logits_` buffer, then samples on the host via `c3_gpu_sample_token`
(`gpu/c3_gpu_sampling.hpp`) — whose `std::sort` over 131,072 indices costs ~15 ms/tok.

The new design keeps the trunk and the lm_head GEMV exactly as they are, and replaces the
sampled tail: three tiny kernels sample on the card and copy back 4 bytes through the
readback slot the greedy path already uses (`d_argmax_out_` → pinned `h_stage_[E::kTopK]`,
`E::kTopK == 6` is the MoE *routing* top-k — the pinned stage is 7 ints and slot 6 is the
token readback). The 512 KiB row D2H survives only on the fallback path, where the engine
stages the row into the already-allocated `h_logits_` and the host sampler answers exactly.

```mermaid
flowchart TD
    A[sample_next_: draw u = draw01 rng_ once] --> B[bridge decode_step_sample_gpu slot token params float u]
    B --> C[trunk + lm_head GEMV unchanged]
    C --> D[K1 max partials reuse + 1-block finalize zmax]
    D --> E[K2 128x256 exp-sum + candidate collect cutoff -14 cap 1024]
    E --> F[K3 1x256 bitonic sort + top-k/top-p + draw]
    F --> G{token == -1?}
    G -- no --> H[4-byte D2H out = token]
    G -- yes --> I[stage 512 KiB row into h_logits_ out = -1]
    I --> J[host c3_gpu_sample_token_u same u exact]
    H --> K[advance kv_pos_ return]
    J --> K
```

## The Three Kernels (`gpu/c3_gpu_engine.cu`)

Shared types and constants (declared in `gpu/c3_gpu_engine.hpp` under `__CUDACC__`):

```cpp
struct C3GpuSampleCand  { float p; int id; };                            // 8 B
struct C3GpuSampleState { double sum; int count; float zmax; };          // 16 B, one alloc
inline constexpr int   kC3SampleMaxCand     = 1024;
inline constexpr float kC3SampleLogitCutoff = -14.0f;   // e^-14 ≈ 8.3e-7 of the max term
inline constexpr int   kC3SampleBlocks      = 128;       // kernel 2's grid (x 256 threads)
```

- **K1 — global max.** Reuse `c3_gpu_argmax_partial_kernel` (512 blocks x 256 threads,
  writes `d_argmax_partials_`, stream-serialized with the greedy path) plus a new
  `c3_gpu_sample_max_final_kernel` (1 block x `argmax_blocks_` threads, the
  `c3_gpu_argmax_final_kernel` pattern) that reduces the partials' `v` field and writes
  `state->zmax`. The max of raw logits equals the max of `logits * (1/T)` exactly
  (float rounding is monotone for `1/T > 0`), so one reduction serves both forms.
- **K2 — exact exp-sum + candidate collect** (`c3_gpu_sample_sum_kernel`, 128 blocks x
  256 threads, grid-stride over `kC3GpuVocab = 131072`): per element
  `s = (logits[i] - zmax) * inv_t`, `e = expf(s)`; warp-shuffle + shared reduce of the
  per-block `e` sums in **double**, one `atomicAdd(&state->sum, block_sum)` per block
  (128 atomicAdds; `atomicAdd(double*)` needs sm_60+, the engine floor is sm_80);
  `atomicAdd(&state->count, 1)` and `d_sample_cand_[slot] = {e, i}` whenever
  `s > kC3SampleLogitCutoff` (the argmax always passes: its `s == 0`). Slots returned
  `>= kC3SampleMaxCand` skip the store while the count keeps growing — kernel 3 reads a
  count above the cap as a clean overflow. The argmax always passes the cutoff, so
  `count == 0` is defensively treated as overflow too.
- **K3 — sort + draw** (`c3_gpu_sample_pick_kernel`, 1 block x 256 threads, ~8 KiB shared):
  reads `count` and `sum` from the state; `count == 0 || count > kC3SampleMaxCand` →
  sentinel `-1`. Otherwise load candidates to shared, pad to the next power of two
  (≤ 1024) with `{-1.0f, INT_MAX}`, in-place bitonic sort **descending by `p`, ties to
  the lower `id`** (a total order — the atomic collection order in K2 cannot affect the
  result, which is what keeps the GPU path deterministic). Then, mirroring
  `c3_gpu_sample_token`'s branch order exactly:
  1. `p_j = cand[j].p / (float)state->sum` for `j < count`; thread 0 also reduces
     `cand_cum = Σ p_j` over all candidates.
  2. top-k: `kept = (top_k > 0) ? min(count, top_k) : count`.
  3. top-p (`top_p < 1.0f`): walk `j` in `[0, kept)` accumulating `cum += p_j`; on the
     first `cum >= top_p` keep `j+1` tokens (the crossing token included, like the CPU's
     `++i; break`); never crossed → keep `kept`, remember `!crossed`.
  4. **Correctness guard → sentinel `-1`** when
     `top_p < 1.0f && !crossed && (top_k <= 0 || count < top_k)`.
     Derivation: whenever this can fire, `kept == count`, so the walk cum *is* the
     all-candidate cum the agreed design names — the CPU's nucleus would have extended
     past the cutoff into tokens the GPU never collected, so only the exact host sampler
     can answer. When `top_k > 0 && count >= top_k` the CPU truncates at `top_k` exactly
     like the GPU, so no fallback is needed there.
  5. Recommended extension (**Open Question 1**): also sentinel when
     `top_p >= 1.0f && top_k <= 0 && cand_cum < 1.0 - 1e-3` — the CPU's no-cutoff branch
     walks the full CDF, so a large sub-cutoff tail (near-flat rows; ≤ ~10% of mass)
     must not be renormalized away. Costs nothing when the candidate mass ≈ 1.
  6. Draw: `kept_sum = Σ_{j<kept} p_j` (double), `target = (double)u * kept_sum`,
     first `j` with `target < acc` wins, else `cand[kept-1].id` — the CPU's
     `u < acc2` walk and its `order[kept_n-1]` tail, verbatim. Thread 0 writes the token
     id to `d_argmax_out_[0]`.

## Engine & Bridge API

`gpu/c3_gpu_engine.{hpp,cu}`:

- Members: `C3GpuSampleState* d_sample_state_` (16 B) and `C3GpuSampleCand* d_sample_cand_`
  (8 KiB) — the agreed `d_sample_count_ / d_sample_sum_ / d_sample_max_` co-located in one
  allocation so the per-step reset is a single 16-byte `cudaMemsetAsync(..., 0, stream)`.
  Allocated in `init()`'s `alloc_all` (via `alloc_dev_`, ~8.2 KiB into `vram_bytes_`),
  freed/zeroed in `destroy()`. No new pinned bytes.
- The three-kernel tail is factored as a free function so the parity test drives the
  production entry, not a copy:

```cpp
cudaError_t c3_gpu_run_sample_kernels(const float* d_logits, const C3SampleParams& p, float u,
                                      C3GpuSampleState* d_state, C3GpuSampleCand* d_cand,
                                      int* d_out, cudaStream_t stream);
```

- `decode_step`'s trunk body moves to a private `decode_step_impl_(…, tail mode, params,
  u)` with a tail-mode enum `{ Argmax, LogitsHost, SampleGpu }`; the public `decode_step`
  (signature unchanged — greedy and the existing host-sampling path keep their exact
  behavior) and the new public method are thin wrappers:

```cpp
cudaError_t decode_step_sample_gpu(int slot, int token, const C3SampleParams& params, float u,
                                   int* out_token, cudaStream_t stream);
```

  The `SampleGpu` tail: memset the 16-B state → K1a/K1b → K2 → K3 → 4-byte D2H
  (`h_stage_ + E::kTopK`) → sync → `*out_token = h_stage_[E::kTopK]`; on `-1`, also stage
  `d_logits_` → `h_logits_` (the fallback's row) before returning. `kv_pos_` advances on
  every path, exactly like `decode_step`. `prefill_chunk`'s argmax tail is untouched.

`c3_gpu_bridge.{hpp,cu}` (the void* facade, one new forwarder following the existing
pattern; `c3_gpu_sampling.hpp` is plain C++ so the bridge header may include it for
`C3SampleParams`):

```cpp
// Sampled decode with the sampling on the card. *out_token is the picked id, or -1 =
// overflow/tail fallback: the row is staged in host_logits() and the caller must sample
// exactly on the host with the SAME u (no second draw).
int c3_gpu_bridge_decode_step_sample_gpu(C3GpuBridge engine, int slot, int token,
                                         const C3SampleParams& params, float u, int* out_token,
                                         void* stream);
```

The existing `c3_gpu_bridge_decode_step_sample` / `c3_gpu_bridge_host_logits` stay — the
old host-sampling path remains for parity testing and as the fallback's row source.

## Host Wiring: the u-Once Contract

`gpu/c3_gpu_sampling.hpp` — split the one sampler into wrapper + core, moving only the
draw out of the body (behavior-identical; the CPU engine's `CpuEngine::sample` keeps
calling the wrapper):

```cpp
inline int c3_gpu_sample_token_u(const float* logits, int n, const C3SampleParams& p, double u,
                                 std::vector<float>& prob, std::vector<int>& order);
inline int c3_gpu_sample_token(const float* logits, int n, const C3SampleParams& p,
                               uint64_t& rng, std::vector<float>& prob, std::vector<int>& order) {
    if (p.temperature <= 0.0f) return runtime::c3_argmax(logits, n);  // greedy: no draw, before it
    const double u = c3_gpu_draw01(rng);
    return c3_gpu_sample_token_u(logits, n, p, u, prob, order);
}
```

`c3_main.cpp` `GpuEngine::sample_next_` — the sampled step becomes:

```cpp
const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
const double u = gpu::c3_gpu_draw01(rng_);            // one draw, same progression as today
int tok = -1;
const int rc = gpu::bridge::c3_gpu_bridge_decode_step_sample_gpu(eng_, slot, token, p,
                                                                 (float)u, &tok, stream_);
if (rc != 0) { err = …; return false; }               // as today's decode-step error path
if (tok >= 0) { out = tok; return true; }
if (prob_.size() < vocab) prob_.resize(vocab);        // fallback: SAME u, no second draw
out = gpu::c3_gpu_sample_token_u(gpu::bridge::c3_gpu_bridge_host_logits(eng_),
                                 cfg_.vocab_size, p, u, prob_, order_);
```

`rng_` is still seeded per request at the prefill (`c3_gpu_splitmix_seed(req.seed)`,
L2117); greedy routing (`const bool sampled = req.temperature > 0.0f`, L2107) and
`decode_tok_` are untouched. The startup log / header comments describing the sampled
path are updated to say sampling runs on the card with an exact host fallback.

## Numerics & Parity Posture

- **Greedy:** untouched kernels and readback — `c3_e2e_test` and the existing parity
  posture stand unchanged (AC2).
- **GPU-sampled vs host:** not bit-identical by construction — `expf` vs the CPU's
  `(float)std::exp((double)…)` differ by ≤ ~2 ulp, `(logits - zmax) * inv_t` vs the CPU's
  scale-then-subtract by ~1 ulp, and parallel double summation reorders the tail dust of
  `sum_exp`. The agreed posture: the GPU path is *mathematically equivalent up to FP
  rounding*; the guard + fallback keep the answer exact wherever a difference could
  actually move the pick (overflow, nucleus reaching past the cutoff, big dropped tail).
  The parity test therefore uses synthetic rows with safe margins plus the deliberate
  flat-overflow case, comparing token ids, not floats.
- **Sort keys:** the CPU sorts normalized floats, the GPU sorts unnormalized `e` values —
  same order (one positive divisor). Ties go to the lower token id on the GPU; the CPU's
  `std::sort` tie order is unspecified, which is why the parity rows avoid exact
  probability ties except where the lower-id rule is asserted.
- **`u` as `float`:** per the agreed contract the kernel receives `(float)u`; the fallback
  recomputes from the full-precision `double`, so the fallback is exactly the host
  sampler's answer.
- No quantization or shared-engine numeric change: the Golden-36 KLD / greedy-parity
  gates do not apply.

## Key Decisions

- **D1 — No external libraries.** Hand-rolled reductions + a 1024-wide shared-memory
  bitonic sort; no CUB/Thrust (fork policy: zero ggml/llama.cpp-adjacent or outside
  dependencies in the engine).
- **D2 — 4-byte readback via `d_argmax_out_`.** The greedy path's 4-byte D2H slot is
  reused (`h_stage_ + E::kTopK`); kernel 3 writes the same `int*` the argmax final kernel
  writes, so no new pinned stage and no new readback plumbing. Sentinel `-1` is safe:
  real token ids are `[0, 131071]`.
- **D3 — One state allocation, one memset.** `count`/`sum`/`zmax` co-located (16 B) so the
  per-step reset is a single stream-ordered `cudaMemsetAsync`; the candidate array is
  separate (8 KiB). Together ~8.2 KiB device — inside the agreed ~16 KiB budget.
- **D4 — Tail-mode refactor instead of a duplicated trunk.** `decode_step`'s ~150-line
  trunk moves to `decode_step_impl_` with a tail switch; `decode_step_sample_gpu` reuses
  it. No trunk duplication, no signature churn at existing call sites
  (`decode_tok_`, `prefill_chunk_`, `warmup`).
- **D5 — Same-u fallback, never a second draw.** The host core
  `c3_gpu_sample_token_u` takes `u` directly; the wrapper draws once. This preserves the
  exact splitmix64 progression (one draw per sampled step) and makes the fallback's token
  bit-identical to what the pure-host path would have produced.
- **D6 — Deterministic kernel result despite atomic collection.** K2's atomic slots make
  the candidate array's order nondeterministic; K3's sort key `(p desc, id asc)` is a
  total order, so the final pick is a pure function of the logits row.
- **D7 — Rejected: keeping the 512 KiB D2H and only moving the sort to the GPU.** The
  copy alone is measurable on PCIe and the row staging is the second half of the
  regression; the 4-byte path removes both. Also rejected: device-side RNG (breaks the
  host RNG contract and seed reproducibility).

## Learnings (for the implementing agent)

- `E::kTopK == 6` is the MoE **routing** top-k (`moe/c3_moe_ref.hpp`), not a sampling
  knob; `h_stage_` is 7 ints and slot 6 is the token readback both greedy and (now)
  sampled use. `kC3GpuVocab == 131072`; the argmax reduction is 512 blocks x 256 threads
  (`argmax_blocks_ = min(512, ceil(131072/256))`), its final kernel is 1 block x
  `argmax_blocks_` threads.
- The single-TU rule: all kernels and engine methods are defined in `gpu/c3_gpu_engine.cu`
  (`libc3_gpu_engine.a`); the bridge (`c3_gpu_bridge.cu`, nvcc) is the only C++-linkable
  facade — `c3_main.cpp` (g++) can never name engine members, so everything new reaches
  it through a bridge forwarder. `C3SampleParams` is plain C++ and safe to name in the
  bridge header (include `gpu/c3_gpu_sampling.hpp`).
- The previous task's spec is `design/tasks/001066_cascade-3-gpu/design.md` in
  helix-specs: it introduced the host sampler and the `want_logits_host` tail this task
  now replaces on the fast path (both stay for parity/fallback).
- CPU-only validation: `cmake -S engine/src/cascade3 -B build && cmake --build build &&
  ctest --test-dir build` → exactly 10 tests (config, gpu_sampling, e2e, prefix_cache,
  mamba2/attn/moe refs, weights, plan, forward). CUDA compile mirrors
  `tools/fork/cascade3_release.sh`: `cmake -S engine/src/cascade3 -B build -G Ninja
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_CASCADE3_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120` (single-arch sm_120 is the fast RTX 50-series build).
- The GPU parity binary can run inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` with
  `--gpus all` (the `docker/` image's own GPU-run notes show the CDI/`--gpus` shapes).
  Register it in `gpu/CMakeLists.txt` beside the engine library (built only when CUDA is
  enabled) with a no-device skip guard in `main`, so CPU-only ctest stays green.
- Cleanroom: `python3 tools/check_no_ggml.py --sources` (0 problems required); before the
  merge run the whole `python tools/check` per AGENTS.md (only the cascade3 cmake and
  cuda-compile steps can be affected by this change).

## File Change Set

1. `engine/src/cascade3/gpu/c3_gpu_sampling.hpp` — wrapper + `c3_gpu_sample_token_u` core.
2. `engine/src/cascade3/gpu/c3_gpu_sampling_test.cpp` — expanded (wrapper/core, RNG).
3. `engine/src/cascade3/gpu/c3_gpu_engine.hpp` — sample structs/constants, free kernel
   launcher decl, `decode_step_sample_gpu`, member pointers.
4. `engine/src/cascade3/gpu/c3_gpu_engine.cu` — three kernels, `c3_gpu_run_sample_kernels`,
   `decode_step_impl_` tail refactor, init/destroy allocs.
5. `engine/src/cascade3/c3_gpu_bridge.hpp` / `c3_gpu_bridge.cu` — one new forwarder.
6. `engine/src/cascade3/c3_main.cpp` — `sample_next_` rewrite, comments/log lines.
7. `engine/src/cascade3/gpu/c3_gpu_sample_cuda_test.cu` — NEW GPU parity test (one-shot).
8. `engine/src/cascade3/gpu/CMakeLists.txt` — register the parity test (CUDA-only build).
