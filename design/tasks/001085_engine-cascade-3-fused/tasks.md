# Implementation Tasks: Cascade-3 GPU Decode — Fused Dual RMSNorm and Batched Multi-Expert Q4G32

## Quant header (`engine/src/cascade3/quant/c3_q4g32_cuda.cuh`)

- [x] Add `kC3Q4BatchMax = 6`, the by-value `C3Q4BatchedPtrs { const uint8_t* ptr[6]; int row_idx[6]; }`
      struct, and update the header's comment block (stream/buffer contracts gain the batched
      launcher and the `row_idx`/`x_stride`/`apply_relu2` semantics).
- [x] Hoist the single-expert kernel's per-row lane math verbatim into
      `__device__ __forceinline__ c3_q4g32_dot_row(prow, x_row, cols)`; have
      `c3_q4g32_gemv_kernel` call it (no other change to that kernel).
- [x] Add `c3_q4g32_batched_gemv_kernel` (grid `(ceil(n_rows/4), n_hits)`, block 128, hit =
      `blockIdx.y`, out row = `out_base + row_idx[h] * out_stride + row`, x row =
      `x_base + h * x_stride`, lane-0 stores `acc > 0 ? acc*acc : 0` when `apply_relu2`)
      plus the `c3_q4g32_cuda_gemv_batched` launcher (validate `1 ≤ n_hits ≤ kC3Q4BatchMax`,
      `n_rows > 0`, `cols_ok`, non-null ptrs; `cudaGetLastError()`; no syncs).

## Engine kernels (`engine/src/cascade3/gpu/c3_gpu_engine.cu`)

- [x] Add `c3_gpu_rmsnorm_dual_kernel` + `c3_gpu_launch_rmsnorm_dual` (nullable residual `m`,
      in-place `x[i] = t` write, dual `out_f32`/`out_bf16`, 1 block / 256 threads, same
      reduction shape as the old kernel) with a comment stating the bitwise argument and the
      `debug_read_hidden` contract.  Declarations added to `c3_gpu_engine.hpp` beside the
      other engine kernels (the file's pattern: hpp declares, .cu defines).
- [x] Add `c3_gpu_squ_relu_bf16_kernel` + `c3_gpu_launch_squ_relu_bf16` (grid-stride, block
      256, cap 4096; `h[i] = relu2(h[i])`, `h_bf16[i] = __float2bfloat16(...)`).
- [x] Static-assert `C3MoeDims::kTopK <= quant::kC3Q4BatchMax` beside the engine's MoE dims use.

## Decode-loop rewiring (`decode_step_impl_`)

- [x] Loop top: call the dual launcher (`m = bi == 0 ? nullptr : d_m_out_`), delete the
      Mamba/attention/MoE branches' `f32_to_bf16(d_x_norm_ → d_x_bf16_)` calls (L1785, L1806,
      L1856) and the trailing per-block `c3_gpu_launch_residual_add` (L2057).
- [x] Final norm: use the dual launcher with `m = d_m_out_` when `need_logits`; when
      `!need_logits` keep the standalone `c3_gpu_launch_residual_add` for the last block and
      skip the norm entirely, as today.
- [x] `run_shared_expert` and the BF16 branch of `run_expert_k`: replace the
      `squ_relu` + `f32_to_bf16` pairs with `c3_gpu_launch_squ_relu_bf16`.
- [x] Attention's second conversion (`d_attn_heads_ → d_vec_bf16_`, L1840) stays untouched.

## MoE batched hits (deep-pool path, Q4G32 only)

- [x] In the deep-pool branch, replace the hits `run_expert_k` loop (L2016-2019) with: build
      `C3Q4BatchedPtrs` (up: `ptr = pool + hit_slot*expert_bytes_`, `row_idx = i`; down:
      `ptr = pool base + expert_up_bytes_`, `row_idx = hit_k[i]`) and launch
      `c3_q4g32_cuda_gemv_batched` up (into `d_moe_h_chunk_`, `x_stride = 0`,
      `out_stride = kMoeIntermediate`, `apply_relu2 = true`) then down (from
      `d_moe_h_chunk_`, `out_base = d_moe_obuf_`, `out_stride = d_model`,
      `apply_relu2 = false`); skip both when `n_hits == 0`; BF16 experts and the shallow-pool
      path keep the per-k loop.
- [x] Comment the `d_moe_h_chunk_` decode alias in `c3_gpu_engine.hpp` (prefill-only scratch,
      `max_chunk_ ≥ 1` ⇒ `kTopK × kMoeIntermediate` floats always available) and update the
      `.cu` file-header pipeline sketch (L1-80).

## Tests

- [x] Add `engine/src/cascade3/gpu/c3_gpu_moe_batch_cuda_test.cu`: random packed Q4G32 data;
      batched vs `c3_q4g32_cuda_gemv` bitwise for `apply_relu2 = false`/`true` and
      `n_hits` = 1..6, plus a CPU-reference spot check; skip-without-a-card like the sibling
      CUDA tests; register in `engine/src/cascade3/gpu/CMakeLists.txt`.

## Validation

- [x] CPU: build + ctest the cascade3 tree (config/e2e/prefix-cache/pool/miss-policy/gpu-lru
      + new test) and the quant tree.  **Done:** image default run "all Cascade-3 CPU tests
      passed"; gpu standalone 4/4 (CUDA entries skip without a card, as designed); quant
      standalone 2/2.
- [x] Cleanroom: `python tools/check_no_ggml.py --sources` → 0 problems.
- [x] CUDA Docker build (`engine/src/cascade3/docker/Dockerfile`, sm_120) with 0 warnings —
      only the pre-existing `runtime/c3_forward.hpp:168` #550-D warnings remain.
- [ ] GPU (chudmax): old-vs-new same-weights greedy spot check — identical tokens over a
      fixed prompt; in-repo chunked-vs-sequential parity still passes; record per-token
      kernel-launch counts before/after (nsys or an env-gated counter) in the PR.
      **Blocked here: this sandbox has no usable GPU (CUDA 13 runtime needs a newer driver);
      the runbook is in design.md's Implementation Notes.**
- [~] PR to kingdonb/Strata only (title `[Engine] Cascade-3: fused dual RMSNorm + batched
      multi-expert Q4G32 decode`), `.github/pull_request_template.md` verbatim; launch-count
      and speedup figures labeled as measured vs static analysis.
