# Implementation Tasks: Cascade-3 GPU Batched Chunked Prefill with Expert-Grouped MoE Routing

Branch from latest `main` (includes PR #118). Touch only `engine/src/cascade3/gpu/`,
`engine/src/cascade3/c3_gpu_bridge.{hpp,cu}`, `engine/src/cascade3/c3_main.cpp`.

Sandbox note: the build machine has an RTX 4000 SFF Ada (sm_89, 20 GB) + CUDA toolkit
12.4 — builds and parity runs happen here; the RTX 5060 Ti (sm_120) numbers are the
user's to measure. Kernels stay arch-neutral (floor sm_80).

## Engine core (`gpu/c3_gpu_engine.{hpp,cu}`)

- [~] Add `C3GpuBlas::gemm_bf16(w, X, Y, rows, cols, n)` — clone of `gemv_bf16` with token
      count `n` (same `cublasGemmEx` mapping, `cublasSetStream` per call, FP32 out).
- [ ] Add `kC3GpuPrefillMaxTokens = 256` and the per-token scratch accounting; compute
      `max_chunk_` in `init()` from the scratch budget; store the effective chunk cap and
      expose it (`prefill_chunk_max()` or a config field) for the caller's loop.
- [ ] Allocate the chunk scratch buffers in `init()` (list in design §5), the chunk pinned
      stage (token ids + routing ids + perm), free them in `destroy()`; keep every
      decode-path buffer and `h_stage_` untouched; track new bytes in `vram_bytes_` /
      `pinned_bytes_`.
- [ ] Add the batched elementwise kernels: embed gather, rmsnorm batch (grid C), dt/decay
      batch (grid C), gated-norm batch (grid (C, 8)), kv-append chunk (grid C),
      moe-combine batch (grid C), obuf scatter (perm-driven) — declarations in the `.hpp`
      under `__CUDACC__`, definitions in the `.cu`, bit-identical math per token.
- [ ] Add the chunked recurrence kernels: conv chunk (register sliding window over
      t=0..C-1, final state write) and ssm chunk (warp per idx, 4 state elems per lane,
      elementwise-identical state update, warp-tree y reduce) — document the y reduce
      order difference in the kernel comment.
- [ ] Add the attention prefill kernel: grid (32 heads, C tokens), block 128 — the decode
      kernel's online-softmax math per query token with `cache_pos = pos + t + 1`.
- [ ] Implement `C3GpuEngine::prefill_chunk(slot, tokens, n_tokens, out_last_token,
      need_logits, stream)` per design §3: validation (slot, ids, KV headroom, n_tokens
      clamp), embed gather, the 52-block loop with GEMM batching, causal conv/dt/ssm,
      expert-grouped MoE (§4), residual adds, `need_logits` tail on the last row, one
      `kv_pos` update, zero allocations, zero extra syncs beyond the 23 routing readbacks
      (+1 argmax when `need_logits`).
- [ ] Implement the MoE grouped path exactly: one routing D2H per MoE block (pinned
      stage), host bucketing by gid in first-seen order, one LRU acquire per distinct gid
      (hit/miss/h2d counters as today), BF16 groups via gather + up GEMM + squ-ReLU +
      bf16 + down GEMM into contiguous `Wg` rows, Q4G32 groups via per-token
      `c3_q4g32_cuda_gemv` loops into obuf slots, scatter to obuf, shared-expert GEMMs,
      combine batch with `decode_step`'s accumulation order.

## Bridge (`c3_gpu_bridge.{hpp,cu}`)

- [ ] Add `c3_gpu_bridge_prefill_chunk(...)` forwarder (int-returning, like the other
      forwarders; no struct changes, static_asserts untouched).
- [ ] Add the debug-only accessors for the parity mode:
      `c3_gpu_bridge_debug_read_hidden(...)` and `c3_gpu_bridge_debug_read_states(...)`
      (D2H of the last chunk's pre-final-norm hidden row and the slot's conv/SSM states),
      clearly commented as parity-tool-only.

## Serving loop (`c3_main.cpp`)

- [ ] Add `prefill_chunk_()` helper on `GpuEngine` (token-range validation, KV-full and
      expert-pool error messages in today's shapes) wrapping the bridge call.
- [ ] Rewire `GpuEngine::step()`'s prefill: `req.prompt.size() > 1` → `prefill_chunk`
      loop (final chunk `need_logits=true`, per Open Question 1 — confirm at review);
      `size() == 1` → the existing single `decode_tok_` call, untouched.
- [ ] Keep `warmup()` and the decode phase on `decode_tok_`; `decode_step` code unchanged.
- [ ] Bump `kGpuScratchBytes` 32 MB → 64 MB (comment: the chunk scratch's budget; costs
      ≤ ~6 Q4G32 pool slots when VRAM-starved).
- [ ] Add the `--prefill-parity <n_tokens>` mode (plus optional `--parity-tokens-file`):
      synthetic LCG token ids or file ids, sequential-vs-chunked comparison per design §7,
      printing max_abs / mean_abs / cos rows and a PASS/FAIL verdict; no ctest
      registration (tool, not test — same status as `c3_parity_check`).
- [ ] Update the file-top and `GpuEngine` comments that describe prefill as per-token
      `decode_step` (plain words, short sentences — the repo's docs style).

## Validation

- [ ] CPU-only build green: `cmake -S engine/src/cascade3 -B build-cascade3 && cmake
      --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure`
      (config, e2e, lru, sibling tests — decode path untouched).
- [ ] CUDA build green: `cmake -S engine/src/cascade3 -B build-cascade3-cuda
      -DSTRATA_CASCADE3_CUDA=ON && cmake --build build-cascade3-cuda -j` (compiles the new
      kernels; sm_120-compatible, floor sm_80).
- [ ] Parity run on the RTX 5060 Ti 16 GB: `strata-cascade3 --pack <pack>|--model-dir
      <dir> --prefill-parity 5662` — record first-argmax match, per-comparison cos/max_abs,
      8-token continuation equality; put the exact numbers (hardware, commands, results)
      in the PR description. If no card is available, keep the PR Draft and name what was
      not run (CONTRIBUTING.md).
- [ ] Timing run on the same prompt through `--serve`: report before/after prefill wall
      clock and the perf line's `hit_rate` / `h2d_mib_per_tok` before/after.
- [ ] Both weight paths exercised at least once end-to-end: `--pack` (Q4G32 experts) and
      `--model-dir` (BF16 experts).
- [ ] Run `python tools/check --list` and the steps affected by the change (py-tests,
      py-tools, the cascade3 CPU configure/tests, docs checks); report anything not run.
