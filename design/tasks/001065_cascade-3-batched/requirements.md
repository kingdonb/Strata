# Requirements: Cascade-3 GPU Batched Chunked Prefill with Expert-Grouped MoE Routing

## Background

On an RTX 5060 Ti 16 GB (`sm_120`, PCIe Gen3 x8), `strata-cascade3 --backend cuda --serve`
prefills a prompt token-by-token through `C3GpuEngine::decode_step()`. PR #118 (#8f30cca39)
already skips `final_norm`/`lm_head`/`argmax` on prefill tokens 0..N-2. What remains slow:

- Every dense projection is a GEMV (`n=1` `cublasGemmEx`) — tensor cores idle.
- Each of the 23 MoE blocks syncs to the host per token to read 6 expert ids, then streams
  any missed expert over PCIe individually (Q4G32: ~5.6 MB, BF16: ~20 MB per expert).
- ~400 kernel launches per token.

A 5,662-token prompt takes ~2–3 minutes. This task adds a **batched, chunked prefill** with
**expert-grouped MoE routing** to the GPU engine only. The decode path stays byte-identical.

## Scope

One focused PR touching only:

- `engine/src/cascade3/gpu/` (`c3_gpu_engine.{hpp,cu}`, new parity tool file if needed)
- `engine/src/cascade3/c3_gpu_bridge.{hpp,cu}`
- `engine/src/cascade3/c3_main.cpp`

Zero ggml/llama.cpp code. No CPU-reference files, no `mamba2/`, `attn/`, `moe/` kernel
changes (their kernels are reused as-is or mirrored into new `gpu/` kernels).

## User Stories

### US1 — Chunked prefill API

As the serving loop, I want `C3GpuEngine::prefill_chunk(int slot, const int* tokens,
int n_tokens, int* out_last_token, bool need_logits, cudaStream_t stream)` so that a
prompt can be pushed through the trunk in chunks (e.g. 64–256 tokens) instead of one
`decode_step` per token.

**Acceptance criteria:**

- [ ] `prefill_chunk` exists on `C3GpuEngine` with that exact signature and returns
      `cudaError_t` following the engine's existing error conventions.
- [ ] Chunk size is clamped cleanly: `n_tokens` per call is capped by a constant (default
      128, hard cap 256) and by remaining scratch memory; a call with fewer tokens (the
      final partial chunk) works; `n_tokens <= 0` returns `cudaErrorInvalidValue`.
- [ ] Validates slot, token ids and KV headroom exactly like `decode_step` does.
- [ ] After a chunk, `kv_pos(slot)` has advanced by exactly `n_tokens` and the slot's
      Mamba-2 conv/SSM states reflect tokens `0..n_tokens-1` processed in order.
- [ ] Chunk scratch buffers are allocated in `init()` (a step allocates nothing), tracked
      in `vram_bytes_allocated()`, freed in `destroy()`.

### US2 — Batched dense projections

As the engine, I want the trunk's dense projections over a chunk to run as BF16
`cublasGemmEx` GEMMs (FP32 accumulate) instead of per-token GEMVs.

**Acceptance criteria:**

- [ ] A `gemm_bf16(w, X, Y, rows, cols, n)` helper exists (clone of `gemv_bf16` with a
      token count), stream-bound per call like every cuBLAS call in this engine.
- [ ] Per block, batched over the chunk: Mamba-2 `in_proj` (10304x2688) and `out_proj`
      (2688x4096), attention `wq`/`wk`/`wv`/`wo`, MoE `gate` (128x2688) and shared expert
      up/down, all via GEMM.
- [ ] Grouped routed experts (BF16 storage) run as GEMMs over the tokens assigned to that
      expert; Q4G32 experts loop the existing warp-per-row `c3_q4g32_cuda_gemv` per
      assigned token (packed rows cannot go through cuBLAS) while the expert is resident.

### US3 — Strictly causal recurrence and KV

As the parity contract, the Mamba-2 recurrence (conv, dt/decay, SSM), the KV appends and
the attention must process tokens strictly in order `0..n_tokens-1` with exactly
`decode_step`'s math and state layout.

**Acceptance criteria:**

- [ ] Per chunk, `in_proj` runs once as a GEMM; then conv → dt/decay → SSM → gated-norm
      run causally per token (a chunked conv kernel keeps the 3-deep sliding window in
      registers and writes the final state; the SSM state update is elementwise identical
      to `decode_step`'s).
- [ ] Attention appends the whole chunk's K/V for the layer first (one launch), then each
      query token `t` attends exactly the prefix `[0, pos+t+1)` — same online-softmax
      formulation, scale and `expf` as `c3_attn_decode_kernel`.
- [ ] `kv_pos(slot)` bookkeeping matches `decode_step` exactly (append at `pos+t`,
      attend with `cache_pos = pos+t+1`).
- [ ] MoE routing uses the existing `c3_moe_route_topk_kernel` with `n_tokens = C` — the
      per-token biased top-k selection, tie-breaking and `routed_scale` weighting are
      bit-identical to the sequential path.

### US4 — Expert-grouped MoE routing

As the engine, I want each MoE block to stream every needed routed expert from pinned RAM
to the VRAM pool **at most once per chunk**, then compute all tokens assigned to it.

**Acceptance criteria:**

- [ ] Per MoE block per chunk: one D2H readback of the chunk's top-k ids (one stream
      sync per MoE block, not per token), host-side bucketing of `(token, k)` slots by
      `gid`, one LRU acquire per distinct gid, one H2D per miss.
- [ ] All tokens assigned to an expert are computed before the next expert is processed;
      each `(token, k)` output lands in its own obuf slot so the combine's accumulation
      order (`w[0]*obuf[0] + ... + shared`) matches `decode_step` exactly.
- [ ] Routing weights stay on the card (D2H only the ids); the shared expert runs once
      as a GEMM over the whole chunk.
- [ ] The expert cache counters (`expert_hits`/`expert_misses`/`h2d_bytes`) still count
      every acquire; a zero-slot pool or all-pinned pool fails like `decode_step` does.

### US5 — need_logits gating

As the caller, I want `final_norm`, `lm_head` and `argmax` to run only when `need_logits`
is true.

**Acceptance criteria:**

- [ ] `need_logits=false`: no final-norm/lm_head/argmax launches, no final D2H sync;
      `*out_last_token` untouched.
- [ ] `need_logits=true`: the final norm + lm_head GEMV + argmax run on the chunk's last
      token only, using the existing single-token kernels (bit-identical tail to
      `decode_step`), and `*out_last_token` receives the argmax id after one sync.

### US6 — Wiring in c3_main (serve loop)

As the user, I want the GPU serve path to prefill in chunks when the prompt has more
than one token, with the single-token path untouched.

**Acceptance criteria:**

- [ ] `GpuEngine::step()` prefills tokens `0..N-2` via `prefill_chunk` calls
      (`need_logits=false`) and runs the final token through the chunked path with
      `need_logits=true` (or through `decode_step` — see Open Questions), for
      `req.prompt.size() > 1`.
- [ ] A 1-token prompt behaves exactly as today (zero chunk calls, one `decode_step`).
- [ ] `warmup()` and the decode phase keep calling `decode_step`; `decode_step` code is
      unchanged (byte-identical decode path).
- [ ] Token-range validation, KV-full errors and expert-pool errors surface with the same
      message shapes as today.
- [ ] The bridge exposes `c3_gpu_bridge_prefill_chunk(...)` as the only new C++-linkable
      entry point.

### US7 — Parity verification with documented numbers

As the maintainer, I want a chunked-vs-sequential parity check that prints exact numbers.

**Acceptance criteria:**

- [ ] A `--prefill-parity <n_tokens>` mode (or equivalent tool) on `strata-cascade3`
      runs the same prompt through (a) sequential `decode_step` and (b) chunked
      `prefill_chunk` from a reset slot, then compares: post-prefill first argmax token,
      last-token hidden state, and per-layer Mamba-2 conv/SSM states, printing
      max_abs / mean_abs / cosine for each comparison (like `c3_parity_check` does).
- [ ] Greedy continuation parity: after each prefill path, decode ≥8 tokens and compare
      the token sequences (end-to-end behavioral check that states match).
- [ ] Exact measured numbers (hardware, prompt, thresholds, results) are documented in
      the PR description. No claimed measurement without a real run.
- [ ] The mode needs a card + weights; on a machine without them it exits with a clear
      message (it is a tool, not a CI test — same status as `c3_parity_check`).

### US8 — Builds and existing tests stay green

**Acceptance criteria:**

- [ ] `cmake -S engine/src/cascade3 -B build -DSTRATA_CASCADE3_CUDA=ON` configures and
      builds (`strata-cascade3`, `c3_gpu_engine`, all tests).
- [ ] CPU-only configure (`STRATA_CASCADE3_CUDA=OFF`) still builds; existing ctest set
      (`c3_config_test`, `c3_e2e_test`, `c3_gpu_lru_test`, sibling tests) passes.
- [ ] `python tools/check` passes (or is reported with exactly what was not run, per
      CONTRIBUTING.md).
- [ ] The Q4G32 expert path (`--pack`) and the BF16 path (`--model-dir`) both compile and
      both prefill correctly.

## Non-goals

- No decode-path changes, no CPU-reference changes, no sampler changes (greedy only).
- No copy/compute overlap via a second CUDA stream (possible follow-up).
- No batched Q4G32 GEMM kernel (per-token GEMV loop within a resident expert is enough;
  possible follow-up).
- No docs/ changes beyond code comments (per the one-PR scope).

## Open Questions

1. **Last-token wiring:** the request's goal 2 implies the final chunk runs with
   `need_logits=true` (its last token gets logits inside `prefill_chunk`). The alternative
   is: all chunks with `need_logits=false` + one `decode_step` for the last token — that
   keeps the logits tail byte-identical to today's and shrinks the parity surface, at the
   cost of one extra tiny GEMV pass. Which wiring do you want for the serve loop? (Both
   branches of `prefill_chunk` get implemented either way; the parity tool exercises both.)
2. **"Matching decode_step state exactly":** bit-exactness is impossible for the batched
   path — every GEMM's FP32 reduce order differs from the GEMV's, so conv/SSM states match
   only to FP32-accumulation tolerance (the conv/ssm/gated-norm/attention math itself is
   replicated bit-identically; only the GEMM outputs feeding them differ in last bits).
   Proposed parity gates: states and hidden cosine ≥ 0.999 (tighter if measurement allows),
   first argmax equal on the tested prompts, exact numbers documented. Is this the
   intended reading, or do you want a stricter contract somewhere?
3. **Chunk size knob:** default 128 with a scratch-derived clamp (hard cap 256). Do you
   want a CLI/env override (e.g. `--prefill-chunk N`), or is a constant fine for v1?
4. **Scratch budget:** chunk scratch is ~252 KB/token (~32 MB at C=128, ~65 MB at C=256).
   `kGpuScratchBytes` in `c3_main.cpp` (32 MB, used to size the expert pool) would bump to
   64 MB so C=128 fits with margin — costing at most ~6 Q4G32 pool slots when VRAM is
   starved. Acceptable?
