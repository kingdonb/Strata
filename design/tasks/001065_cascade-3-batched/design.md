# Design: Cascade-3 GPU Batched Chunked Prefill with Expert-Grouped MoE Routing

## 1. Current state (what the code does today)

`C3GpuEngine::decode_step(slot, token, out_token, stream, need_logits)`
(`engine/src/cascade3/gpu/c3_gpu_engine.cu:603`) runs one token through the 52-block trunk
(23 Mamba-2 'M', 23 MoE 'E', 6 NoPE attention '*' — `../c3_config.hpp`'s
`DEFAULT_PATTERN`). Per block: pre-norm RMSNorm → mixer → residual add. Key facts the
design builds on:

- Weights: trunk BF16 on card; Mamba-2 states FP32; KV cache BF16; compute buffers FP32.
  Routed experts (23x128 = 2944 gids, `gid = moe_idx*128 + expert_id`) live in a pinned
  host store with an LRU-managed VRAM pool (`C3GpuExpertLru`); storage is BF16
  (`--model-dir`) or Q4G32 packed rows (`--pack`).
- Every dense projection is a GEMV: `C3GpuBlas::gemv_bf16` is a `cublasGemmEx`
  (`OP_T, OP_N`, BF16 x BF16, `CUBLAS_COMPUTE_32F`, FP32 out) mapping row-major
  `W[rows x cols]` to column-major. **A GEMM is the same call with token count `n`
  instead of 1** — the batching helper is a near-clone.
- MoE block: gate GEMV → sigmoid → `c3_moe_route_topk_kernel(n_tokens=1)` → **D2H sync
  of 6 ids** → per k: LRU acquire + H2D on miss → expert up GEMV → squ-ReLU → down GEMV
  → shared expert GEMVs → combine kernel. One sync per MoE block per token.
- Mamba-2 block: `in_proj` GEMV → `c3_mamba2_conv_decode_kernel` (3-deep sliding window,
  state in global) → `c3_mamba2_dt_decay_kernel` → `c3_mamba2_ssm_decode_kernel`
  (per-idx serial 128-wide state loop) → `c3_mamba2_gated_norm_kernel` → `out_proj` GEMV.
- Attention block: q/k/v GEMVs → `c3_gpu_launch_kv_append` (one token at `pos`) →
  `c3_attn_decode_kernel` (one block per Q head, 128 threads, online softmax over
  `[0, pos+1)`, scale `1/sqrt(128)`, `expf`) → `wo` GEMV.
- Prefill loop: `c3_main.cpp` `GpuEngine::step()` calls `decode_tok_(..., need_logits)`
  per prompt token (PR #118: `need_logits=false` on 0..N-2).
- Scratch: `init()` allocates all buffers once (tracked in `vram_bytes_`); `h_stage_` is
  a tiny pinned readback stage (`(top_k+1)` ints). `c3_main.cpp` sizes the expert pool
  from free VRAM minus `kGpuScratchBytes` (32 MB) + `kGpuVramReserveBytes` (512 MB).

## 2. The API

```cpp
// C3GpuEngine (gpu/c3_gpu_engine.hpp), beside decode_step:
cudaError_t prefill_chunk(int slot, const int* tokens, int n_tokens,
                          int* out_last_token, bool need_logits, cudaStream_t stream);

// Bridge (c3_gpu_bridge.{hpp,cu}), beside c3_gpu_bridge_decode_step_ex:
int c3_gpu_bridge_prefill_chunk(C3GpuBridge engine, int slot, const int* tokens,
                                int n_tokens, int* out_last_token, void* stream,
                                bool need_logits);
```

Semantics: process `tokens[0..n_tokens-1]` in order through the whole trunk for `slot`,
advancing Mamba-2 states and KV planes exactly as `n_tokens` sequential `decode_step`
calls would (to FP32-accumulation tolerance — see §6). When `need_logits`, run the
final-norm/lm_head/argmax tail on the chunk's **last** token and write `*out_last_token`.

`decode_step` is not modified.

## 3. Chunk dataflow (block-major over the chunk)

The chunk is C tokens; per-block scratch is reused across the 52 blocks. `pos` = the
slot's KV position at chunk start.

```
tokens (host, pinned stage) --H2D--> d_tok_ [C]
d_xc_ [C x 2688] f32      <- embed gather (bf16 rows of d_tok_)
for each block bi in 0..51:
    rmsnorm_batch: d_xnc_ [C x 2688]  (grid C, block 256 — same math per token)
    MAMBA2 'M':
        f32->bf16 chunk               (existing kernel, n = C*2688)
        in_proj GEMM                  (rows 10304, cols 2688, n = C) -> d_ipc_ [C x 10304]
        conv_chunk kernel             (per channel, register sliding window over t=0..C-1;
                                       reads d_ipc_ rows, writes d_conv_outc_ [C x 6144],
                                       final state -> slot conv state)   [causal]
        dt_decay_batch                (grid C, block 64)                  [per token]
        ssm_chunk kernel              (one warp per idx; state elems in registers;
                                       state update elementwise identical; y -> d_yc_)
        gated_norm_batch              (grid C x 8 groups, block 512)      [bit-identical math]
        bf16 + out_proj GEMM          (rows 2688, cols 4096, n = C) -> d_moutc_ [C x 2688]
    ATTENTION '*':
        q/k/v GEMMs                   (4096/256/256 x 2688, n = C)
        kv_append_chunk               (one launch: token t -> pos + t)    [causal]
        attn_prefill kernel           (grid (32 heads, C); query t attends [0, pos+t+1);
                                       same online-softmax math as decode kernel)
        bf16 + wo GEMM                (rows 2688, cols 4096, n = C)
    MOE 'E':
        gate GEMM (128 x 2688, n = C) -> d_gate_logc_ [C x 128]
        sigmoid (n = C*128, existing kernel)
        c3_moe_route_topk_kernel(n_tokens = C) -> ids/w [C x 6]  (device)
        D2H ids (pinned stage, ONE sync per MoE block)
        host: bucket (token, k) slots by gid; for each distinct gid in first-seen order:
            LRU acquire (hit/miss counters as today); on miss one H2D of the expert
            BF16:  gather rows (block-level, see below) -> up GEMM (1856 x 2688,
                   n = n_assigned) -> squ-ReLU -> bf16 -> down GEMM (2688 x 1856,
                   n = n_assigned) into the group's Wg rows
            Q4G32: for each assigned token: c3_q4g32_cuda_gemv(up) -> ReLU2 ->
                   c3_q4g32_cuda_gemv(down) into its obuf slot
        scatter Wg -> obuf slots via the permutation (one kernel)
        shared expert GEMMs (3712/2688 x 2688, n = C)
        moe_combine_batch (grid C, block 256 — same accumulation order per token)
    residual add: existing c3_gpu_residual_add_kernel, n = C*2688 (in place on d_xc_)
if need_logits:
    final_norm (existing kernel on the last row) -> bf16 -> lm_head GEMV -> argmax
    -> D2H via h_stage_ (existing) -> *out_last_token
kv_pos(slot) = pos + C
```

**Syncs per chunk:** 23 (one per MoE block) + 1 (argmax when `need_logits`). For the
5,662-token prompt at C=128: ~45 chunks x 24 ≈ 1,080 syncs vs ~136,000 today.

## 4. Expert grouping in detail

Per MoE block, after the routing D2H the host holds `ids[C x 6]` (int) in pinned memory.
Weights stay on the card (`d_gate_wc_ [C x 6] f32`) — the combine reads them there.

- Build the permutation `perm[C*6]`: slot p ↦ (token, k), sorted stable by
  `gid = moe_idx*128 + ids[t][k]` (first-seen gid order; any order is numerically fine —
  each (token,k) writes its own obuf slot).
- One pinned H2D of `perm` + one gather kernel: `Xg[p] = x_bf16c_[perm[p].token]`
  (`Xg [C*6 x 2688] bf16`, ~4 MB at C=128).
- Per group g (contiguous perm range `[g0, g1)`):
  - up GEMM: `A = Xg + g0*2688`, `n = g1-g0` → `h` FP32 (work buffer `C*3712` floats,
    shared path's size covers 1856).
  - `c3_moe_cuda_squ_relu` (existing, `n = n_assigned*1856`), f32→bf16 (existing).
  - down GEMM: rows 2688, cols 1856, `n = n_assigned`, output at
    `Wg + g0*2688` (row-major `[C*6 x 2688]` work buffer, ldc trick not needed since the
    group's perm rows are contiguous).
- One scatter kernel per block: `obufc_[t][k][d] = Wg[p][d]` via `perm` (grid-stride over
  `C*6*2688`).
- Launch count per BF16-expert block ≈ `4 * n_distinct_groups + ~8`. At C=128 with ~80
  distinct experts/block: ~330 launches/block → ~7.5k/chunk (~0.3 ms/token of launch
  overhead at ~5 µs/launch). Acceptable for v1; larger chunks amortize further.

Q4G32 experts cannot go through cuBLAS: within a group, loop the assigned tokens calling
the existing `c3_q4g32_cuda_gemv` twice per token (up → ReLU2 → down into
`obufc_ + t*6*2688 + k*2688`). The expert is already resident in VRAM — the loop costs
GEMV time but **zero PCIe traffic**, which is the point of grouping.

The routed-GEMM/GEMV outputs for a `(token,k)` slot land exactly once; the
`moe_combine_batch` kernel keeps `decode_step`'s accumulation order
(`w[0]*obuf[0] + ... + w[5]*obuf[5] + shared`) per token.

## 5. New kernels and helpers (all in `gpu/c3_gpu_engine.{hpp,cu}`, single-TU pattern)

| Kernel / helper | Shape | Numerics vs sequential decode_step |
|---|---|---|
| `c3_gpu_embed_gather_kernel` | tokens[C] → x rows | bit-identical (pure bf16→f32) |
| `c3_gpu_rmsnorm_batch_kernel` | grid C, block 256 | bit-identical (same reduce order, token-indexed clone of the existing kernel) |
| `c3_gpu_conv_chunk_kernel` | per channel, register window | bit-identical formula/order; state written once at end |
| `c3_gpu_dt_decay_batch_kernel` | grid C, block 64 | bit-identical |
| `c3_gpu_ssm_chunk_kernel` | one warp per idx (4096 warps), 4 state elems/lane | state update elementwise identical; y's 128-dot reduces in warp-tree order (tolerance) |
| `c3_gpu_gated_norm_batch_kernel` | grid (C, 8), block 512 | bit-identical per (token, group) |
| `c3_gpu_kv_append_chunk_kernel` | grid C, block 512 | bit-identical writes at pos+t |
| `c3_gpu_attn_prefill_kernel` | grid (32, C), block 128 | bit-identical per query token (decode kernel + token dimension; cache_pos = pos+t+1) |
| `c3_gpu_moe_combine_batch_kernel` | grid C, block 256 | bit-identical accumulation order |
| `c3_gpu_scatter_obuf_kernel` | perm-driven scatter | pure copy |
| `C3GpuBlas::gemm_bf16` | clone of gemv_bf16 with n | cuBLAS reduce order differs from GEMV (tolerance) |

Reused unchanged: f32↔bf16 conversions, sigmoid, residual add, argmax pair, squ-ReLU,
`c3_moe_route_topk_kernel` (n_tokens = C), `c3_q4g32_cuda_gemv`, the MoE route kernels,
the single-token rmsnorm/lm_head/argmax tail.

New scratch buffers (allocated in `init()`, freed in `destroy()`, all sized for
`max_chunk_`): `d_tok_`, `d_xc_`, `d_xnc_`, `d_xbf16c_`, `d_ipc_`, `d_conv_outc_`,
`d_yc_`, `d_ybf16c_`, `d_moutc_`, `d_qc_`, `d_kc_`, `d_vc_`, `d_headsc_`, `d_gate_logc_`,
`d_gate_sc_c_`, `d_gate_ids_c_`, `d_gate_wc_`, `d_obufc_`, `d_wg_`, `d_moehc_`,
`d_moehc_bf16_`, `d_xg_`, `d_perm_`, plus a pinned stage for token ids + routing ids +
perm (one `cudaHostAlloc`, a few KB). Decode-path buffers and `h_stage_` untouched.

**Chunk cap:** `max_chunk_ = clamp(kC3GpuPrefillMaxTokens /*256*/, 1, scratch_budget /
per_token_bytes)`. Per-token chunk scratch ≈ 252 KB (ip 10304 + conv_out 6144 + y 4096 +
obuf 16128 + moe_h 3712 + q/heads 4096 + x/x_norm/m_out 3x2688 + gate 2x128 + kv 512 +
bf16 halves + gather 2688bf16 ≈ 63k f32-equiv). With `kGpuScratchBytes` bumped 32→64 MB
in `c3_main.cpp`, C=128 fits with ~2x margin; the pool loses ≤ ~6 Q4G32 slots worst-case.

## 6. Numerics contract (parity)

The engine's existing contract: "CPU parity is by tolerance for the cuBLAS pieces". The
same applies chunked-vs-sequential **on the GPU**: every GEMM's FP32 reduce order differs
from the GEMV's, so downstream values differ in last bits even though every hand-written
kernel replicates `decode_step`'s math and order exactly (§5 table). Consequences:

- Mamba-2 states: bit-exact *given identical inputs*; inputs differ in last bits → states
  agree to high cosine (expected ≥ 0.9999; exact numbers measured and documented).
- Hidden state / logits: cosine-level parity (expected ≥ 0.999).
- First argmax: expected equal; a near-tie flip is possible and must be documented if seen.
- Greedy continuation (≥8 tokens): expected identical; a divergence pinpoints a real bug,
  not a rounding artifact, unless it follows a documented argmax flip.

The parity mode (§7) prints the measured numbers; the PR documents them verbatim.

## 7. Parity mode (in `c3_main.cpp`, inside the `STRATA_CASCADE3_HAS_GPU_ENGINE` guard)

`strata-cascade3 --model-dir <dir>|--pack <pack> --prefill-parity <n_tokens>`
[`--parity-tokens-file <f>`]:

1. Loads weights the normal way (reuses `GpuEngine`'s loader — no duplication).
2. Path A: `reset_slot(0)` → sequential `decode_step` over n synthetic tokens
   (deterministic LCG ids in `[0, vocab)`, or file-provided ids), `need_logits=true` only
   on the last; snapshot via new debug accessors.
3. Path B: `reset_slot(0)` → `prefill_chunk` loop (default 128, final chunk
   `need_logits=true`); same snapshots.
4. Prints one row per comparison (states per layer kind, hidden, first argmax, 8-token
   greedy continuation) with max_abs / mean_abs / cos, PASS/FAIL against the thresholds,
   then exits 0/1.

Debug accessors (engine + bridge, clearly marked debug-only, not for the serving path):
`c3_gpu_bridge_debug_read_hidden(engine, slot, float* host, stream)` (the last token's
pre-final-norm residual stream) and `c3_gpu_bridge_debug_read_states(engine, slot, float*
conv_host, float* ssm_host, stream)` (~50 MB D2H, test-only). These give the cos/max_abs
numbers the requirements demand without exposing internals to the serve loop.

Real-prompt numbers: feed the file mode tokens produced by `cascade3_tokenizer.py`
(PR #117). Synthetic ids exercise identical math.

## 8. Wiring in `c3_main.cpp`

`GpuEngine::step()`, the `generated.empty()` branch:

```cpp
const size_t n = req.prompt.size();
if (n > 1) {
    size_t i = 0;
    while (i < n) {
        const int c = (int)std::min<size_t>(engine_chunk(), n - i);   // engine's clamp
        const bool last = (i + c == n);
        prefill_chunk_(cur_slot_, req.prompt.data() + i, c, tok, err, last /*need_logits*/);
        i += c;
    }
} else {
    decode_tok_(cur_slot_, req.prompt[0], tok, err, /*need_logits=*/true);
}
```

(Per Open Question 1: if the user prefers, the final chunk runs `need_logits=false` and
the last token goes through `decode_step` — a two-line change either way.)

`warmup()` and the `generated` branch stay on `decode_tok_`. The perf line, slot
round-robin and `reset_perf_stats()` are untouched.

## 9. Alternatives considered

- **Reuse existing per-token kernels in a chunk loop** (GEMMs only): smallest diff, but
  keeps ~10 small launches per block per token (conv/dt/ssm/gated-norm/append/attend ≈ 6
  launches x 52 blocks) — ~25k launches/chunk. The batched kernels cut this ~3x further
  and are each a small, well-understood clone. Chosen: batched kernels.
- **Second stream to overlap expert H2D with compute**: real win on paper (~0.8 ms per
  missed expert), but it breaks the engine's one-stream invariant and the LRU
  copy-before-use ordering needs events. Deferred; noted as follow-up.
- **cublasLt with fused ReLU epilogue** for the grouped expert GEMMs: saves 2 launches per
  group but adds a cublasLt dependency and BF16-output questions. Deferred.
- **Batched Q4G32 GEMM** (warp-per-row + token dimension): possible follow-up; the
  per-token GEMV loop already removes the PCIe bottleneck for packs.

## 10. Notes for the implementer (codebase patterns)

- Single-TU rule: `gpu/c3_gpu_engine.cu` compiles all sibling kernel headers under their
  implementation macros; new kernels go in `gpu/`, declared in the `.hpp` under
  `__CUDACC__`, defined in the `.cu`. Never link `c3_gpu_engine` beside the
  `c3_<name>_cuda` libraries.
- Stream discipline: every launch/memcpy/cuBLAS call takes the caller's `stream`; the GEMM
  helper must rebind the handle (`cublasSetStream`) per call like `gemv_bf16` does.
  `cudaStreamSynchronize` only where the design says (routing readback, argmax).
- Error style: `C3_GPU_CUDA_CHECK(...)` + early `return cudaErrorInvalidValue` for bad
  args; the bridge forwarders return `int(cudaError_t)`.
- The `Bridge*` structs must keep mirroring the CUDA-side structs (static_asserts in
  `c3_gpu_bridge.cu`) — adding methods only, no struct changes.
- `prefill_chunk` must not allocate: everything comes from `init()`'s pools.
- The `moe/` route kernels already take `n_tokens` — do not modify them.
- The 5060 Ti is `sm_120`; the build floor is sm_80 — keep kernels arch-neutral (no sm_90+
  features), `CMAKE_CUDA_ARCHITECTURES` stands as configured.
- Affects `compute_resident_slots` only via the `kGpuScratchBytes` constant (32→64 MB);
  no plan-file changes.
- Comment style: the repo's docs rules apply to code comments too — plain words, short
  sentences, measured claims only.
