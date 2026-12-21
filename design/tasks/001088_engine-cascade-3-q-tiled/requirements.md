# Requirements: Cascade-3 Q-Tiled FlashAttention-2 Prefill (Br=4/8)

## Problem

On `chudmax` (RTX 5060 Ti 16 GB), the live `0.1.89.1` engine log (2026-12-21) shows 512-token
chunk prefill time drifting linearly with context: 1,205 ms (425 tok/s) at 8K context to
1,511 ms (339 tok/s) at 15.7K — about +40 ms per +1K of context. Decode is already flat
(FlashDecoding Split-K handles long contexts); only the chunked prefill attention drifts.

Root cause (read of `engine/src/cascade3/gpu/c3_gpu_engine.cu`, `c3_gpu_attn_prefill_kernel`,
lines 843–921 on current main): the grid is `(kNKVHeads=2, n_tokens=512)` — one CTA per query
token — so all 512 query tokens of a chunk independently re-read the entire `[0..pos+t]` KV
prefix from VRAM. Arithmetic agrees with the measured ~49.4 GiB of redundant KV reads per
512-token chunk at 16K context (~50 GiB across the 6 attention layers; ~400 GiB at 128K).
Every KV byte is read ~n_tokens times; tiling Br query tokens per CTA divides that by Br.

## User Stories

1. **Long-context serving is not slower as the conversation grows.** A user reading a 16K-token
   prompt on chudmax gets chunk prefill times that no longer climb +40 ms per 1K of context.
2. **Outputs do not change.** Generations (greedy or sampled) are identical to today's; only the
   schedule of the same online-softmax math changes.
3. **No new memory cost.** Zero extra VRAM, zero register spills — the same 8 KiB shared-memory
   tile, the same buffers.

## Acceptance Criteria

**Correctness (must all hold):**
- [ ] New tiled kernel vs the pre-change kernel, same synthetic inputs (cache, Q, scale, pos,
      n_tokens): max abs diff of the `[n_tokens x 4096]` output ≤ 1e-4 (0.0 expected — each
      query row processes the same visible KV in the same order with the same ops). The GPU
      parity check runs on a real card (chudmax) and skips cleanly without one.
- [ ] Causal boundary exact: a query token's visible prefix is `[0, pos+t+1)` — nothing more.
      Covered at pos 0 (fresh), misaligned pos (63), 256, 4K, ~16K; chunk sizes 1, 4, 5, 7, 8,
      128, 511, 512 (tail groups where `n_tokens % Br != 0`).
- [ ] CPU suites pass unchanged: the cascade3 tree's ctest binaries and the gpu directory's
      standalone ctest (no GPU needed). The decode path is untouched.
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems (baseline today: 74
      files carry provenance wording, 0 problems).

**Register/SMEM budget (must hold):**
- [ ] ptxas reports 0 bytes spill (STACK 0, LOCAL 0) for every instantiated prefill kernel at
      the shipped Br, for each compiled sm_ — verified via `-Xptxas=-v` in the CUDA Docker
      compile (no card needed).
- [ ] Shared memory stays 8 KiB per CTA (`s_k[16][128]` + `s_v[16][128]` bf16); no new device
      allocations anywhere.

**Performance (measured on chudmax, same-day before/after, run-to-run variance noted):**
- [ ] The 512-token chunk prefill slope vs context is measurably lower than the 2026-12-21
      baseline (+40 ms/1K); the attention kernel's own KV traffic drops by exactly Br.
      Report the end-to-end slope and prefill tok/s at ~1K, 8K, 16K (doc protocol also lists
      64K/120K) — the reduction is proportional to attention's share of the slope, since expert
      PCIe H2D streaming shares the same DRAM.
- [ ] Short-context (≤1K) chunk time and decode tok/s unchanged within noise (decode kernels
      are not touched; verify with the existing decode parity/split-K path).

**Process (must all hold):**
- [ ] Change is confined to `engine/src/cascade3/gpu/` (kernel + launcher + header declaration +
      new parity test + its CMake registration). No other engine, no other area.
- [ ] The whole check runs before merge: `python3 tools/check` (not just the changed folder).
- [ ] PR goes to the **kingdonb/Strata fork only** — never to upstream Niko1221/Strata. Title
      starts with `[Engine]`. `.github/pull_request_template.md` is filled verbatim, in order,
      with measured numbers, exact commands, commit SHAs and hardware. PR stays Draft until the
      chudmax parity run and benchmarks are recorded.

## Open Questions

- If the chudmax A/B between Br=4 and Br=8 cannot be produced in the implementation window,
  confirm shipping Br=4 (spill-free by budget, already a 4x traffic cut) with Br=8 left as a
  one-constant follow-up is acceptable. The default decision rule is in design.md.
- None besides that.
