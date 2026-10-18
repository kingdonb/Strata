# Requirements: GQA-Folded Attention — One K/V Read per KV-Head Group

## Background

Qwen3.6-35B-A3B (`qwen35moe`) on the Metal engine uses Grouped Query Attention: 16 query heads
share 2 KV heads (H/HKV = 8), head_dim 256, 10 full-attention layers. Today every query head reads
the same K/V cells independently — in `k_attn` (decode and chunk rows at n_pos ≤ 8,192 cells) and in
`k_attn_sk_part` (rows above that, or `STRATA_Q36M_ATTN_SK=1`) — an ~8x KV memory-traffic
multiplier that L2 is not catching.

Measured on the M2 (UD-Q2_K_XL, 2026-10-18, from the T3 data in docs/QWEN36_METAL_ROADMAP.md):
a 4,098-token prompt at `--ctx 16384` reads in ~243 s chunked vs ~245 s token-by-token — a wash,
because the parity contract keeps the KV re-read term identical on both paths (per-512-token chunk
cost grows 22 -> 40 s with position), and decode at pos ~4,100 runs 8 tok/s vs 17 at shallow
ctx-4096 positions. At depth the attention's KV reads bound both paths. T3's full matrix
(`tools/qwen35/q36_prefill_bench.py`, merged since) confirms it: the chunk path reads 1.24-1.51x
the token-by-token rate (best at 2K, shrinking with depth), nowhere near the 5x a `--prefill`
default flip needs — the flip was not taken, and the KV re-read is exactly the term that would
change that case. T4 (MTP speculative decoding) also merged: opt-in, off by default, and its draft
rows and verify windows run through the same shared attention helper this task folds.

The geometry (read at runtime from the GGUF; cross-checked against the upstream config:
`num_attention_heads: 16`, `num_key_value_heads: 2`, `head_dim: 256`) gives the fold factor 8 on this
model. The kernels must read H/HKV from the geometry, never hardcode it.

## User Stories

1. As an operator reading long prompts on Apple Silicon, I want the attention pass to read each
   KV-head group's K and V once and score all its query heads together, so prompt reads and
   deep-context decode stop paying the ~8x redundant KV traffic.
2. As a maintainer, I want the folded kernels behind the parity knob `STRATA_Q36M_ATTN_GQA=1`
   (the `STRATA_Q36M_ATTN_SK` pattern) with proven token parity, so the default path stays
   byte-identical until a measurement justifies flipping it.

## Acceptance Criteria

Gates 1-4 are the task's acceptance gates; 5-6 are the project's own rules applied to this change.
All measured on the same M2, same day, same build.

1. **Compilation**: `q36_compile_test` passes and creates all pipelines, including the three new
   folded ones.
2. **Parity**: forced fold (`STRATA_Q36M_ATTN_GQA=1`) is 10/10 token-identical vs the default path
   on the 10 parity prompts at `--ctx 4096` (`tools/qwen35/q36_solo_gate.py` +
   `q36_cmp_gate.py`). The T2 history (row-blocked split-K vs `k_attn` ULP differences flipped
   greedy tokens) means this gate in practice demands bit-parity of the attention arithmetic, not
   near-equality. Cross-checks, each 10/10 the same way: `STRATA_Q36M_ATTN_SK=1` with and without
   the fold, and `--mtp 2` with and without the fold (the MTP draft rows and verify windows run
   through the same shared helper — the check catches a missed threading, not new arithmetic).
3. **Chunk parity**: with the fold active, the chunked ladder (plain vs `--prefill 512`) remains
   10/10 identical (twice), and `q36_chunk_parity` stays all-OK.
4. **Deep-context acceleration, documented**: the measured speed delta on M2 for a 4,098-token
   read at `--ctx 16384` (TTFT/prompt tok/s — the ~243 s chunked baseline) and decode tok/s at
   depth (pos ~4,100 — the 8 tok/s baseline), fold off vs on, written into `docs/QWEN36_METAL.md`
   with what was measured, on what hardware, and the date. Protocol:
   `tools/qwen35/q36_prefill_bench.py --args "--native $Q36_MODEL --ctx 16384" --sizes 2048,4098
   --chunks 0,512 --rounds 3 --gen 128` (the tool appends `--prefill`, seeds ids per cell so the
   prefix matcher never hides a read, discards the warm-up, and records TTFT, prompt tok/s and
   decode tok/s per row), once with the env knob unset and once with it set, same build, same day;
   the 4,098 cells are the gate's required measurement, the 2K cell shows the depth trend.
5. **Default unchanged**: knob unset -> no new dispatches, kernels, or scratch on the default path;
   the base json matches the pre-change build's base json 10/10.
6. **Guards**: with the knob set, the engine refuses geometries where folding is impossible or
   pointless — H/HKV < 2 (no-op) or threadgroup staging past the 32 KB threadgroup ceiling —
   printing the numbers (the `head_dim 256` refusal pattern).

## Non-Goals

- No default flip of the fold, and no `--prefill` default flip (T3 measured and declined it: the
  flip stays behind the >=5x gate; the fold's numbers feed that question later).
- No MTP changes beyond the flag threading the shared helper already implies (T4 stays greedy-only,
  opt-in, off by default).
- No CUDA/HIP engine changes: the same redundancy exists in `src/qwen35/q36_engine.cu`, but this
  task is Metal-only and touches no shared headers.
- No FP16 KV cache (T5), or online-softmax rewrite of the default kernels.

## Open Questions

None. Geometry verified against the upstream config (H=16, HKV=2, head_dim 256 -> HG=8); the
engagement, knob, and default-path rules are settled by docs/QWEN36_METAL_ROADMAP.md T6; T3's
no-flip decision and T4's MTP landing (both merged ahead of this task) need no further decisions
from this spec — the fold threads through the helpers they already share.
