# Requirements: Parallel Associative Scan & 2D Tiled GEMM for Metal Prompt Prefill

## Background

The Qwen3.6-35B-A3B Metal engine (`metal/src/engine/q36_metal.cpp`) reads prompts through the chunked
prefill built by tickets B & C — 000677 (chunk parity green: 38/38 harness stages, ladder 10/10
token-identical) and 000678 (the `q36_prefill_bench.py` matrix and the measured flip decision) — both
merged; ticket 000680 (`--kv-f16`, PR #10) is merging in parallel and is treated as merged here. The
chunk path batches everything it can, but two components stay token-sequential **by design** (the T2
bit-parity contract):

- **GDN recurrence** — `k_gdn_chunk` (q36.metal L1247): one dispatch, grid (48 value heads) × 128
  threads; each thread owns one state row and walks all T tokens serially, 2 threadgroup barriers and
  ~384 MACs per thread per token. A 512-token chunk = 512 serial iterations, in every GDN layer of
  every chunk.
- **Dense projections** — `push_c_gemv` → `k_gemv_c_<type>` (q36.metal L879): a batched GEMV whose
  weight rows are re-dequantized once per token row. The dequant arithmetic (not the MACs) scales
  with T, so a 512-row chunk re-pays each dense matrix's full dequant ~512 times.

Measured baseline (M2, UD-Q2_K_XL, docs/QWEN36_METAL.md §6): 4,096-token prompt 321 s token-by-token
/ 225 s at `--prefill 512` (12.8 / 18.2 tok/s); 8,192: 823 s / 647 s. The chunk path reads only
1.24–1.51x the token-by-token rate — nowhere near the ≥5x a default change needs.

This ticket is docs/QWEN36_METAL.md §4 Priority 2 ("Tiled GEMM & Associative Scan for Fast Prefill",
projected 1,500–3,000+ tok/s) landed as ticket D after B & C. It deliberately relaxes the T2 parity
contract: reassociating the scan and switching operands to fp16 change floating-point order, so the
gates become **empirical** — measured kernel error bounds vs the sequential kernels plus the 10-prompt
ladder — with the sequential path kept as the selectable fallback, instead of bit-identity by
construction. The CUDA engine already ships this trade-off for its chunked prefill (chunk-size KL
3.6–4.2e-3 vs the 512 chunk, top-1 agreement 44–48 of 48 teacher-forced rows, documented in
docs/QWEN36.md), so this is an accepted repo pattern, not a new one.

## User stories

1. As a Metal-engine user sending multi-thousand-token prompts, I want the GDN recurrence evaluated as
   a parallel associative scan and the dense projections multiplied on the matrix units, so a 4K
   prompt's TTFT drops from minutes toward seconds.
2. As a maintainer, I want the new paths opt-in behind env knobs with the sequential kernels as the
   selectable fallback, so the released no-flag path stays byte-identical until a measured table says
   otherwise (the repo's measured-default rule).
3. As a maintainer, I want the parity gates restated for the reassociated path — kernel-level error
   bounds vs the sequential kernels, the 10-prompt ladder passed empirically, any token divergence
   measured and documented (the CUDA chunk precedent) — instead of bit-identity.
4. As a maintainer reading docs/QWEN36_METAL.md, I want the before/after benchmark table (prompt size,
   knob combination, TTFT, prompt tok/s, date, hardware) and the flip decision recorded in the doc's
   measured-numbers style.

## Scope

In:
- **GDN parallel associative scan.** Port the WY/UT chunked form (GC = 32 tokens) — already
  implemented and parity-proven for the mac-kern chain in `metal/kernels/gdn_prompt.metal`
  (`gdn_cprep` / `gdn_cstate` / `gdn_cout`, harness `metal/tests/gdn_prompt_parity.cpp`, match to the
  sequential recurrence at rel < 1e-5) — to the q36 chunk path's layouts and stage split, behind
  `STRATA_Q36M_GDN_WY=1`: a per-token prep kernel (q/k RMS norms, gates — `k_gdn_chunk`'s exact
  arithmetic re-placed, parallel over tokens), the three WY kernels, `k_gated_norm_chunk` unchanged.
  The sequential depth per layer-chunk drops from T tokens to T/32 chunk-steps; the prep, cprep and
  cout stages are fully parallel over (head, token/chunk).
- **2D tiled GEMM for the dense chunk projections.** Port the mac-kern chain's fp16 dequant-once +
  MetalPerformancePrimitives matmul2d pattern (`metal/kernels/dense_mm.metal` `dq_f16` + `gemm_f16`,
  already compiled and running in this same binary via the `window.cpp` chain) to the q36 chunk path's
  dense matrices behind `STRATA_Q36M_DENSE_MMA=1`: dequant each dense matrix to fp16 once per chunk,
  then the T × n_out × n_in product on 2D TM×TN tiles. The large dense matrices only (qkv, attn_gate,
  ssm_out, the QSA q/k/v/attn_output, the shared-expert gate/up/down); router, alpha, beta and the
  routed experts keep the parity GEMVs.
- Gates and evidence: compile-test entries, new `q36_chunk_parity` stages, the empirical 10-prompt
  ladder, the knobs-off byte-identity check, the published bench matrix, the flip decision, docs.

Out (non-goals):
- The routed experts' chunk GEMVs (`k_expc` / `k_gemv_lpr8`) stay as they are — they are the follow-up
  lever if the measured table shows them dominating after this ticket (one change per PR).
- The QSA attention kernels and their per-row dispatch sequence: owned by T6 (GQA fold, merged,
  `STRATA_Q36M_ATTN_GQA=1`, its measured delta is pending in docs §8); not touched here, only
  composed with.
- The mac-kern prompt chain (`metal/src/engine/window.cpp` + `prompt_chain.inc`) and every
  CUDA/HIP/SYCL file: untouched. No behavior change with the knobs off.

## Acceptance criteria

- **AC1 — Default path byte-identical.** With both knobs unset, the engine binary behaves exactly as
  the last release: the no-flag base json over the 10 parity prompts is 10/10 token-identical to the
  pre-change build's base json (the `q36_solo_gate.py` + `q36_cmp_gate.py` compare), and the new
  pipelines compile only when a knob is on (the `init_prompt` pattern).
- **AC2 — Harness green.** `q36_chunk_parity` reports all previous stages OK plus the new ones: the
  prep kernel bit-identical to `k_gdn_chunk`'s inline norms/gates; the WY trio vs `k_gdn_chunk` within
  the measured bounds (target: y rel < 1e-5, final state rel < 1e-5 — the same scheme
  `gdn_prompt_parity.cpp` uses vs the decode step, ragged T included, e.g. T ∈ {1, 3, 37, 300, 512});
  the MMA dense stage vs `k_gemv_c` within its measured bounds (target: rel < 1e-3, fp16 operands).
- **AC3 — Compile test.** `q36_compile_test` creates every new pipeline (prep, cprep/cstate/cout, the
  fp16 dequant and matmul kernels) and stays green.
- **AC4 — Empirical ladder.** With the knobs on, the 10 parity prompts (greedy, 128 tokens, the
  documented `q36_solo_gate.py`/`q36_cmp_gate.py` run) produce 10/10 token-identical output vs the
  sequential path, run twice. If a prompt diverges on a near-tie, the gate is not met: the knobs ship
  opt-in only, and the divergence is measured (first-divergence token, teacher-forced KL via
  `tools/qwen35/kl.py`, the CUDA-precedent metrics) and documented — never silently accepted.
- **AC5 — MTP composes.** With the knobs on, `--mtp 2` (whose verify window runs through the chunk
  path) passes the same empirical 10/10 vs `--mtp 0` with the knobs off, and the knob is read once per
  run so verify and commit cannot take different paths.
- **AC6 — Measured table.** `q36_prefill_bench.py` measures, on the M2, prompt sizes {2048, 4096} ×
  {sequential chunk path (knobs off), new path (knobs on)}, median of 3 rounds after a discarded
  warm-up, TTFT and prompt tok/s per cell — plus the per-part GDN timings (`k_gdn_chunk` vs prep +
  cprep/cstate/cout at T = 512 and 2048) and the dense per-matrix timings (`k_gemv_c` vs dequant +
  matmul) from a harness bench mode. The table lands in docs/QWEN36_METAL.md with the date, hardware,
  model file and build.
- **AC7 — Flip decision by measurement.** The chunk path's kernel selection flips to the new path by
  default only if the measured table shows the ≥5x bar the repo requires for a default change on every
  measured size; otherwise the knobs stay opt-in and the doc states that with the numbers. Any flip
  keeps `--prefill 0`-style explicit escape hatches and re-runs the AC1 byte-identity check under the
  new default.
- **AC8 — Memory accounted.** The fp16 arena and WY scratch (sized by the chunk length C) join the
  startup working-set refusal when the knobs are on, with the same stderr shape as the existing chunk
  buffers' accounting.

## Constraints

- The Linux sandbox cannot build or run Metal: every push ends with a request to build
  (`cmake --build build-metal`) and run the gates on the M2; host C++ gets a `g++ -fsyntax-only` pass
  where headers allow. One fix per Mac round; pasted console evidence decides the next step.
- Land as two PR slices on the feature branch (GDN scan first, then the MMA dense), each slice with its
  gates green — the project's one-change-per-PR rule applied at slice granularity.
- The M2 race lesson stands: one command buffer per layer, every intra-layer dependency the barrier'd
  dispatch pattern the harness verifies stage by stage.

## Open Questions

1. **The absolute "<2 s" target vs the M2 FLOP floor.** A 4K prompt through a 3B-active model is
   ~24.6 TFLOP (2 × 3e9 × 4,096); <2 s needs >12 TFLOPS sustained on the M2's matrix units — above
   anything measured on that hardware, and this ticket does not change the routed experts' kernels.
   Proposed: treat the measured multiplier (the AC6/AC7 table, vs the 1.24–1.51x baseline) as the gate
   and the <2 s as the §4 aspiration the docs report against. Confirm — or confirm the experts go
   MMA in this ticket too, which is the only way <2 s becomes plausible.
2. **Knob surface.** Two env knobs (`STRATA_Q36M_GDN_WY=1`, `STRATA_Q36M_DENSE_MMA=1`, the
   `STRATA_Q36M_ATTN_*` pattern) vs one combined knob/flag. Proposed: two env knobs (independent
   attribution, independent fallback), no new CLI flag.
3. **If the empirical 10/10 ladder fails** on near-ties with the knobs on: is opt-in-with-documented-
   divergence an acceptable ship state (the CUDA chunk precedent), or is 10/10 a hard ship gate for
   the knobs as well? Proposed: 10/10 is hard for any default flip; opt-in may ship with the divergence
   documented per AC4.
4. **WY chunk width.** GC = 32 is what exists and what is parity-proven. If the M2 profile shows the
   cstate serial walk mattering, GC = 64 (template variant, halves the serial steps) is the first
   thing to try before any segmented two-pass scan. Proposed: ship GC = 32; treat 64 as a measured
   follow-up inside the same slice only if cstate dominates.
