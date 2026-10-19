# Implementation Tasks: Parallel Associative Scan & 2D Tiled GEMM for Metal Prompt Prefill

## Slice 1 — GDN parallel associative scan (`STRATA_Q36M_GDN_WY=1`)

- [x] Add the per-token prep kernel `k_gdn_prep_c` to q36.metal: reads `conv_out_c`, produces `qn`/`kn`/`vc`/`gb` using `k_gdn_chunk`'s exact norm/gate arithmetic and reduction order (bit-identical by construction); grid parallel over (head, token)
- [x] Port the WY trio (`gdn_cprep_c`, `gdn_cstate_c`, `gdn_cout_c`) from `metal/kernels/gdn_prompt.metal` to the q36 state layout `S[(h*D + i)*D + j]` and buffers, GC = 32, ragged-T guards intact
- [x] Add a `--bench` mode to `metal/tests/q36_chunk_parity.cpp`: `k_gdn_chunk` vs prep + trio per-part timings at T = 512 and 2048 (published before any engine swap, per design)
- [x] Add harness stages: prep bit-exact vs `k_gdn_chunk`'s inline norms/gates; WY trio vs `k_gdn_chunk` (y and final state rel < 1e-5, T ∈ {1, 3, 37, 300, 512}); extend `q36_compile_test`'s kernel list
- [x] Wire the knob in `q36_metal.cpp`: read `STRATA_Q36M_GDN_WY` once in `run()`, compile the new pipelines in `init_prompt` only when on, dispatch the new sequence per GDN layer, scratch buffers sized for the run's largest chunk and counted into the startup working-set refusal
- [x] M2 round 1 (build, then on the Mac): `q36_chunk_parity` all-OK, `q36_compile_test` green, knobs-off base json 10/10 vs pre-change build (byte-identity), GDN-knob-on ladder 10/10 twice, per-part timings recorded — **GREEN (M2 24GB, UD-Q2_K_XL, commit 4836ba99, 2026-10-18): compile clean after 4836ba99's HV fix; parity all-OK (wy out rel 2.51e-07, wy S rel 1.21e-07; 2-chunk T=40: rel 2.99e-07 / 1.26e-07); byte-identity 10/10; ladder 10/10 twice; `--mtp 2` with the knob 10/10 vs base (12.9 tok/s); TTFT −40-44% on short chunks (p01 1917→1090 ms, p02 1952→1118 ms, p08 2247→1258 ms); bench: T=512 k_gdn_chunk 167.730 ms → WY 11.476 ms (14.6x), T=2048 670.919 → 44.942 ms (14.9x)**

## Slice 2 — 2D tiled GEMM for the dense chunk projections (`STRATA_Q36M_DENSE_MMA=1`)

- [x] Port `act_f16` / `dq_f16<F>` / `gemm_f16<TM,TN,SG>` from `metal/kernels/dense_mm.metal` into the q36 chunk library (or reuse the donor lib), with the q36 dense matrices' type set covered — done as `metal/kernels/q36_dense.metal`, a verbatim donor copy (+3 dq types), compiled only when the knob is on with the donor set quant+units+mma
- [x] Add `push_c_gemm` mirroring `push_c_gemv` for the eligible matrices (qkv, attn_gate, ssm_out, QSA q/k/v/attn_output, shared-expert gate/up/down); router/alpha/beta and routed experts unchanged; fp16 arena (2 × 40 MB) + accounting in `init_prompt` and the working-set refusal — done with ONE arena (the per-layer graph's dispatches are barrier-ordered, so there is nothing to ping-pong into); arena sized from the model's actual tensors whose type has a dq pipeline; already counted by the working-set gate (allocation order)
- [x] Add the harness stage: MMA dense vs `k_gemv_c` (rel < 1e-3) for each eligible matrix at T = 512; extend the compile test; extend the bench mode with per-matrix `k_gemv_c` vs dequant+matmul timings — the parity stage runs at the harness geometry (T = 8, M = 8 inside a 64-row tile, NOUT = 96 inside two 64-wide tiles: the ragged-tile clamp the reviewer flagged); the T = 512/2048 timings live in the bench (attn_qkv shape, Q4_K + Q2_K)
- [x] Wire the knob (same read-once pattern; composes with the GDN knob, SK and GQA folds)
- [~] M2 round 2: `q36_chunk_parity` all-OK, compile test green, knobs-off byte-identity 10/10, both-knobs-on ladder 10/10 twice, `--mtp 2` with knobs on 10/10 vs `--mtp 0`, per-part timings recorded — folded into the same branch as slice 1 (PR #11 carries both); **handed to the M2 team: pull to 3dca4b47 and run the same gate list — the compile test's MMA-lib block, the six `mma <type>` parity stages (rel < 1e-3), the MMA-knob ladder, both-knobs + `--mtp 2`, and the bench's dense rows**

## Measurement, docs, and the flip decision

- [ ] Bench matrix on the M2 with `q36_prefill_bench.py`: sizes {2048, 4096} × {knobs off, GDN only, GDN+MMA}, plus one fold-on (`STRATA_Q36M_ATTN_GQA=1`) row at 4096; TTFT + prompt tok/s, median of 3 after warm-up, into docs/QWEN36_METAL.md with date/hardware/model/build
- [ ] If any ladder run diverged: record first-divergence token and teacher-forced KL (`tools/qwen35/kl.py`) next to the CUDA chunk precedent's numbers
- [ ] Flip decision per AC7: flip the chunk path's kernel selection by default only on a measured ≥5x on every size (then re-run the byte-identity ladder under the new default); otherwise record the opt-in verdict and the numbers in the docs section
- [ ] Docs wrap-up: the new section in docs/QWEN36_METAL.md (what, hardware, date, per-lever attribution, the flip verdict), roadmap T-entry state line, and the next-lever note (routed experts on MMA) if the table shows them dominating
