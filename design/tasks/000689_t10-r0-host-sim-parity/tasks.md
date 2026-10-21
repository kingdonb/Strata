# Implementation Tasks: Host-Sim Parity for the Routed-Expert MoE Path

- [~] Scaffold `metal/tests/moe_sim.cpp`: stage runner + check helpers mirroring `q36_chunk_parity.cpp` (`check` with NaN tracking, `check_rel`, per-stage verdicts, all-OK summary, exit code), the two geometries (small parity + real 256-expert/top-8), the build line and the candidate-slot note in the header
- [ ] Transcribe routing + entry tables + gather (`k_route_chunk`, `k_tables` with rank-order invariance, `k_gather_t`); stages route / tables / gather bit-green
- [ ] Transcribe `push_c_gemv`'s both branches (`k_gemv_c` + the n_in==2048 `k_gemv_lpr8`/`zero_ids` form) and the branch-selection table; stages gemv chunk (bit) and gemv 2048 (measured envelope) green
- [ ] Transcribe `push_c_lpr8` and `push_c_expc` (the `deq_dot_block` per-block order, the 8-lane butterfly, the 32-lane `simd_sum`); experts stage green with the measured lpr8-vs-expc envelope printed
- [ ] Transcribe the donor path (`act_f16` + `dq_f16` + `gemm_f16` dispatch sequence) at the gate/up (2048→640) and down (640→2048) expert shapes; donor stages green within 1e-5 vs the fp16-operand reference and within the recorded envelope vs the exact-GEMV reference
- [ ] Add the full-chain stage (transcribed chain vs an independent float reference) and the donor-swapped re-run (eh/ey/x envelopes recorded)
- [ ] Add the candidate-arm registry (one typedef + registration) and document T10's plug-in in the file header
- [ ] Add the rows-per-expert histogram report: chunk sizes {128, 512, 1024, 2048} × {uniform, skewed, peaked} × ≥3 seeds — tail counts, threshold shares, implied GEMV/GEMM dispatch split
- [ ] Run the sandbox gates: `g++ -O2` build + run green (the header's build line), every stage OK at its contract; envelopes + histogram tables recorded in the ticket chat
- [ ] Docs: short note in `docs/QWEN36_METAL.md` (the sim, its build line, the measured envelopes, the histogram dry-run summary) and cite the dry-run from the roadmap's T10 Context line
- [ ] Open the PR (the queue is empty — T9-r1's #13 and T8-r1's #15 are already merged, so this opens directly)
