# Implementation Tasks: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

- [ ] Create `docs/QWEN36_METAL_REVIEW.md` with scope, method, and the verdict taxonomy (Verified / Misquoted / Unverified hypothesis / Refuted / Stale baseline)
- [ ] Write Table A: the NockNock benchmark article claim-by-claim verdicts with corrected numbers and sources (the 15-row audit from the design doc, expanded with full citations)
- [ ] Write Table B: the roadmap Phase 2 (T8–T11) review verdicts, including the T8 already-exists finding and the T9 parity-contract analysis
- [ ] Write the mechanism section answering the three research questions (why Unsloth prefills faster; what Strata has that they don't; combined-implementation feasibility with the 24 GB memory math)
- [ ] Verify the remaining external claims at write time (llama.cpp Metal flash-attention/MoE batching in `ggml-metal`; MTP status in the actual Unsloth runtime/build; H/HKV read from the model geometry) and mark anything uncheckable as unverified
- [ ] Write the ready-to-run M2 command blocks (§6 re-baseline matrix with all levers on, the T6 GQA-fold A/B, a prefix-cache reuse measurement) with an expected-metrics table, everything unrun labeled "pending M2 run"
- [ ] Write the numbered, ready-to-apply NockNock corrections list (old text → corrected text), naming the `urmanac/nocknock` repo and file path, and separating already-fixed (`b7806f1`) items from the remaining delta
- [ ] Rewrite Phase 2 in `docs/QWEN36_METAL_ROADMAP.md`: T8 → verify/measure/persist the existing prefix cache; T9 → opt-in flash-attention knob with rel-bound envelope + ladder gates + the measured ≥5x default-flip bar; T10 → batched MoE GEMM reusing the `q36_dense.metal`/`push_c_dense` donor; T11 → measurement-first context gates (paging only if a measured need appears)
- [ ] Reorder Phase 2 tickets measurement-first (re-baseline, T6 pending measurement, T8 verification before T9/T10 kernel builds) and add a pointer from the roadmap to the review doc
- [ ] Cross-check every number, path, line reference and commit SHA cited in both documents against the tree (grep audit); recount the q36 commit/kernel claims with cited ranges
- [ ] Commit as one `[Docs]`-titled change per `CONTRIBUTING.md`; record validation (docs-only change, no backend builds touched, broken-reference audit clean)
