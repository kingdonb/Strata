# Implementation Tasks: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

- [ ] Create `docs/QWEN36_METAL_REVIEW.md` with scope, method, and the verdict taxonomy (Verified / Misquoted / Unverified hypothesis / Refuted / Stale baseline)
- [ ] Write Table A: the NockNock benchmark article claim-by-claim verdicts with corrected numbers and sources (the 15-row audit from the design doc, expanded with full citations and the Unsloth Desktop screenshot evidence)
- [ ] Write Table B: the roadmap Phase 2 (T8–T11) review verdicts, including the T8 already-exists finding and the T9 parity-contract analysis
- [ ] Write the mechanism section answering the three research questions (why Unsloth prefills faster; what Strata has that they don't; combined-implementation feasibility with the 24 GB memory math)
- [ ] Verify the remaining external claims at write time (flash-attention/MoE batching and MTP status in the `unslothai` fork's `b11724-mix-c208e5f` build; H/HKV read from the model geometry) and mark anything uncheckable as unverified
- [ ] Prepare the M2 measurement blocks (re-baseline prefill matrix reduced set, T6 GQA-fold A/B, T8 prefix-cache reuse) with an expected-metrics table, and run them on the M2 via the user/Gemini once the branch is pushed; record results with hardware/build/date, anything unrun labeled "pending M2 run"
- [ ] Collect the referee-evidence items from Gemini (Unsloth Desktop model-config context setting screenshot; any speculative/MTP telemetry in the mix build; optional 1-slot / larger-ctx Unsloth rerun)
- [ ] Write the numbered referee instructions for the NockNock article (Reviewer Number 2 voice: problem + evidence + what the author must do to verify or correct), naming the `urmanac/nocknock` repo and file path, and separating already-fixed (`b7806f1`) items from the remaining delta — no rewritten article text
- [ ] Write the response article `docs/QWEN36_METAL_RESPONSE.md` in our own voice, answering the three research questions for the sovereign-AI narrative, measured-or-cited numbers only, linking to the review
- [ ] Rewrite Phase 2 in `docs/QWEN36_METAL_ROADMAP.md`: T8 → verify/measure/persist the existing prefix cache; T9 → opt-in flash-attention knob with rel-bound envelope + ladder gates + the measured ≥5x default-flip bar; T10 → batched MoE GEMM reusing the `q36_dense.metal`/`push_c_dense` donor; T11 → measurement-first context gates (paging only if a measured need appears)
- [ ] Reorder Phase 2 tickets measurement-first (re-baseline, T6 pending measurement, T8 verification before T9/T10 kernel builds) and add a pointer from the roadmap to the review doc
- [ ] Cross-check every number, path, line reference and commit SHA cited in the three documents against the tree (grep audit); recount the q36 commit/kernel claims with cited ranges
- [ ] Commit as one `[Docs]`-titled change per `CONTRIBUTING.md`; record validation (docs-only change plus M2 runs, no backend builds touched, broken-reference audit clean)
