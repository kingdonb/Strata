# Requirements: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

## Background

Gemini-3.8-Flash authored two documents that now drive Phase 2 of the Qwen3.6-35B-A3B Metal work:

1. `docs/QWEN36_METAL_ROADMAP.md` (in this repo) — Phase 2 initiatives T8–T11, benchmarked against Unsloth.
2. The NockNock knowledge-base article `docs/kb/how-to-strata-vs-unsloth-qwen36-metal-benchmarks.md` in **urmanac/nocknock** (the "sovereign AI" narrative repo).

Review of the commit history and the Strata tree shows several claims were already walked back in NockNock commit `b7806f1` (MTP attribution, "static 8,192 KV table"), but others remain standing and misquote or contradict the measured record in `docs/QWEN36_METAL.md` (e.g. the Layer 1/2 speedup text vs the §10 bench table), and T8 proposes work (prefix caching) the engine has had since T0.

The user asks three research questions the documents leave half-answered:
- What makes Unsloth's implementation faster than ours?
- What have we done that they haven't?
- Is a combined implementation possible (Unsloth-speed prefill for Qwen3.6-35B-A3B-MTP, extended to 16k–32k context on 24 GB without memory blowups alongside Chrome and other heavy macOS apps)?

There will be no pull request to NockNock. The review ships as a document in the local Strata fork, referring to the NockNock repo by name, and the Phase 2 roadmap is corrected in place.

## User Stories

### US1 — Claim-by-claim fact check
As the maintainer, I want every technical claim in both documents audited against the recorded measurements, so the sovereign-AI narrative only repeats what was actually measured.

**Acceptance criteria:**
- [ ] A review document exists in Strata covering both documents claim-by-claim, each claim labeled with one verdict: `Verified`, `Misquoted`, `Unverified hypothesis`, `Refuted`, or `Stale baseline`.
- [ ] Every corrected number cites its source (`docs/QWEN36_METAL.md` section, commit SHA, build, hardware, date) or is explicitly marked "unconfirmed static analysis" per `CONTRIBUTING.md`.
- [ ] The review's verdict table covers at minimum: the WY-scan and dense-MMA speedup numbers, the dispatch-count estimate, the 8,192-context-budget attribution, the MTP attribution, the "~25 tok/s" Strata prefill baseline, the T8 prefix-caching proposal, the "8x KV bandwidth" figure, and the layer/kernel-count claims.
- [ ] Nothing in the review is asserted without a measurement, a recorded source, or the static-analysis label.

### US2 — True current baseline
As the maintainer, I want the real current Strata prefill/decode numbers (all levers on) so the "10× gap" claim stops being measured against a stale bringup number.

**Acceptance criteria:**
- [ ] The review states which Strata numbers exist today, which are stale, and which are unmeasured (the §10 note that the hours-class `q36_prefill_bench.py` matrix was deliberately skipped).
- [ ] The review ships ready-to-run M2 command blocks (the §6 matrix with all levers on, the T6 GQA-fold A/B, a prefix-cache reuse measurement) with a table of expected metrics, so the user (who owns the M2) can fill the gaps.
- [ ] Any number not yet run is labeled "pending M2 run" — never projected.

### US3 — Corrected Phase 2 roadmap
As the maintainer, I want the T8–T11 roadmap revised so tickets are honest, gated, and ordered by measured impact, and so the three research questions get direct answers.

**Acceptance criteria:**
- [ ] T8 is reframed: prefix caching already exists since T0 (`q36_metal.cpp` prefix matching, `docs/QWEN36_METAL.md` §2.2); the ticket becomes verify/measure/persist, not "implement".
- [ ] T9 resolves the parity-contract tension explicitly (fused flash-attention cannot keep the T2 bit-identity contract; the gate becomes an opt-in knob + rel-bound envelope + 10-prompt ladder token-identity + the measured ≥5x bar before any default flip, following the §10 MMA precedent).
- [ ] T10 reuses the existing matrix-unit donor (`q36_dense.metal` / `push_c_dense` / `push_c_lpr8`) instead of proposing kernels from scratch.
- [ ] T11 is scoped measurement-first: split-K + `--kv-f16` already deliver 16k+; paging only if a measured need appears.
- [ ] Ticket ordering puts measurement tickets (re-baseline, T6's pending M2 measurement, T8 verification) before kernel-build tickets (T9, T10).
- [ ] The three research questions each get a grounded answer section in the review document.

### US4 — NockNock response (no upstream PR)
As the maintainer, I want a corrections list for the NockNock article delivered inline in the Strata PR, so the narrative repo can be fixed by hand without an upstream merge.

**Acceptance criteria:**
- [ ] The review document names the NockNock repo and file path and lists corrections as numbered, ready-to-apply edits (old text → corrected text), covering both the standing misquotes and the framing errors the earlier `b7806f1` walk-back left behind.
- [ ] The review distinguishes what was already fixed upstream (`b7806f1`) from what still needs fixing, so the user can see the remaining delta at a glance.

## Constraints

- Documentation-only change: no engine/code changes in this task. Any instrumentation (e.g. dispatch counting) is proposed as its own future ticket.
- The implementation environment is a Linux sandbox; Apple M2 measurements cannot be run here. Measurements are delivered as ready-to-run commands and expected-metric tables.
- Follow `CONTRIBUTING.md`: area-prefixed titles, one problem per PR, measured numbers with hardware/date, opt-in defaults, no claim without a measurement.
- The default code path stays byte-identical; everything Phase 2 proposes is opt-in until a measured bar clears.

## Open Questions

1. Which runtime produced the Unsloth screenshots — LM Studio, the Unsloth desktop app, or an `unslothai/llama.cpp` portable build, and which version/build? This pins the engine-identity, context-auto-budget, and MTP claims; without it the review must hedge them as unverified.
2. Is the Apple M2 available for the ready-to-run measurements while this task is in progress, or should every measurement be delivered "pending M2 run"?
3. For NockNock: numbered inline corrections list only, or additionally a full corrected markdown file ready to copy into that repo?
4. Should the review also tighten narrative framing (e.g. "89 novel commits", "zero prior MSL experience", "matter of days"), or only the technical claims? Default assumption: technical claims only.
