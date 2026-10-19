# Requirements: Draft-Vocab Subset Head for Metal MTP

## Problem

T4 (MTP speculative decoding, ticket 000679) landed `--mtp 2` on the Metal q36 engine
(`metal/src/engine/q36_metal.cpp`, Qwen3.6-35B-A3B). Measured on the M2 (Apple M2 24 GB,
UD-Q2_K_XL, 2026-10-18): decode 5.6–11.7 tok/s with MTP against 17.5–21.4 tok/s without —
net-negative, so `--mtp` stayed strictly opt-in and off by default. Draft accept rate was ~15–25%.

Root cause: every draft step's LM-head GEMV reads the **whole** `output.weight` — all 248,320
rows — from the mapped model file, and the host argmax scans all 248,320 logits
(`mtp_draft()` in `metal/src/engine/q36_metal.cpp`). `--mtp 2` runs two such full-head passes per
round; the head's rows dominate the draft step's memory traffic on the M2's 100 GB/s bus.

The CUDA q36 engine already ships the fix as an opt-in (`--draft-vocab N`, env
`STRATA_Q36_DRAFT_VOCAB`, `draft_n` in `src/qwen35/q36_engine.cu`): the draft pick runs over the
**first N rows** of the head only ("the lowest token ids are the most frequent ones"). Its CUDA/HIP
measurements (docs/QWEN36.md, "Tried and dropped"): first 16K–131K rows gain 5–8% on English and
code but lose 10–15% on Chinese/Russian/Arabic/Hindi (70% of a Chinese prompt's token ids are above
65,536); kept opt-in; the answer never changes.

Target: cut the draft head's memory traffic ~30–60× (248,320/8,192 = 30.3×, 248,320/4,096 = 60.6×)
and measure whether that turns MTP net-positive on the M2 (user's stated goal: 20–25+ tok/s).

## User stories

1. As an M2 user running `--mtp 2`, I can pass `--draft-vocab 8192` (or `4096`) so each draft step
   reads only the first 8,192/4,096 head rows instead of all 248,320, and the engine prints what
   that saves per draft step.
2. As a user, my output text is byte-identical whether the subset is on or not: drafts only
   propose tokens, and the verify window's full-head argmax confirms or rejects them.
3. As a cross-backend user, the same env var (`STRATA_Q36_DRAFT_VOCAB`) and flag spelling
   (`--draft-vocab N`) select the subset on CUDA/HIP and on Metal.
4. As a docs reader, I see the measured M2 table (decode tok/s and accept rate per subset size,
   English/code and CJK prompts) with the hardware and date, plus a verdict — not projections.

## Requirements

- **R1 — Flag and env, CUDA-parity semantics.** The Metal q36 engine parses `--draft-vocab N`
  (a number, beside `--mtp`; a missing/non-numeric value errors like `--mtp`'s parsing does) and
  falls back to `STRATA_Q36_DRAFT_VOCAB` when the flag is absent (the flag wins, as in
  `q36_engine.cu`). The value is clamped to `[0, n_vocab)`; 0 or absent = off (full head). A value
  ≥ n_vocab falls back to the full head with a one-line stderr note (CUDA falls back silently; the
  note keeps the M2 tester from a silent no-op). A `--draft-vocab` given with `--mtp 0` prints the
  same note and does nothing.
- **R2 — Restricted draft pick.** With `draft_n > 0`, both draft head GEMVs in `mtp_draft()`
  (draft 0 and each chained draft) run over the first `draft_n` rows in place — a shrunken view of
  the head tensor (same buffer, same offset, same row bytes, `shape[1] = draft_n`) — and the host
  argmax runs over `draft_n` logits. No remap is needed: with the first-N mechanism, row *i* is
  token id *i*. Both the serve loop and the CLI loop get it (they share `mtp_draft()`).
- **R3 — Parity by construction.** The verify window (full-head GEMV, full-vocab picks),
  `mtp_commit`, and every other dispatch are untouched. The subset argmax keeps the same scan
  order, so any global argmax inside the first N rows is picked identically; a draft outside the
  first N rows can only lower the accept count, never change an emitted token.
- **R4 — Default path unchanged.** No flag and no env → `draft_n = 0` → the exact today's code
  path (full-head draft GEMV, full argmax). Byte-identical, checked against the pre-change build.
- **R5 — Strictly opt-in, no default flip.** `--mtp` stays off by default; the roadmap's ≥1.2×
  rule (docs/QWEN36_METAL_ROADMAP.md T4) governs any future recommendation, not this ticket.
- **R6 — Measured docs.** docs/QWEN36_METAL.md §7 gains the subset-head subsection with the
  measured M2 table and verdict; docs/QWEN36_METAL_ROADMAP.md gains a T4.5 entry. Numbers carry
  the hardware and date, per the docs' style.
- **R7 — Backend isolation.** Only `metal/src/engine/q36_metal.cpp` and docs change. No shared
  (CUDA/HIP/SYCL-compiled) file is touched.

## Acceptance criteria

- **A1 Build:** `cmake --build build-metal` green and `./build-metal/q36_compile_test` green on the M2.
- **A2 Parity:** the 10-prompt ladder run twice — `--mtp 2 --draft-vocab 8192` tokens identical to
  `--mtp 0` and to `--mtp 2` (full head), 10/10 both passes (`tools/qwen35/q36_solo_gate.py` +
  `tools/qwen35/q36_cmp_gate.py`, the T4 gate commands).
- **A3 Default-path identity:** no flag/env on the same build gives the pre-change build's base
  json, 10/10.
- **A4 Traffic line:** the engine's stderr prints the subset's rows and bytes per draft step beside
  the full head's, so the 30–60× reduction is checkable from the run itself.
- **A5 Measured table in docs:** decode tok/s and accept % for `--draft-vocab {4096, 8192}` (plus
  16,384 if the 4k/8k acceptance measures too thin — see Open Questions), on English/code and CJK
  prompts (`tools/qwen35/q36_multilingual_prompts.py` gives the id-above-limit shares per prompt),
  against `--mtp 0` and `--mtp 2` (full head), same Mac, same day, same build. Verdict rule: ≥1.2×
  vs `--mtp 0` on English/code may be recommended in the docs; otherwise the mechanism and numbers
  land and `--mtp` stays opt-in.
- **A6 Diff scope:** `git diff --stat` shows only `metal/src/engine/q36_metal.cpp` and docs files.

## Out of scope

- The `draft_vocab.bin` subset-file mechanism (gathered rows + id map) for the q36 Metal engine —
  the Flash-Next engines (CUDA `mtp.cpp`, Metal `window.cpp`) already have it; a frequency-ordered
  file for q36 is a possible follow-up (see Open Questions).
- GPU-side argmax/top-k prefilter (T5's), FP16 KV cache (T5), batch-MTP changes, any default flip,
  setup or run-script changes beyond the docs.

## Open Questions

1. **Mechanism.** The ticket names both `STRATA_Q36_DRAFT_VOCAB` and `draft_vocab.bin`. This spec
   implements the first-N-rows restriction (exact CUDA `--draft-vocab N` semantics, zero new
   kernels/buffers/files). If you instead require the draft_vocab.bin-style *file* mechanism
   (an arbitrary, frequency-ordered id list with a gather + id map) for the q36 Metal engine in
   this same ticket, say so and the spec grows a gathered-subset phase.
2. **Sizes.** The ticket names ~4,096 or 8,192; the CUDA evidence starts at 16K (first 16K–131K
   rows measured +5–8% English). If 4k/8k acceptance measures too thin on the M2, may the gate
   table also include 16,384 and the docs keep the best measured N?
3. **Verdict rule.** If the best measured N is ≥1.2× vs `--mtp 0` on English/code but loses on the
   CJK prompt (expected, per the CUDA data), is "recommended for English/code, opt-in, with the CJK
   number documented" an acceptable verdict, or should a docs recommendation require a
   non-regressing CJK ratio too?
4. **Done bar.** Confirm the 20–25+ tok/s figure is the goal to measure toward, not a merge gate —
   the merge gates here are parity + the recorded measurement, and the tok/s verdict follows the
   roadmap's ≥1.2× rule.
