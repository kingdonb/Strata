# Implementation Tasks: Draft-Vocab Subset Head for Metal MTP

- [~] Parse `--draft-vocab N` (number) beside `--mtp` in `metal/src/engine/q36_metal.cpp`'s arg loop, with the `STRATA_Q36_DRAFT_VOCAB` env as fallback (flag wins, `q36_engine.cu` semantics); clamp to `[0, n_vocab)`, 0/absent = off; stderr note when the value is clamped, ≥ n_vocab, or given with `--mtp 0`
- [~] Thread `draft_n` into `mtp_draft()` (new parameter; both call sites — the serve loop and the CLI loop) and run both draft head GEMVs over the shrunken head view (`shape[1] = draft_n`, same buffer/offset/row_bytes) with `mtp_argmax` bounded to `draft_n`
- [~] Add the startup stderr line: the subset's rows and bytes per draft step beside the full head's, computed from the file's own row bytes
- [ ] Leave `s.mtp_logits`, the verify window, `mtp_commit`, and the working-set refusal math untouched (verify by reading the diff)
- [ ] M2 gates: `cmake --build build-metal` + `q36_compile_test` green; the 10-prompt ladder twice — `--mtp 2 --draft-vocab 8192` token-identical to `--mtp 0` and to `--mtp 2` (full head), 10/10 both passes; no-flag base json identical to the pre-change build, 10/10
- [ ] M2 measurement: decode tok/s + accept % for `--draft-vocab {4096, 8192, 16384}` (16,384 confirmed by review: +0.19 ms/step over 8,192 for far wider coverage — publish the sweet spot) on English/code and CJK prompts vs `--mtp 0` and `--mtp 2`, same Mac/day/build; record the per-step bytes from the stderr line
- [ ] Docs: docs/QWEN36_METAL.md §7 subset-head subsection (flag/env, mechanism, measured table, verdict under the ≥1.2× rule); docs/QWEN36_METAL_ROADMAP.md T4.5 entry; one cross-reference sentence in docs/QWEN36.md's "Tried and dropped"
- [ ] Confirm the diff touches only `metal/src/engine/q36_metal.cpp` + docs (`git diff --stat`) — CUDA/HIP/SYCL builds untouched by construction
