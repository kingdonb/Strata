# Requirements: Cascade-3 Pack Compare Tool, Prompt Set, Docs and CI (Slice 2)

## Background

Slice 1 (`feature/001107-engine-cascade-3-quality`, PR open at spec time) added the dump writer:
`strata-cascade3 --logits-dump FILE` on the CPU backend writes a `.c3logits` file — a 256-byte
little-endian header, then one IEEE FP16 logits row (256 KiB at vocab 131072) per teacher-forced
input token. This ticket is the Python side, the harness's second and last slice: the tool that
compares two dumps and says how far a candidate pack's output moved from the baseline's, the fixed
prompt set every quant ticket measures on, the docs section, and the CI line.

It touches no C++ and does not need slice 1 merged: the file format is fixed by slice 1's
**implemented** header (`engine/src/cascade3/c3_logits_dump.hpp` on the slice-1 branch), and this
ticket's tests build their own synthetic dumps to it. One implemented deviation from the ticket
text is noted in design.md ("The header deviation"): offset 80 is reserved 0, not a timestamp.

## User stories

1. As a quant-ticket author, I run `python3 tools/cascade3_pack_compare.py base.c3logits cand.c3logits`
   (or with `--json`) and get: positions compared, mean KL divergence (baseline → candidate, nats),
   99th-percentile KL, max KL and its position, top-1 agreement in percent, and the 5 worst
   positions — so my ticket's notes carry real quality numbers.
2. As a reviewer, I can trust a comparison: the tool refuses dumps made from different token files
   (the token file's sha256 lives in the header), different backends, mismatched vocab or row
   counts, wrong magic/version/dtype, or truncated files — exit 1, one-line reason. A clean compare
   exits 0 whatever the KL says.
3. As the next ticket's author, I have `tools/cascade3_prompts/` — 2 prose, 2 code, 2
   JSON/tool-call prompt pairs, ~300 ids each (250-350), BOS 1 prepended — each as `.txt` (the
   text) plus `.ids` (whitespace-separated ids, 16 per line), with a README that records exactly
   how the ids were made, so every quant ticket measures the same inputs.
4. As CI, Fork check runs the compare tool's pytest (no GPU, no model, no network) so the tool
   cannot silently rot between quant tickets.

## Acceptance criteria (Done when — the contract)

- [ ] `tools/test_cascade3_pack_compare.py` (pytest, no GPU, no model, no network): synthetic
      small-vocab dumps with an analytically known KL matched to 1e-5; identical dumps give KL 0
      and 100% top-1; a different token-file sha256 is refused (exit 1 and a message); a different
      backend tag is refused; a truncated file is refused; the table and the JSON agree; the
      committed prompt files parse, hold 250-350 ids each, all in [0, 131072), and each has its
      `.txt`.
- [ ] The test is added to the pytest line of `.github/workflows/fork-check.yml` and Fork check is
      green.
- [ ] `docs/CASCADE3.md` has a short section "Comparing two packs": the dump command, the compare
      command, what each number means, and the size arithmetic (256 KiB per row).
- [ ] The prompts README gives the exact authoring commands and the tokenizer.json sha256.
- [ ] Not-run list in the PR: a compare of two real dumps (that needs slice 1) — unless slice 1 has
      merged, then dump `tools/cascade3_prompts/prose-01.ids` twice on the CPU backend and paste
      the compare output.

## Constraints

- Fork only: work and PR against kingdonb/Strata (`origin`), never upstream Niko1221/Strata. PR
  title starts with `[Engine]`.
- Cleanroom: `python3 tools/check_no_ggml.py --sources` stays at 0 problems. No edits under
  `engine/src/cascade3/metal/`. This slice touches **no C++ files at all** (its synthetic dumps are
  built in pure Python to the implemented header layout).
- One feature, one PR, under ~600 changed lines; rebase onto `main` before opening the PR and say
  which commit. The PR body lists what was run and what was not: exact command, machine, count for
  each check.
- Tests need no GPU, no model, no network, no HF tokenizer.json (the decode round-trip is enforced
  at authoring time and recorded in the README, never re-checked in CI).
- Validation scope (project guidelines §3): Python-only change — targeted pytest
  (`.venv/bin/python -m pytest tools/test_cascade3_pack_compare.py -q`, plus the fork-check pytest
  line before the PR); no `tools/check`, no cmake/ctest, no Docker CUDA build (no C++ touched).

## Out of scope

- CUDA/Metal dump support (slice 1's Decision 5; the compare tool already carries the backend tag
  and refuses mixed-backend pairs).
- Any "close enough" compare mode (different token files, different backends) — the refusal is the
  feature.
- Any change to slice 1's format, header, or dump writer.
- Real-dump quality numbers in the docs — those come from the quant tickets' own runs.

## Open Questions

1. **Header offset 80.** The ticket text's Decision 2 table says "creation time, unix seconds
   (uint64)"; slice 1's implemented header (and its recorded reason — two runs of the same weights
   + token file must be byte-identical, which the determinism check wants) says reserved 0. The
   compare tool never needs that field, so the default is: treat offsets 80 and 88 as opaque
   reserved bytes — not validated, not reported — and have the synthetic test dumps write 0 there,
   matching slice 1's implemented header. OK?
2. **One refusal beyond the approved list.** A NaN/inf FP16 row would silently poison every
   reported number. Real dumps cannot contain one (the engine's non-finite gate plus the writer's
   refusal), so the approved refusal list does not name it. Default if unanswered: add it — a
   widened row that is not all-finite is refused with exit 1 and a one-line reason, and the PR body
   flags this one addition to the list so review can veto it.
