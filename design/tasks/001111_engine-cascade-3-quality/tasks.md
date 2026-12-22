# Implementation Tasks: Cascade-3 Pack Compare Tool, Prompt Set, Docs and CI (Slice 2)

## Tool

- [ ] Write `tools/cascade3_pack_compare.py` (stdlib + numpy): per-file header validation mirroring
      slice 1's C++ reader (magic `C3LD`, version 1, dtype 1, header size ≥ 256, vocab > 0,
      `row_bytes == vocab*2`, exact file size `256 + rows*row_bytes`); cross-file refusals (vocab,
      row count, token-file sha256, backend tag); exit codes 0 (clean compare) / 1 (refusal,
      one-line reason) / 2 (usage/IO); rows streamed one at a time, FP16 widened to float64,
      stable log-softmax, KL(baseline → candidate) in nats; report mean/p99/max KL + position,
      top-1 agreement %, 5 worst positions; fixed-width table and `--json` (same fields + both
      headers' metadata; reserved offsets 80/88 not read).
- [ ] Add the one flagged extra refusal: a non-finite (NaN/inf) row → exit 1 with a one-line
      reason (to be flagged in the PR body; veto-able at review).

## Test

- [ ] Write `tools/test_cascade3_pack_compare.py` (pytest, subprocess-driven like
      `tools/test_cascade3_reference.py`, no GPU/model/network/tokenizer, skip-clean without
      numpy): a `_write_dump` helper (struct + hashlib, offset 80 = 0) and the cases —
      closed-form KL (vocab 2, c=2 → ln cosh(1)) matched to 1e-5; a multi-row dump with
      hand-derived mean/p99/max/worst-5 and a top-1 tie case; identical dumps → KL 0 and 100%
      top-1; every refusal exit 1 + message (magic, version, dtype, vocab, rows, sha256, backend,
      truncated, trailing bytes); missing file exit 2; table numbers == JSON fields; committed
      prompts parse, 250-350 ids, in [0, 131072), BOS 1 first, `.txt` present.

## Prompt set

- [ ] Write the six texts in `tools/cascade3_prompts/` (prose-01/02, code-01/02, json-01/02),
      original for this repo, ASCII-only: two expository passages, two code snippets with a few
      sentences of prose, two tool-call/JSON transcripts.
- [ ] Author the six `.ids` files with `terminal/tools/nemochonk_tokenizer.py` (`load_hf(<HF
      tokenizer.json>)` + `.encode`, BOS 1 prepended), enforcing `decode(ids) == text` at
      authoring time; ids wrapped 16 per line; each file 250-350 ids.
- [ ] Write `tools/cascade3_prompts/README.md`: what each pair is, the BOS-1 prepend, the
      16-per-line wrap, the exact authoring commands, and the tokenizer.json's sha256.

## Docs and CI

- [ ] Add the "Comparing two packs" section to `docs/CASCADE3.md`: dump command, compare command
      (table + `--json`), what each number means, size arithmetic (256-byte header + 256 KiB per
      row, 2,000 positions ≈ 500 MiB), and the determinism rule (same pack + token file ⇒
      byte-identical dumps, KL exactly 0).
- [ ] Append `tools/test_cascade3_pack_compare.py` to the pytest line in
      `.github/workflows/fork-check.yml`.

## Ship

- [ ] Run locally, and record command + count for the PR body: `.venv/bin/python -m pytest
      tools/test_cascade3_pack_compare.py -q`; then the fork-check pytest line (the file list in
      `.github/workflows/fork-check.yml`, ~3 min); `python3 tools/check_no_ggml.py --sources`
      (0 problems). No cmake/ctest and no Docker CUDA build — this slice touches no C++.
- [ ] Measure `git diff --stat`: under ~600 changed lines, else stop, push green, and note in the
      task what a follow-up ticket would hold.
- [ ] Rebase onto `main` (record the commit), push the branch, and propose the PR
      `[Engine] Cascade-3: the pack-quality compare tool, the prompt set, the docs (slice 2)` with
      `.github/pull_request_template.md` filled in order, a Passed/Failed list per check
      (command, machine, count), and the Not-run list: Metal build, the real-dump compare
      (unless slice 1 has merged — then dump `tools/cascade3_prompts/prose-01.ids` twice on the
      CPU backend, timeout-wrapped, and paste the compare output).
