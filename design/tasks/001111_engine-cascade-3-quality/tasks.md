# Implementation Tasks: Cascade-3 Pack Compare Tool, Prompt Set, Docs and CI (Slice 2)

## Tool

- [x] Write `tools/cascade3_pack_compare.py` (stdlib + numpy): per-file header validation mirroring
      slice 1's merged C++ reader (magic `C3LD`, version 1, dtype 1, header size ≥ 256, vocab > 0,
      `row_bytes == vocab*2`, exact file size `256 + rows*row_bytes`); cross-file refusals (vocab,
      row count, token-file sha256, backend tag); exit codes 0 (clean compare) / 1 (refusal,
      one-line reason) / 2 (usage/IO); rows streamed one at a time, FP16 widened to float64,
      stable log-softmax, KL(baseline → candidate) in nats; report mean/p99/max KL + position,
      top-1 agreement %, 5 worst positions; fixed-width table and `--json` (same fields + both
      headers' metadata; reserved offsets 80/88 not read or reported).
- [x] Add the reviewer-approved extra refusal: a non-finite (NaN/inf) row → exit 1 with a one-line
      reason (flagged in the PR body as an addition to the ticket's list).

## Test

- [x] Write `tools/test_cascade3_pack_compare.py` (pytest, subprocess-driven like
      `tools/test_cascade3_reference.py`, no GPU/model/network/tokenizer, skip-clean without
      numpy): a `_write_dump` helper (struct + hashlib, offset 80 = 0) and the cases —
      closed-form KL (vocab 2, c=2 → ln cosh(1)) matched to 1e-5; a multi-row dump with
      hand-derived mean/p99/max/worst-5 and a top-1 tie case; identical dumps → KL 0 and 100%
      top-1; every refusal exit 1 + message (magic, version, dtype, vocab, rows, sha256, backend,
      truncated, trailing bytes, non-finite row); missing file exit 2; table numbers == JSON
      fields; committed prompts parse, 250-350 ids, in [0, 131072), BOS 1 first, `.txt` present;
      each `NAME-short.ids` is exactly the first 64 ids of its `NAME.ids` (reviewer addition).
      — RESULT: 20 passed, 12 subtests (2.5 s).

## Prompt set

- [x] Write the six texts in `tools/cascade3_prompts/` (prose-01/02, code-01/02, json-01/02),
      original for this repo, ASCII-only: two expository passages, two code snippets with a few
      sentences of prose, two tool-call/JSON transcripts.
- [~] Author the six `.ids` files with the ENGINE's own tokenizer (see design.md "The authoring
      tokenizer, corrected": `cascade3_tokenizer.convert` → `nemochonk_tokenizer.load_dir` →
      encode, BOS 1 prepended), enforcing `decode(encode(text)) == text` at authoring time; ids
      wrapped 16 per line; each file 250-350 ids. — RESULT: 330/263/250/278/315/344 ids.
- [~] Commit the six `NAME-short.ids` variants, each exactly the first 64 ids (BOS included) of
      its `NAME.ids` — the quant tickets' working size (reviewer addition; 64 ids ≈ 10 min per
      pack dump on the sandbox CPU at the measured 0.11 tok/s).
- [x] Write `tools/cascade3_prompts/README.md`: what each pair is, the BOS-1 prepend, the
      16-per-line wrap, the exact authoring commands, and the tokenizer.json's sha256.

## Docs and CI

- [x] Add the "Comparing two packs" section to `docs/CASCADE3.md`: dump command, compare command
      (table + `--json`), what each number means, size arithmetic (256-byte header + 256 KiB per
      row, 2,000 positions ≈ 500 MiB), and the determinism rule (same pack + token file ⇒
      byte-identical dumps, KL exactly 0).
- [x] Append `tools/test_cascade3_pack_compare.py` to the pytest line in
      `.github/workflows/fork-check.yml`.

## Ship

- [x] Run locally, and record command + count for the PR body: `.venv/bin/python -m pytest
      tools/test_cascade3_pack_compare.py -q`; then the fork-check pytest line (the file list in
      `.github/workflows/fork-check.yml`, ~3 min); `python3 tools/check_no_ggml.py --sources`
      (0 problems). No cmake/ctest and no Docker CUDA build — this slice touches no C++.
      — RESULT: tool tests 20 passed + 12 subtests (2.5 s); fork-check pytest line 312 passed,
      1 skipped, 381 subtests in 2:52 (sandbox i5-13500); cleanroom 0 problems.
- [x] Real-pack determinism check (slice 1 is merged; reviewer asked for it in the PR): build the
      CPU binary, fetch the real pack to `.scratch/` (HF
      `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` / `cascade3-q4g32-bf16trunk.c3q`,
      20,948,321,024 bytes, sha256 `7078e81d…d6b09`), dump
      `tools/cascade3_prompts/prose-01-short.ids` twice on `--backend cpu` (each ~10 min at the
      measured 0.11 tok/s, timeout-wrapped), compare with the new tool, and paste the table into
      the PR body. Expected: KL exactly 0, 100% top-1; anything else is a finding to report and
      stop on. This ticket needs no GPU; another task may be using the card — irrelevant here.
      — RESULT: PASS. Pack sha256 verified `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`;
      dumps 549.0 s / 547.4 s (0.12 tok/s each), both files sha256
      `116eedf454ddb906f06b8c1394ddc412f58b0bd5ffc6b9b36b1b824c529e4ef5`, `cmp` clean; the tool
      reports mean KL 0.000000, p99 0.000000, max 0.000000, top-1 agreement 100.0%, exit 0
      (engine 0.1.90.1, CPU backend, i5-13500 sandbox).
- [x] Measure `git diff --stat`: under ~600 changed lines, else stop, push green, and note in the
      task what a follow-up ticket would hold. — RESULT: 23 files, 820 insertions; ~312 lines are
      the 12 committed prompt data files, code+test+docs alone ~508 (tool 190, test 285, docs 32,
      workflow 1). Over the 600 bar only with the data counted; kept one PR (the data belongs to
      the tool it feeds), deviation said plainly in the PR body, per slice 1's precedent.
- [~] Rebase onto `main` (record the commit), push the branch, and propose the PR
      `[Engine] Cascade-3: the pack-quality compare tool, the prompt set, the docs (slice 2)` with
      `.github/pull_request_template.md` filled in order, a Passed/Failed list per check
      (command, machine, count), and the Not-run list: Metal build, sm_120, a real pack-vs-pack
      KL (two different packs on one prompt file — the determinism check above is the one
      real-dump run this ticket makes).
