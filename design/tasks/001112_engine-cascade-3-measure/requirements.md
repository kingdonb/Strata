# Requirements: Cascade-3 --path-parity: measure prefill-vs-decode top-1 divergence

## Background

The suffix drafter (draft PR #166, branch `feature/001104-cascade-3-lossless`) found that on
real chat prompts the chunked prefill trunk (batched GEMM) and `decode_step` (per-token GEMV)
sometimes pick a different top-1 token: two of six prompts produced different answers with the
drafter on vs off. Nobody has measured how often this happens per position, or how close the two
paths' top logits are when it does. This ticket is that measurement. **It builds no feature and
fixes nothing.**

Repository: `kingdonb/Strata` fork only (never upstream `Niko1221/Strata`). PR title starts with
`[Engine]`. Cleanroom: zero ggml/llama.cpp. No edits under `engine/src/cascade3/metal/`. Do not
merge or rebase onto the lossless branch — read it only.

## User stories

1. As an engine developer, I run
   `strata-cascade3 --path-parity --pack P.c3q --parity-tokens-file T.ids` on the CUDA backend
   and get, per position of the token file, whether the chunked prefill path and the
   token-by-token decode path picked the same top-1, plus the report arithmetic below.
2. As a maintainer reading `docs/CASCADE3.md`, I find a "Prefill path vs decode path" section
   with the measured table for 8 inputs (6 real prompt files + 2 chat-template prompts), the
   exact command and machine, and one paragraph that answers from the numbers only whether the
   top-1 flips are confined to near-ties (and how near).
3. As a contributor, I can run a CPU ctest that checks the report arithmetic (argmax, top-2
   gap, max/mean abs difference) on synthetic rows, without a GPU or a pack.

## Functional requirements

- **R1 — the mode.** `--path-parity` is a new standalone mode of `strata-cascade3` on the CUDA
  backend, used with `--pack FILE.c3q` (or `--model-dir DIR`) and `--parity-tokens-file FILE`.
  The token file is consumed verbatim (whitespace-separated ids, like `--logits-dump`'s reader;
  no exact-count requirement). The prompt length is the file's id count.
- **R2 — path A (decode).** Reset a slot, feed the tokens one at a time through `decode_step`,
  and keep each position's full logits row (the row staged for the host-sampled path,
  `c3_gpu_bridge_host_logits`).
- **R3 — path B (chunked prefill).** Reset the slot again, feed the same tokens through the
  chunked prefill path with the serving chunk size (`min(kC3ServePrefillChunk, engine cap)`),
  applying the decode-shaped lm_head tail at every position (the way PR #166's `verify_chunk`
  does), and keep each position's full logits row.
- **R4 — the report.** Per token file, print: positions; positions where the top-1 ids differ;
  and for each differing position: the two ids, the gap between the top two logits on each
  path, and the max absolute logit difference of that row. Plus the overall max and mean
  absolute logit difference across all positions. Report-only: a completed run exits 0 (a flip
  is the output, not a failure); operational errors exit 2 as usual.
- **R5 — CPU ctest.** The report arithmetic lives in a pure C++ header and has a ctest on
  synthetic rows (clear winners, exact ties, near-ties, max/mean hand-checkable).
- **R6 — the 8-input run.** Run on the sandbox Ada (RTX 4000 SFF Ada, sm_89) with the real pack
  (`cascade3-q4g32-bf16trunk.c3q`) over the six full `tools/cascade3_prompts/*.ids` files and
  over two chat-template prompts captured from the server's prompt rendering, tokenized with
  the repo's tokenizer recipe. The table lands in the PR body and in `docs/CASCADE3.md` under
  "Prefill path vs decode path", with the command and the machine.

## Acceptance criteria (Done when)

- [ ] A CPU ctest for the report arithmetic on synthetic rows.
- [ ] The R4 table for the 8 inputs, in the PR and in `docs/CASCADE3.md` under
      "Prefill path vs decode path", with the command and the machine.
- [ ] One paragraph answering, from the numbers only: are the top-1 flips confined to
      near-ties (say how near), or not?
- [ ] No fix attempted. If a cheap fix shows itself, it is described as a proposed follow-up
      ticket, not implemented.
- [ ] Not-run list in the PR: RTX 5060 Ti, sm_120 hardware, Metal.

## Scope guards

- No behaviour change to serving, no new sampling/drafting feature, no `--prefill-parity`
  gate change. The existing mode's output and gates stay byte-identical.
- The lossless branch is read-only: nothing is cherry-picked wholesale; small pieces are
  re-derived in this tree where needed.
- No edits under `engine/src/cascade3/metal/`; the Metal build must keep compiling (reviewer
  builds it on a Mac).
- GPU work stays within the sandbox policy: compile in Docker, at most one real-pack load per
  measurement run, keep the model loaded only while measuring.

## Open Questions

- The two chat-template prompts: I plan to commit them as `tools/cascade3_prompts/chat-01.ids`
  and `chat-02.ids` (short conversations, ~150-300 ids, rendered with the pack's
  `chat_template.jinja` the way `terminal/serve/frontend.py` renders, encoded with the repo
  tokenizer recipe, message lists recorded in the README). If you would rather keep them as
  throwaway `.scratch/` inputs, the docs table loses reproducibility — confirm either way.
- `--path-parity` pins the exact bf16 KV path (rejecting `--kv-dtype q8/fp8`), the same
  convention as `--prefill-parity`. Default serving uses bf16 KV, so this measures the shipped
  default. Any need to also measure a quantized-KV shape? I assume no for this ticket.
- Report output: stdout only, no `--json` variant (the 8-row table is assembled by hand). If
  you want machine-readable output for a follow-up tracker, that is a cheap follow-up — I
  assume stdout-only for now.
