# Requirements: Cascade-3 Pack-vs-Pack Quality Harness (Logits Dump + KL / Top-1 Compare)

## Background

Three backlog quant tickets (Q8G32 trunk, smaller routed experts, Q3G32) each change the weights, and each needs
the same answer: "how far does this pack's output move from the pack we ship?" Today no tool answers that.
`c3_parity_check` compares one run against Hugging Face reference files for one prompt; nothing compares two
packs. This ticket builds the ruler once, so every following quant ticket is small.

## User stories

1. As a quant-ticket author, I can dump the `strata-cascade3` CPU backend's per-position logits for a token file
   (`--logits-dump FILE --pack P.c3q --parity-tokens-file T.ids --backend cpu`), so two packs can be measured on
   the same inputs.
2. As a quant-ticket author, I can run `python3 tools/cascade3_pack_compare.py base.c3logits cand.c3logits` and
   get, as a table and as JSON: positions compared, mean KL divergence (baseline -> candidate), 99th-percentile
   and max KL divergence, top-1 agreement in percent, and the positions of the 5 worst KL values.
3. As a reviewer, I can trust a comparison: the tool refuses dumps made from different token files (the token
   file's sha256 lives in the dump header), dumps with mismatched shapes/rows/backends, or truncated files.
4. As the next ticket's author, I have a fixed prompt set in the repo (2 prose, 2 code, 2 JSON / tool-call
   transcripts, ~300 tokens each: token-id files plus the text they came from) so every quant ticket measures the
   same inputs.

## Acceptance criteria (the ticket's Done-when, the contract)

- [ ] `tools/test_cascade3_pack_compare.py` (no GPU, no model): two synthetic dumps with a known KL give that KL
      to 1e-5; identical dumps give KL 0 and 100% top-1; mismatched token files are refused. The test is added to
      `.github/workflows/fork-check.yml`'s pytest line.
- [ ] A CPU ctest for the dump writer on the synthetic test model the other ctests use.
- [ ] On the sandbox with the real pack (`cascade3-q4g32-bf16trunk.c3q`, the pack earlier tasks used here; CPU
      backend): dump one prompt file twice and compare the two dumps. Expected KL exactly 0 and 100% top-1; if
      not, the CPU path is not deterministic — report that and stop. Report the tokens per second the CPU backend
      made, with the CPU model, so the next tickets can size their prompt sets.
- [ ] `docs/CASCADE3.md`: a short section "Comparing two packs" with the two commands.

## Constraints

- Both dumps of a comparison must come from the same backend. The CPU backend (`--backend cpu`) must work: it is
  the backend that reads new formats first.
- Teacher forcing: the next input is always the token file's next token, never the model's own pick.
- A 2,000-position dump stays under 1 GiB.
- No new weight format. No change to decode or prefill behaviour when the flag is absent — serve still refuses
  `--pack` with `--backend cpu`; only the new dump mode reads a pack on CPU.
- Cleanroom: zero ggml/llama.cpp code (`python3 tools/check_no_ggml.py --sources` stays at 0 problems). No edits
  under `engine/src/cascade3/metal/`. One feature, one PR; the PR body lists what was run and what was not.

## Out of scope

- CUDA dump support (design.md, "Decision 5", gives the reason and the future path).
- Any sampling in dump mode (the dump is the raw logits row, independent of temperature/top_k/top_p).
- Batched prefill dumps (one token at a time is the contract).

## Open Questions

1. **One PR or two?** The full ticket is ~1,000 code+test lines (estimates in design.md, "Size and slicing"),
   over guideline §6's 600-line bar. Options: (a) one PR with the deviation said plainly in its body, or
   (b) two PRs from this ticket in order — slice 1 engine+ctest (~540), slice 2 tool+tests+prompts+docs+CI
   (~450). Default if unanswered: implement in green slices on one branch, measure `git diff --stat` before
   opening, and split if the code-only diff exceeds ~600 lines.
2. **BOS in the prompt ids?** Prepend BOS (id 1) at authoring time so the ids match what serving feeds
   (add_bos_token is on), or store the raw text's ids with no special token? Default if unanswered: prepend BOS
   and record it in the prompts' README.
