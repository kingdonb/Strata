# Implementation Tasks: Could Cascade-3 take an n-gram memory table (PLE / Engram)

- [ ] Set up: `git fetch origin --tags` in `/home/retro/work/Strata`; note whether `v0.2.40` is now
      reachable. If yes, check out/read the tag read-only (`git show v0.2.40:engine/src/dsv41/…`);
      if no, fetch `engine/src/dsv41/` files from upstream GitHub at tag `v0.2.40` and note the
      source. Do not switch branches in the working tree.
- [ ] Part 1a (PLE): read `engine/include/strata/kernels/ngram.hpp` (hash: `ngram_rows`, key from
      last 3 token ids, 16 rows/token; `PleTable`; formats; `ple_gguf_table_only`), its caller
      cited as `qwen4exp.cpp` L1092-1124, `engine/include/strata/ngram/ple_reader.hpp` L1-16,
      `engine/include/strata/core/layer.hpp` L626-630, and the `--ple-io` doc rows in
      `docs/DETAILS.md` L1319-1323 + L1740-1743. Answer each requested question (key construction,
      tables/heads, row width/format, rows per token, injection layers, gate/projection between
      row and residual — the last two are confirm-or-correct) and record table size on disk per
      model with file:line labels.
- [ ] Part 1b (Engram): read `engine/src/ngram/hy4_engram_reader.cpp` (header comment L1, seed
      index/token map, LRU), `engine/include/strata/hy4flash_gguf/engram_io.hpp` L15-19,
      `geometry.hpp` L29-33, the `EngramSupply::open` callers (Metal and CUDA twins), and
      `docs/MODELS.md` L283-293. Same questions. Then the DeepSeek side: `ds4_engram_io.hpp` +
      2-3 callers from the tag/GitHub; name which files carry the third-party Project Maya port
      (license headers) and label their reading accordingly.
- [ ] Part 1c: write the ten-line "what both have in common / minimum an engine must do at
      inference" list.
- [ ] Part 2: re-verify Cascade-3 facts at implementation time — enumerate config keys from
      `engine/src/cascade3/c3_config.hpp` and tensor prefixes from
      `engine/src/cascade3/loader/c3_safetensors.hpp` L6-8; re-run a grep for
      `shortcut|engram|ple_|PleTable` over `engine/src/cascade3/**` and cite the result; state the
      shared-expert contrast (`docs/CASCADE3.md` L74-79); pick the two injection blocks from the
      pattern string (name indices and kinds) and confirm residual width 2688
      (`docs/CASCADE3.md` L57-61).
- [ ] Shortcut section: web-search for the vLLM pull request "Add Nemotron Shortcut" and the
      third-party blog post reading it; cite both with the `(third-party: …)` label and state
      plainly that no weights or model card are released. Write the short section: routed experts
      read the block's input, not the post-mixer hidden state, so dispatch can start before the
      mixer finishes; an architecture choice in a newer model (`model_type` `nemotron4`), not a
      lookup table; Cascade-3 does not have it (the grep above is the code evidence). Then the
      block-order answer: M and E are separate blocks with their own norms, the `E` block's router
      already reads its block input, so there is no within-block analogue to add; the cross-block
      analogue has no routing input before the previous block finishes — without retraining the
      only early guess is a prediction from recent token ids (idea B), and a wrong guess there
      costs a prefetch miss, never a wrong answer.
- [ ] Part 3 inference: write the lookup/add/file-format section; build the on-disk size table
      (1M / 16M / 256M rows × 2688 wide, BF16 and FP8) and the per-token RAM/SSD traffic line;
      list the engine files that would change with the ~400-800 line estimate; state the opt-in +
      bit-identical-when-absent contract and how parity would be checked.
- [ ] Part 3 training: write the honest section (memory for BF16 ~60 GB weights; why not inside
      `strata-cascade3` and not on a 16/20 GB card; smallest realistic setup; sparse-row
      grow/swap-while-serving property vs LoRA).
- [ ] Part 3 learnability + portability: separate published results (model cards, papers, with
      links) from forum claims (marked as such); write the carry-to-a-newer-model section (keys,
      data, recipe carry; rows do not; any mapping idea marked unproven unless cited).
- [ ] Idea B section (one section, after Part 3): define the prediction table — keyed by recent
      token ids, guesses which experts to fetch early, never changes the answer, filled by counting
      while serving. Read the engine side for upstream's analogues and cite them: the Qwen engine's
      `--expert-profile` / `expert_profile_save` / `expert_profile_save_every`
      (`app/host/server/run-config-check.mjs` KNOWN_KEYS; profile-filled VRAM expert tier) and
      NemoChonk's `--promote` (`app/host/tests/nemochonk-family.test.mjs` L30-35) — then state the
      contrast: those count hot experts and place tiers, none is keyed by recent token ids. End the
      section with the pointer: its measurement is the ticket "can the last few token ids predict
      the experts". Keep every other mention of tables in the note labeled as A (or explicitly not
      B) — the A/B separation pass below checks that.
- [ ] Assemble: the comparison table (upstream PLE vs DeepSeek Engram vs what Cascade-3 would
      need), the open-questions list, and the first-experiment section (what it needs: hardware,
      hours, data; what result stops the idea; no gain promised anywhere).
- [ ] Self-checks: file is under 300 lines; every statement carries one of the labels `(code:` /
      `(card:` / `(paper:` / `(third-party:` / `(inference)` (spot-check density by grep); all
      cited URLs resolve; plain-words style pass (short sentences, no jargon without a first-use
      explanation); an A/B separation pass — reread the draft and confirm no table is described as
      both answer-changing (A) and a prefetch hint (B); `python3 tools/check_no_ggml.py --sources`
      = 0 problems; docs check step if the repo defines one for new docs.
- [ ] Ship: create the feature branch, commit `docs/CASCADE3_ENGRAM.md` as the only change, rebase
      onto `main`, push, and open a PR titled `[Docs] …` whose body lists what was run (line
      count, label audit, link checks, check_no_ggml, docs check) and what was not run (no build,
      no GPU, no model download, Metal build n/a — no code).
