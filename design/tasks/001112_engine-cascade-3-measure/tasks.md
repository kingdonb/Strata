# Implementation Tasks: Cascade-3 --path-parity: measure prefill-vs-decode top-1 divergence

Work happens in `/home/retro/work/Strata` (branch off `main`), scratch under `.scratch/`,
results noted to `.scratch/path-parity-notes.md` as each step lands.

## Build the measurement

- [x] Create the feature branch off current `main`; note the base commit in `.scratch/path-parity-notes.md`.
- [x] Write `engine/src/cascade3/c3_path_parity.hpp`: `c3_path_parity_top2` (top1, top1_val,
      gap = top1 - top2; ties -> lower id), `C3PathParityFlip`, `C3PathParityReport`
      (add(), counters: positions / flips / overall max_abs / sum_abs; flip list, capped 32
      for printing) — pure C++, no CUDA, no engine includes.
- [x] Write `engine/src/cascade3/c3_path_parity_test.cpp`: synthetic rows — clear winner,
      exact tie (lower id wins), near-tie gap ordering, hand-checked max/mean abs on a known
      delta pattern, a two-row report's counters and flip record.
- [x] Register the test in `engine/src/cascade3/CMakeLists.txt` beside `c3_logits_dump_test`
      (CPU only, `-Wall -Wextra`, TIMEOUT property, `add_test` in the tests block).
- [x] Add `C3GpuEngine::prefill_chunk_rows` (`gpu/c3_gpu_engine.hpp/.cu`): the
      `prefill_chunk(..., nullptr, false, stream)` trunk road, then the per-position
      decode-shaped tail (rmsnorm -> bf16 -> `gemv_bf16` lm_head -> D2H copy into the
      caller's pinned `out_rows`), one sync at the end; guard `slot`/`n_tokens <= max_chunk_`.
      No `metal/` edits.
- [x] Add the bridge function `c3_gpu_bridge_prefill_chunk_rows` (`c3_gpu_bridge.hpp/.cu`),
      the `verify_chunk` glue pattern.
- [x] CLI in `c3_main.cpp`: parse `--path-parity`; validation (own mode, needs `--pack` or
      `--model-dir` + `--parity-tokens-file`, pins bf16, GPU-only die message); token reader
      consumed verbatim (whitespace-agnostic, empty file dies, no exact-count check).
- [x] Add `run_path_parity_gpu`: load engine (pack/model-dir), then per invocation —
      pass A (`reset_slot_`, per-token `c3_gpu_bridge_decode_step_sample` +
      `c3_gpu_bridge_host_logits` copy into `rows_a`, top-2 per row), pass B (`reset_slot_`,
      chunks of `min(kC3ServePrefillChunk, prefill_chunk_cap())`, pinned chunk-rows staging +
      `c3_gpu_bridge_prefill_chunk_rows`, compare per position via `C3PathParityReport`),
      print the D6 report. Exit 0 on a completed run.
- [x] Run `python3 tools/check_no_ggml.py --sources` (expect 0 problems).
- [x] CPU build + ctest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja
      && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir
      .scratch/build-c3 --output-on-failure` — record the pass count.
- [x] Docker CUDA compile: `nvidia/cuda:13.0.2-devel-ubuntu24.04`, sm_89 with `-Wall -Wextra`;
      then a sm_120 compile-only pass. Record both.

## Capture the inputs

- [x] Fetch the two HF files to `.scratch/` (`tokenizer.json`, `chat_template.jinja` — the
      prompt README's commands; check the recorded sha256).
- [x] Write the two message lists (prose 2-turn chat; tool-call JSON request) and render them
      with the pack's `chat_template.jinja` the way `terminal/serve/frontend.py`
      `ChatTemplate.render` does (`add_generation_prompt=True`).
- [x] Encode with the README recipe (`nemochonk_tokenizer.load_dir` over
      `cascade3_tokenizer.convert()` output), prepend BOS, wrap 16/line; write
      `tools/cascade3_prompts/chat-01.ids` + `chat-02.ids` (~150-300 ids each; trim the
      conversations if longer).
- [x] Add the prompt README subsection: the two files, the message lists, the render+encode
      commands, the BOS note.

## Measure on the Ada

- [x] Fetch the real pack to `.scratch/`:
      `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` -> `cascade3-q4g32-bf16trunk.c3q`
      (19.51 GiB); record the sha256 in the notes.
- [x] Stage the CUDA runtime libs (`libcudart/cublas/cublasLt.so.13*`, `libstdc++.so.6*`)
      into `.scratch/cudalibs/` beside the binary (the rootless-Docker execution pattern).
- [x] Check `nvidia-smi` before the first real-pack run; if busy, wait 5 min and re-check
      (up to 6 times); never kill a foreign process.
- [x] Run the 8 inputs, one invocation each, back-to-back:
      the six full `tools/cascade3_prompts/{prose-01,prose-02,code-01,code-02,json-01,json-02}.ids`
      + the two chat files; `LD_LIBRARY_PATH=... timeout 120 .../strata-cascade3 --path-parity
      --pack .scratch/cascade3-q4g32-bf16trunk.c3q --parity-tokens-file <file>`; tee stdout to
      `.scratch/path-parity-out/<name>.log`; unload only while measuring (runs are short).
- [x] Assemble the 8-row table (file, positions, flips, flip min-gap, overall max_abs,
      mean_abs) and the near-ties paragraph from the logs into `.scratch/path-parity-notes.md`.

## Document and ship

- [x] Add the `docs/CASCADE3.md` section "Prefill path vs decode path": the mode's command,
      the machine (RTX 4000 SFF Ada, sm_89, CUDA 13.0.2), the 8-input table, the
      near-ties paragraph, and the "what this does not cover" line (chunk size is the serving
      chunk; one seed-free greedy comparison per position). Slice 1 carries the six-file
      table; slice 2 extends it to the 8 inputs.
- [x] If a cheap fix showed itself, add one sentence naming the proposed follow-up ticket —
      no fix in this PR.
- [~] Self-review the diff against the scope guards (no serving change, no metal edits, no
      lossless-branch merges); clean `.scratch/` artifacts out of the git status.
- [x] Self-review the diff against the scope guards (no serving change, no metal edits, no
      lossless-branch merges); clean `.scratch/` artifacts out of the git status.
- [x] Rebase onto `main` (say which commit), open the PR titled
      `[Engine] Cascade-3: --path-parity, measure prefill-vs-decode top-1 divergence`; body:
      the table, the run list (command + machine + count per check: ctest, cleanroom, Docker
      compiles, the 8 GPU runs) and the Not-run list (RTX 5060 Ti, sm_120 hardware, Metal
      build, full `tools/check`). **Slice 1 MERGED as PR #169** (Mac build + ctest 20/20 on
      the reviewer's side). Slice 2: **PUSHED** — one commit `e553907a3` on `17cf5a019`,
      fast-forwarded onto the task's first (approved, merged) branch
      `feature/001112-cascade-3-path-parity` (`git push origin
      e553907a3:refs/heads/feature/001112-cascade-3-path-parity`, 4f55c250f..e553907a3, no
      force) after the second-branch proposal proved unapprovable (the tooling approves one
      branch per task). Chat rows re-measured per the reviewer with
      `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0` (chat-01 7/180, chat-02 5/75,
      chat-02 twice with identical rows — the first exact cross-load prefill repeat; all 82
      8-input flips below 0.5). The reviewer opens the PR with the proposal's title and body.
- [ ] After slice 2's PR merges: confirm nothing else pends on this ticket. NO fix work — the
      reviewer assigned the prefill non-repeatability cause hunt to ticket
      spt_01mafze2kbnwhf5fkd4skdp75s; the epsilon guard is that ticket's to consider, not
      this one's.
