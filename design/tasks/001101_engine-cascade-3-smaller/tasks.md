# Implementation Tasks: Cascade-3 Smaller Routed Experts, Part 1: Q3G64A and Q2G64A Affine Formats with the Quality Numbers

## Code (slice 1 — container, formats, tests)

- [x] Create a feature branch from current `main`; note the commit it starts from
      (branch `feature/001101-cascade-3-smaller-routed` at main `9b6932ba2`); BF16-shard + v1-pack
      download started detached first (`.scratch/download_model.sh` -> `.scratch/download.log`).
      **Slice 1 merged as PR #175 (main `ee831d34d`, which also carries PR #173's c3_main.cpp
      path-parity dump work); slice-2 commits rebased onto that main (`05117898a` + `08fa1dfa7`),
      re-verified (full 18/18, quant 5/5, cleanroom 0, CUDA sm_89 + sm_120 both clean), and pushed
      to the branch as a fast-forward for the reviewer's second PR**
- [x] `quant/c3_q4g32.hpp`: dtype codes `kC3Q4DtypeQ3G64A = 4` / `kC3Q4DtypeQ2G64A = 5`, the two
      footprint cases in `c3_q4g32_entry_data_bytes`, container constants `kC3Q4Q3GroupBytes = 28` /
      `kC3Q4Q2GroupBytes = 20`, `c3_q4g32_pack_entry_append` accepts 4/5, the new
      `c3_q4g32_pack_entry_parse_expert` (max dtype 5) beside the untouched strict and `_q8` parses,
      refusal known-list tiers updated; comment that the header's `group_size` stays 32 and the
      per-entry dtype governs the affine group size 64
- [x] `quant/c3_qg64a.hpp`: shared affine core + `c3_q3g64a_*` / `c3_q2g64a_*` pack_row, dequant_row,
      cols_ok, row_bytes, tensor_bytes, expert_bytes helpers; header comment = format spec + byte
      arithmetic only (no unmeasured speed/residency claims); `static_assert`s against the container
      constants
- [x] `quant/c3_qg64a_test.cpp`: constants + size-arithmetic pins; hand-computed bit-packing
      patterns; round trip with the worst-case error bound over seeded random + adversarial rows
      (all-equal, all-zero, min==max, huge range); full-range rows land on q = 0 / qmax; expert-bytes
      pins (4,365,312 / 3,118,080 per slot, 12,851,478,528 / 9,179,627,520 for 2,944 experts)
- [x] `quant/c3_qg64a_test.cpp` container cases: mixed FP32/BF16/Q4G32/Q3G64A/Q2G64A pack round-trips
      through the new parse; strict parse and `_q8` parse refuse dtypes 4/5 with the clear message;
      a dtype-6 poke refused by all three parses; a v1-only pack parses identically through all three
- [x] Register `c3_qg64a_test` at the cascade3 top-level `CMakeLists.txt` (beside `c3_q8g32_test`)
      and in the standalone `quant/CMakeLists.txt`
- [x] Slice 1 green: standalone `quant/` CMake + CTest (5/5), full `engine/src/cascade3` CPU CMake
      + CTest (**18/18** — the reviewer's "20" does not match main `9b6932ba2`; 17 pre-existing +
      `c3_qg64a_test`), `python3 tools/check_no_ggml.py --sources` = 0 problems (74 files carry
      provenance wording); committed `733224345`, pushed, slice-1 PR proposed

## Code (slice 2 — tool, CPU read, docs)

- [x] `quant/c3_quantize.cpp`: `--expert-dtype q4g32|q3g64a|q2g64a` (default `q4g32`), expert role
      maps to the chosen dtype, dtype-aware cols gate (64 for the affine formats), `Stats` buckets
      4 → 6, `dtype_name` cases, help text; trunk and exact roles untouched; composes with
      `--q8-trunk` / `--keep-bf16-trunk`
- [x] `quant/c3_quantize.cpp`: per-tensor relative RMS (worst-10 list, the Q8 pattern) + per-MoE-block
      per-role (up/down) relative RMS accumulation for every expert dtype including `q4g32`, with the
      23-row table printed after the run
- [x] `c3_main.cpp`: `PackSource::open` switches to the new parse; `f32_vec_entry` gains the dtype-4/5
      dequant-at-load branches; `PackSource::dtype_name` gains the cases; `bf16_plan`/`bf16_bytes_entry`
      refuse the affine formats loudly; `f32_plan` accepts them; the GPU
      `validate_experts_pack` refusal message names the new dtypes
- [x] Slice 2 green: standalone quant CTest 5/5, full cascade3 CPU CTest **18/18**, cleanroom
      `check_no_ggml --sources` = 0 problems, Docker CUDA compile clean on **sm_89 and sm_120**
      (0 errors, `nvidia/cuda:13.0.2-devel-ubuntu24.04`, `STRATA_CASCADE3_CUDA=ON`, both link
      `strata-cascade3`); slice-2 commit `9f6b55233` held locally until slice 1 merges

## Measurements (sandbox, detached runs, logs under `.scratch/`)

- [x] Download the BF16 shards (~55 GB) and the v1 pack (sha256 verified
      `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`; ~10 min total)
- [x] Build the Q3G64A-experts pack (`--keep-bf16-trunk --expert-dtype q3g64a`, detached) and the
      Q2G64A one; record `--dry-run` buckets, measured pack bytes and expert bytes beside Q4G32's.
      **Measured 2026-12-23, sandbox i5-13500, both runs 15:38-16:00Z in parallel (~22 min):**
      Q3G64A pack = **17,276,470,016 B (16.09 GiB)**, experts 5,888 tensors / **12,851,478,528 B
      (11.97 GiB)** — exactly the arithmetic; Q2G64A pack = **13,604,619,008 B (12.67 GiB)**,
      experts **9,179,627,520 B (8.55 GiB)** — exactly the arithmetic; v1 = 20,948,321,024 B
      (19.51 GiB), experts 16,523,329,536 B (15.39 GiB). Relative RMS per block (worst up / down):
      Q3G64A ≈ 0.203 / 0.195 worst-of-5888 (blocks 0.193-0.203); Q2G64A ≈ 0.567 / 0.509
      worst-of-5888. Full 23-row tables captured in `.scratch/quantize-q{3,2}.log` and pasted below
      in design.md
- [~] **Second PR proposal written** (`prp_01mahr68...`, title "[Engine] Cascade-3 smaller routed
      experts, slice 2: --expert-dtype q3g64a|q2g64a, the CPU read and the quality numbers") —
      awaiting the reviewer's approval; the branch (fast-forward of main `ee831d34d`) carries
      `05117898a` + `08fa1dfa7` and will receive the docs commit when the campaign lands
- [x] 18 CPU dumps — **12 of 18 done, the 4-prompt plan complete** (all of prose-01/02, code-01,
      json-01 for v1, q3 and q2; sizes verified; solo rate 0.09-0.12 tok/s). Skipped per the
      reviewer's smaller plan (recorded in the docs' Not run line): code-02 x3, json-02 x3, the
      v1 France dump (v1's France answer is documented from the Q8G32 section's measurement)
- [x] `cascade3_pack_compare.py --json` comparisons — **8 rows computed** (4 prompts x 2 formats;
      code-02/json-02 skipped with the dumps). Aggregate read: q3 mean KL 0.13-0.30, top-1
      72-83%; q2 mean 0.51-1.16, top-1 53-58%; scale = the Q8G32 trunk's 0.0186 / 96.6%. France
      check: id 6993 = " Paris" top-1 on all three packs
- [x] 23-row per-block RMS tables per format — **one merged table in the docs** (Q4G32 beside
      Q3G64A beside Q2G64A, up and down per block); `.scratch/cascade3-q4g32-rms.c3q` deleted after
      extraction
- [x] **Q4G32 per-block RMS table (the reviewer's addition):** the `--expert-dtype q4g32` run
      FINISHED before the sandbox stop (16:42-16:58Z, full 20,948,321,024 B pack, log has the
      table); table extracted into design.md and kept; `.scratch/cascade3-q4g32-rms.c3q` to delete
      after the docs section lands
- [~] **Q4G32 per-block RMS table (the reviewer's addition):** a `--expert-dtype q4g32` quantize
      run (default format) launched detached 16:4xZ to `.scratch/cascade3-q4g32-rms.c3q`
      (`.scratch/quantize-q4rms.log`) — its 23-row table goes beside the two new ones in the docs
      section; the written file is deleted after the table is extracted
- [x] `tools/cascade3_prompts`-style France token file made with the repo tokenizer path
      (`.scratch/france.ids` = [1, 1784, 8961, 1307, 5498, 1395]; tokenizer.json sha256 matches the
      README's)
- [ ] 18 CPU dumps (3 packs x six `*-short.ids`, serial, one `--expert-cache-mb` on every run, each
      dump exactly 16,777,472 bytes) + the France token file on each pack
- [ ] 12 `cascade3_pack_compare.py --json` comparisons + overall rows (the `.scratch/overall.py`
      pattern); the France check (argmax 6993 = " Paris") on each pack — **4 of 12 computed and
      recorded in design.md** (prose-01/02 x q3/q2; the early read: q3 mean 0.18-0.30 / 72-77%
      top-1, q2 mean 0.59-1.16 / 53-56% — both far above the Q8G32 trunk's 0.0186 / 96.6%)
- [ ] Collect the 23-row per-block RMS tables per format from the quantize logs

## Docs and PR

- [x] `docs/CASCADE3.md`: section "Smaller routed experts: the quality cost" before "## Status" —
      format intro, dtype codes 4/5, build commands, the measured pack/expert bytes table, the
      merged 23-row RMS table, the KL/top-1 table for the four prompts (each row = Q4G32 v1 -> the
      affine pack, with the Q8G32-trunk 96.6% figure cited for scale), the France check, the
      machine + commands, the Not run line (code-02/json-02 x3 + the v1 France dump, with why),
      and the plain recommendation (no promise). Committed `7cf423ba2`, pushed to the branch
- [~] Rebase onto `main` (done through `d99c81fa8`); fill `.github/pull_request_template.md` in
      order; the PR body lists every run (command, machine, count) and a "Not run" list; no speed
      or VRAM-fit claims; if a format is bad, the table says so — **PR #178 (Draft) body to be
      updated with the final numbers now**
