# Implementation Tasks: Add opt-in Q4G32 scale search to c3_quantize (--q4-search)

Branch: `feature/001137-engine-c3quantize-opt-in`, cut from `main`. Before starting: `git fetch origin --tags`,
check whether `feature/001134-cascade-3-pack` (pack-stats Part B) has merged - if it has, rebase onto `main`
after it so the `c3_pack_stats` edits land on top of it. Keep scratch artifacts under `.scratch/`.

## Setup

- [x] Verify git state: branch `feature/001137-add-opt-in-q4g32-scale` checked out at `origin/main` e0ddef962; Part B (001134) not merged yet - rebase late if it lands.
- [x] Baseline: build + ctest the cascade3 standalone tree - recorded in `.scratch/baseline-ctest.txt` (see tasks below for the command).

## Search core (`c3_q4g32.hpp`, header-only, std-only; `c3_q4g32_pack_row` untouched)

- [x] Add `c3_q4_round_half_away(float)` - implemented as `c3_q4_round_ratio`: ratio clamped to [-9, 9] first,
      then int conversion (no guard, no branch), then ties away from zero; bit-exact with `clamp(roundf(x))`
      (reviewer point 3).
- [x] Add the 24-entry `constexpr` k-grid (0.62 to 1.16 inclusive, from the one formula).
- [x] Add `c3_q4g32_search_pack_group` / `c3_q4g32_search_pack_row`: candidate 1 is byte-for-byte what
      `c3_q4g32_pack_row` writes (via the extracted `c3_q4g32_pack_group`; reviewer point 2 - never-worse is
      true by construction); every other candidate and the fit passes evaluate codes at their FP16-stored
      scale; the error and fit sums use 8 fixed lanes added up in lane order (reviewer point 4).
- [x] Update the `c3_q4g32.hpp` header comment: what a searched pack holds vs today's.

## Search unit tests (`c3_q4g32_test.cpp`)

- [~] Rounder tests: the .5 borders (+-0.5 .. +-8.5, +-9), the clamp edges, huge magnitudes and inf, the
      0.5 - 2^-25 double-rounding trap, and a 400k random-bit sweep vs `clamp(std::round(x))`.
- [~] Property test: random (3 amps), one-large-outlier, constant, alternating, tie-for-largest, FP16-limit
      tiny and all-zero groups; searched error <= today's (the 8-lane measure, both sides), changed bytes
      only on a strict improvement, deterministic repeats.
- [~] Reader -8 proof (CPU): hand-packed rows where code -8 meets a positive and a negative scale, checked
      against hand-worked values through `c3_q4g32_dequant_row`, `c3_q4g32_dot_row_fp32`, and the AVX2 rows
      (the file/section where the AVX2 cases live).

## Tool (`c3_quantize.cpp`)

- [x] Add `--q4-search` and `--threads N` (digits only, 1..256, `--align-experts` validation style; default 0
      = core count, 0 -> 1) to `Options`, the usage text, and the if-chain.
- [x] Validation: `--threads` without `--q4-search` -> `fail(...)`; after the job list (both dry-run and write
      modes), `--q4-search` with no Q4G32 tensor -> option-style usage error.
- [x] Threaded search path in `write_tensor` for Q4G32 jobs: N contiguous row chunks, `std::thread` fork/join
      (the `c3_parallel_read.hpp` pattern), staged tensor buffer, per-row `(sq_err, sq_src)` partials merged
      in row order into the existing RMS accumulators. Every non-searched path byte-identical to today.
- [x] Confirm the report prints for a searched run (same accumulators; no new format).

## End-to-end test (`c3_quantize_align_test.cpp`)

- [x] Without the switch: the pack sha256 still equals the pinned `main` digest (AC1).
- [x] With `--q4-search`: same size, every table entry equal (AC2); `--threads 1/3/8` produce identical data
      sha256 (AC5); the usage errors exit as specified (AC8).
- [x] Test bug found while running: `--q4-search --expert-dtype q3g64a` (without `--keep-bf16-trunk`)
      legitimately SUCCEEDS - the trunk still packs Q4G32 and is searched. The refusal case needs
      `--keep-bf16-trunk` too; the trunk-only case is now pinned as a positive dry-run check.

## Readers

- [x] CUDA: extend `c3_gpu_moe_batch_cuda_test.cu` with the same -8 / negative-scale rows through
      `c3_q4g32_cuda_gemv`, `c3_q4g32_cuda_gemv_batched`, `c3_q4g32_cuda_dequant_bf16`, checked against the
      CPU on the same rows (no new program). One test-side fix during bring-up: the batched API scatters
      hit h's rows via `row_idx[h] * out_stride` - the identity mapping, not zeros.
- [x] Metal: add one case with -8 + negative scale to the existing Metal test that drives `c3_q4g32_gemv`
      (`c3_metal_parity_test.mm`, inside `test_q4g32_gemv`, after the hand-bytes section; nothing else under
      `engine/src/cascade3/metal/`); it cannot be compiled here - listed under "Not run" in `pr-body.md`.

## `c3_pack_stats`

- [x] Add the negative-scale + -8 cases to `c3_pack_stats_test.cpp` (finite `log2s_*`, correct `c_n8`,
      `badscale_groups == 0`; shipped-style pack output unchanged). Touch `c3_pack_stats.hpp/.cpp` only if the
      test exposes a real defect; keep those lines minimal (Part B ticket is in flight on the same files).
      Result: ZERO source lines changed - the scale table already takes log2|s|, the code counters are
      sign-blind; four new hand-pinned cases (+ the TSV c_n8 cell) pass, 176/176 checks.

## Docs

- [x] `docs/CASCADE3.md`: short section - the switch, the measured table with BOTH labels (relative RMS -16.6%,
      squared error -30.4%; reviewer point 6), the credit line, the speed numbers, and the quality pointer.
- [x] `docs/CASCADE3_QUANT_ROADMAP.md`: tick step 1 (#217); write the D/Z/H/O results next to the table.
      Rebase note: statistics Part B merged first and had ALREADY ticked step 1 with its own richer analysis,
      and the coordinator had recorded "What better scales gave" (searched pack measured on 384 positions:
      weights a sixth closer, answers not better, shipped pack stays). Both kept; my whole-file numbers added;
      the B bullet now carries both the coordinator's measurement and the in-flight switch pointer.

## Measurement

- [x] Throwaway `.scratch/q4search_bench.cpp`: weights/s for `c3_q4g32_search_pack_row`, one thread and N
      threads, on 32.3M synthetic weights, the tool's own flags. One thread 4.11M w/s (29.4B ~ 119 min), two
      threads 8.09M w/s (2.0x), twelve threads 34.6-35.6M w/s over three runs (spread ~3%) - 29.4B ~ 13.8 to
      14.2 min, inside the under-30-minutes aim. Cause of the >12-thread slowdown found and recorded: this
      sandbox is cgroup-capped at 12 cores (`cpu.max` 1200000/100000); past the cap, threads only add throttle
      stalls (16 threads ~ 40 min, 20 threads ~ 50-57 min).

## Checks and delivery

- [x] ctest green: quant standalone 7/7 (1,310,400 + 297 + 176 checks), cascade3 tree 23/23 (post-rebase, with
      Part B's test); `python3 tools/check_no_ggml.py --sources` = 0 problems; docs check 7/7.
- [x] Docker CUDA compile clean on sm_89 AND sm_120 (no warnings from the changed files); 1-shot GPU parity of
      the extended CUDA test on the RTX 4000: 47/47 (re-run after the rebase too).
- [x] Line budget: **963 changed lines** (tests 557, docs 45, source ~360) - over 600 as the reviewer allowed;
      no test cut.
- [x] Fill the PR template in order into `pr-body.md` with what was run and what was not; compile checks and
      hardware runs on separate lines.
- [x] Rebased onto `origin/main` `4e889a6de` (v0.2.41-wolf.1; after statistics Part B and the Wolf docs merges):
      one conflict in the roadmap, resolved keeping BOTH sides (Part B's richer step-1 analysis + the
      coordinator's "What better scales gave" quality section); one API fix (`c3_pack_stats_tsv_text` gained an
      `experts` argument). Re-validated everything after the rebase.
- [x] Push the branch to `origin` (kingdonb/Strata only). The coordinator opens the pull request - not opened
      here; `pr-body.md` is ready for them.
