# Implementation Tasks: Add c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)

Work on a branch off fork `main` (`89d7f2462` or later; rebase onto `main` before the PR). Commit and push
after every finished step. End every turn with one line naming the next step. No pack or model download; no
edits outside the five files listed here; `c3_q4g32.hpp` and `c3_quantize.cpp` untouched.

## Setup

- [x] Branch `feature/001128-add-c3packstats-a-cpu` exists (Helix-created) at base `89d7f2462` (= fork `main`, mergeable).
- [x] Confirm base: HEAD = `89d7f2462`; doc line numbers verified by name lookup during planning.

## Step 1 — the header (`c3_pack_stats.hpp`)

- [x] Add `engine/src/cascade3/quant/c3_pack_stats.hpp`: header-only, std-only, includes only `c3_q4g32.hpp`.
- [x] `C3PackStatsRecord` struct with all counters from design.md, including the five Part-B unit fields
      (always 0 in Part A).
- [x] Reviewer change 1: the counters are an **accumulator** — `begin(rows, cols)`, `add_rows()` /
      `add_groups()` (whole rows / whole groups), `finish(record)` — so no read ever needs the whole tensor.
      Column state (`zero_cols` via per-column non-zero tallies, the per-position sums of log2|s|), the row
      tallies, the scale-pattern table and min/max live across batches. Split test: one 64×96 tensor counted
      in one piece and as 1+63, 7+57 and 56+8 gives the same record in every field, Q4G32 and BF16 (passed,
      after fixing two inverted tallies the split test caught).
- [x] Reviewer change 8: `log2(|s|)` and `s*s` come from a one-time 65,536-entry scale-pattern table; row and
      column means come from sums of those doubles. Bench (below): the table build costs ~2 ms.

## Step 2 — the tool shell (`c3_pack_stats.cpp`)

- [x] Add `engine/src/cascade3/quant/c3_pack_stats.cpp`: argv parsing (`<pack.c3q> [--only SUBSTR]
      [--tsv FILE]`), exit 2 + usage on bad args, exit 1 + `c3_pack_stats: error: <reason>` on bad pack.
- [x] Per-kind stdout lines with "-" for every number of a kind that was not counted (reviewer change 5;
      BF16 shared counts zero_weights too, so its zero-weight % is a number). `--help` carries the dtype
      "mixed" note (reviewer change 6). The dtype 3/4/5 shared "no unit counters" lines.
- [x] Reviewer change 7: `--tsv` is checked after closing; an unwritable path is exit 1 with one line
      (tested with a path in a folder that does not exist).

## Step 3 — the tests (`c3_pack_stats_test.cpp`)

- [x] Test style from `c3_qg64a_test.cpp` (check/check_eq, SplitMix64); pack assembly from
      `c3_q4g32_expert_test.cpp`.
- [x] Tests 1-6: single-group/hand-bytes counters (values in design.md; 1e-6 tolerance on floats).
- [x] Test 7: the 2×64 scale-variance pack (`var_row` 1.0, `var_col` 0.25, `var_resid` 0, `log2s_std`
      1.118034, `h_scale` 2.0, `alloc_gain` 0.704695).
- [x] Test 8: 4,096 Gaussian groups, 128×1,024, seed 1 — zero share 0.13217, `h_code` 3.62441, mean levels
      11.6338, `log2s_std` 0.260996, `c_n8` 0: every band holds (bands not widened).
- [x] Test 9: tiny pack under `std::filesystem::temp_directory_path()` (bias + routed pair + BF16 shared
      pair, layer 1): kind/total add up (16,512 weights / 21,504 bytes); two walks give identical TSV text;
      truncated-by-one-byte file gives the bad-pack error. Reviewer change 4: a second pack stores the data
      in reverse order with 48-byte gaps between the tensors and gives byte-identical records (a position
      worked out from the neighbour would give wrong counts).
- [x] Reviewer change 2: the TSV column count is counted, not remembered — the header and every row carry
      exactly 50 tabs (51 columns); the total row's dtype cell is "mixed", kind rows keep the number.
- [x] Reviewer change 3: a 24-byte file claiming 4,294,967,295 tensors is refused with a one-line reason
      before anything is allocated (the walk checks `n_tensors <= (size - 24) / 160` first).
- [x] Reviewer change 1's split test (see Step 1) and the CLI subtests: `--help` exits 0; no args and an
      unknown flag exit 2; a truncated pack exits 1 with exactly one stderr line; a good run writes the TSV;
      `--only` keeps the right entries (2 routed tensors; no match → header only); an unwritable `--tsv`
      exits 1 with one line. (CLI subtests run when the test is given the tool binary as argv[1]: the
      standalone quant build passes it; the engine build registers the test without it.)
- [x] Register `c3_pack_stats_test` and `c3_pack_stats` in `quant/CMakeLists.txt` (as `c3_qg64a_test` /
      `c3_quantize` are); register the test in `engine/src/cascade3/CMakeLists.txt` (target + `add_test`).
- [x] Commit and push.

## Step 4 — validation (all commands, machine = Helix sandbox i5-13500 class, no GPU used)

- [x] `python3 tools/check_no_ggml.py --sources` → **0 problems** (one pre-existing note about
      `terminal/tools/strata_tokenizer.py` in the wording list — verified identical on clean main
      `89d7f2462` with a worktree build).
- [x] Standalone quant: `.venv/bin/cmake -S engine/src/cascade3/quant -B .scratch/build-c3-quant` (Ninja
      from `.venv/bin`, not on PATH) + build + ctest → **7/7**, compile clean under `-Wall -Wextra`.
- [x] Engine: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON` +
      build + ctest → **21/21**, compile clean under `-Wall -Wextra`.
- [x] `python3 tools/check --only cmake-cpu,docs` → docs **7/7 passed**; cmake-cpu **red on clean main
      too**: `arch_defaults_test` (engine/src/core, 2 getenv assertions) fails identically in a worktree
      build of main `89d7f2462` in this sandbox — named in the PR and left, per the ticket. cmake-cpu also
      needs cmake/ninja on PATH (`.venv/bin`), which the sandbox does not carry by default.
- [x] Reviewer change 8 bench (`g++ -O2 -std=c++20`, same box): 20,000 rows × 2,688 cols made up in memory
      (1.68M groups, 53.76M weights) counted in **0.173 s** warm (0.171 s first run — the 65,536-entry
      scale table costs ~2 ms). Projected whole pack (458,981,376 groups): **~47 s** of counting, so the
      coordinator's full-pass runs stay far inside the one-hour budget.
- [x] `git diff --stat` → 1,746 code lines + 29 CMake lines = **1,775 changed lines** (over the 600
      guideline; the reviewer's instruction "if tests push the change over 600 lines, keep the tests and say
      the number in the pull request" applies — the tests are 814 of the lines and were kept whole; the
      header is 758 and the tool 174).
- [x] `.scratch/` cleaned of build dirs before committing (bench + bench.txt kept out of the commits).

## Step 5 — PR draft and hand-off

- [x] `pr-body-draft.md` refreshed with the real counts, the bench number, and the two pre-existing reds
      named (arch_defaults_test on cmake-cpu; the check_no_ggml list note), both verified on clean main.
- [x] Branch merged onto fork `main` (base `89d7f2462` = origin/main at branch creation; `git merge-base
      --is-ancestor origin/main HEAD` → mergeable), pushed; the coordinator opens the pull request and runs
      the tool on the real pack on another machine.
