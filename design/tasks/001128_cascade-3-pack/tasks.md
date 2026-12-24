# Implementation Tasks: Add c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)

Work on a branch off fork `main` (`89d7f2462` or later; rebase onto `main` before the PR). Commit and push
after every finished step. End every turn with one line naming the next step. No pack or model download; no
edits outside the five files listed here; `c3_q4g32.hpp` and `c3_quantize.cpp` untouched.

## Setup

- [x] Branch `feature/001128-add-c3packstats-a-cpu` exists (Helix-created) at base `89d7f2462` (= fork `main`, mergeable).
- [x] Confirm base: HEAD = `89d7f2462`; doc line numbers verified by name lookup during planning.

## Step 1 — the header (`c3_pack_stats.hpp`)

- [~] Add `engine/src/cascade3/quant/c3_pack_stats.hpp`: header-only, std-only, includes only `c3_q4g32.hpp`.
- [ ] `C3PackStatsRecord` struct with all counters from design.md, including the five Part-B unit fields
      (always 0 in Part A).
- [ ] Reviewer change 1: the counters are an **accumulator** — `begin(rows, cols)`, `add_packed(whole groups
      or whole rows)`, `finish(record)` — so no read ever needs the whole tensor (a shared BF16 tensor is
      19,955,712 B; reads are at most 4 MiB). Column state (`zero_cols`, per-position sums), row sums, the
      scale-pattern table and min/max live across batches. Split-count test: one ~64×96 tensor counted in one
      piece and in pieces of 1, 7 and the rest gives the same record in every field, Q4G32 and BF16.
- [ ] Reviewer change 8: `log2(|s|)` and `s*s` come from a one-time 65,536-entry scale-pattern table; row and
      column means come from sums of those doubles.

## Step 2 — the tool shell (`c3_pack_stats.cpp`)

- [ ] Add `engine/src/cascade3/quant/c3_pack_stats.cpp`: argv parsing (`<pack.c3q> [--only SUBSTR]
      [--tsv FILE]`), exit 2 + usage on bad args, exit 1 + `c3_pack_stats: error: <reason>` on bad pack.
- [ ] Per-kind stdout lines (weights, bpw, zero-weight %, zero-group %, `h_code`, `4 - h_code`, mean levels,
      few-level %, outlier %, `h_scale`, `(16 - h_scale) / 32`, `alloc_gain`, `var_resid` labelled octaves^2,
      zero rows, zero columns); the dtype 3/4/5 shared "no unit counters" lines; write `--tsv` file.

## Step 3 — the tests (`c3_pack_stats_test.cpp`)

- [ ] Test style from `c3_qg64a_test.cpp` (check/check_eq, SplitMix64); pack assembly from
      `c3_q4g32_expert_test.cpp`.
- [ ] Tests 1-6: single-group/hand-bytes counters (values in design.md; 1e-6 tolerance on floats).
- [ ] Test 7: the 2×64 scale-variance pack (`var_row` 1.0, `var_col` 0.25, `var_resid` 0, `log2s_std`
      1.118034, `h_scale` 2.0, `alloc_gain` 0.704695).
- [ ] Test 8: 4,096 Gaussian groups, 128×1,024 (bands: zero share [0.125, 0.140], `h_code` [3.60, 3.65],
      levels [11.5, 11.9], `log2s_std` [0.24, 0.30], `c_n8` 0; report a failing band, never widen it).
- [ ] Test 9: tiny pack under `std::filesystem::temp_directory_path()` (bias + routed pair + BF16 shared
      pair, layer 1): kind/total add up; two walks give identical TSV text; truncated-by-one-byte file gives
      the bad-pack error.
- [ ] Register `c3_pack_stats_test` and `c3_pack_stats` in `quant/CMakeLists.txt` (as `c3_qg64a_test` /
      `c3_quantize` are); register the test in `engine/src/cascade3/CMakeLists.txt` (target + `add_test`).
- [ ] Commit and push.

## Step 4 — validation (all commands, machine = Helix sandbox, RTX 4000 SFF Ada unused)

- [ ] `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] `.venv/bin/cmake -S engine/src/cascade3/quant -B .scratch/build-c3-quant -G Ninja && build && ctest`
      → all green, `-Wall -Wextra` clean.
- [ ] `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON && build &&
      ctest` → `c3_pack_stats_test` green, no regressions.
- [ ] `python3 tools/check --only cmake-cpu,docs` → green (settings-register red on clean main → name it in
      the PR and leave it).
- [ ] `git diff --stat` → only the five files; under 600 changed lines (else stop, push green, note the
      follow-up ticket).
- [ ] Clean `.scratch/` build dirs out of the worktree; commit and push.

## Step 5 — PR draft and hand-off

- [ ] Write/refresh `pr-body-draft.md` (this folder) from `.github/pull_request_template.md`, in order:
      `[Engine]` title; Related discussion = the Helix spec task (001128) as the scope-approved ticket, and
      the roadmap motivation (`docs/CASCADE3_QUANT_ROADMAP.md`, owner, 2026-12-23, PR #189); Validation lists
      each command with machine and counts (`ctest n/n`, `pytest`/check results), then **Not run: the real
      pack** (coordinator measures it), any GPU, the RTX 5060 Ti, the MacBook, Metal, KL/top-1 (no weight
      changes — nothing to compare); Quality and parity: `n/a — a statistics tool changes no model math or
      kernel`; Limits: Part B is a separate task (levels expert/block_role/block, unit counters, router
      lines, free-bytes estimate, the `docs/CASCADE3.md` "Pack statistics" section).
- [ ] Rebase the branch onto fork `main` (say which commit), push, and hand off — the coordinator opens the
      pull request and runs the tool on the real pack (`--only .layers.3.` first, then `.layers.6.`, then the
      whole pack twice) on another machine.
