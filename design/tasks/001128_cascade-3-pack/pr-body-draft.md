# PR body draft — the coordinator opens the PR; numbers below are the implemented, measured ones

Title: `[Engine] Cascade-3: c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)`

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other].**

## Problem and result

The shipped pack stores the 2,944 routed experts as Q4G32 (4-bit codes in groups of 32, one FP16 scale per
group, 4.5 bits per weight, 15.39 GiB of the 19.51 GiB pack). We do not know how those bits are used, or
whether any unit or expert is dead. The owner put quantization research on the roadmap on 2026-12-23
(`docs/CASCADE3_QUANT_ROADMAP.md`, PR #189); that roadmap lists `c3_pack_stats` as the tool to write first
("What we measure first", item 2). A third-party scan of NVIDIA's FP8 files (`gdevenyi/ffn-neuron-audit`,
not of our pack, not reproduced by us) reports exactly-zero units — 0.30% of routed units overall, 3.61% in
layers.3 and 1.47% in layers.6 — so layers.3 is the first thing to look at.

This PR (Part A) adds `c3_pack_stats`, a CPU-only reader that counts: it runs no model, needs no GPU, reads
one `.c3q` file and changes nothing. Per Q4G32 tensor it counts the 16 code values, zero weights/groups/
rows/columns, scale-zero and non-finite-scale groups, the live-group level statistics (levels sum, few-level,
outlier, one-sided), the code entropy `h_code`, and the scale-distribution numbers (`log2s_min/max/std`,
`var_row`, `var_col`, `var_resid` — octaves squared, `h_scale`, `alloc_gain`). Output: one line per kind on
stdout (fields a kind did not count print "-", never a false 0) and, with `--tsv FILE`, a tab-separated
51-column table at the `tensor`, `kind` and `total` levels (the `expert`/`block_role`/`block` levels and the
five unit columns exist in the header and hold 0 — Part B's work, its own task after this merges). A merged
row's dtype is the tensors' dtype when they share one, else "mixed". Exit 0 done, 1 bad pack (one-line
reason on stderr), 2 bad arguments. One thread, `std::ifstream`, whole rows and groups, at most 4 MiB per
read; log2 and s² come from a one-time 65,536-entry scale-pattern table (the hot loop never calls log2).

Before: no way to see how a pack's quantization bits are spent. After: `c3_pack_stats <pack.c3q>
[--only SUBSTR] [--tsv FILE]` prints the counts; the coordinator runs it on the real pack on another machine
and the numbers land in `docs/CASCADE3.md` in Part B.

## Related discussion

Scope-approved ticket: Helix spec task `001128_cascade-3-pack` (this PR = Part A; Part B is a separate task).
Motivation on record: `docs/CASCADE3_QUANT_ROADMAP.md` ("What we measure first"), added by the owner on
2026-12-23 in PR #189. A third-party zero-unit scan (`gdevenyi/ffn-neuron-audit`) is cited as motivation
only; nothing from it is reproduced or claimed here. Size note: 1,775 changed lines (header 758, tool 174,
tests 814, CMake 29) — over the 600-line guideline on the ticket's own instruction to keep the hand-worked
tests whole ("do not split them off; say the number in the pull request").

## Scope and cleanroom

Single engine/area: the Cascade-3 quant module (`engine/src/cascade3/quant/`) plus its two CMakeLists
registrations. `c3_q4g32.hpp` and `c3_quantize.cpp` are untouched — the default path stays byte for byte the
same. Cleanroom: `python tools/check_no_ggml.py --sources` → **0 problems** on this branch (73 files carry
provenance wording). It prints one note about `terminal/tools/strata_tokenizer.py` being listed but gone in
the wording list — verified identical on a clean-main worktree (base `89d7f2462`), so pre-existing, left
alone. No `ggml`, `llama.cpp`, `MMQ`, copied codebooks or `MITNC-1.0` code; the module is written fresh
against the format constants and parsers this repository already ships. AI assistance (Helix coding agent)
wrote the change under review; every line was read and the checks below were run by the implementing agent.

## Approach

- `c3_pack_stats.hpp` (header-only, std-only, includes only `c3_q4g32.hpp`) holds all the logic. The
  counters are an accumulator (`begin(rows, cols)` → `add_rows()`/`add_groups()` → `finish(record)`): a read
  is at most 4 MiB while one tensor's data is up to 19,955,712 bytes, so the per-column tallies (zero_cols,
  the per-position sums of log2|s|), the per-row tallies, the scale-pattern counts and the min/max live
  across batches. A split test counts one 64×96 tensor in one piece and as 1+63, 7+57 and 56+8 and demands
  the same record in every field, Q4G32 and BF16 (it caught two inverted tallies during development).
- `c3_pack_stats.cpp` is arguments and printing only; `c3_pack_stats_test.cpp` carries the hand-worked
  tests: the single-group and hand-byte pins (tests 1-6), the scale-variance pack (test 7), the Gaussian
  distribution bands (test 8, seed 1: zero share 0.13217 in [0.125, 0.140], h_code 3.62441 in [3.60, 3.65],
  mean levels 11.6338 in [11.5, 11.9], log2s_std 0.260996 in [0.24, 0.30], c_n8 0 — bands not widened), and
  the tiny-pack walk (test 9: kind and total add up; two walks give byte-identical TSV text; a file cut
  short by one byte is refused with one line; a second pack stores its data in reverse order with 48-byte
  gaps between tensors and gives byte-identical records, so a position worked out from the neighbour would
  give wrong counts; a 24-byte file claiming 4,294,967,295 tensors is refused before anything is allocated).
  The CLI subtests (exit codes 0/1/2, one-line stderr reasons, `--only` filtering, an unwritable `--tsv`
  exiting 1) run when the test is given the built tool as argv[1] — the standalone quant build does; the
  engine build registers the test without the tool.
- Decisions worth review: every position comes from the entry's `data_offset`; entry bounds are
  `data_offset <= size && data_bytes <= size - data_offset` (never the sum — it can overflow); the decode is
  `q = (nibble ^ 8) - 8`, so `0x8` is -8 (the `c3_q4g32.hpp:20` comment says `0x0`; the decode wins and the
  comment is left alone); a scale-0 group's nibbles still count by their decoded value; a non-finite scale
  counts in the code counts and `badscale_groups` and nowhere else; every dtype-2 entry gets the full
  counters (confirmed with the reviewer); BF16 shared tensors also count `zero_weights` (reviewer change 5);
  with no live groups every scale number is 0; the three variances are octaves squared and the stdout
  heading says so.

## Validation

Machine for everything below: Helix sandbox, Linux x86_64 (i5-13500-class CPU), no GPU used (CPU-only tool;
CUDA targets untouched). Base: branch cut from fork `main` `89d7f2462` (still origin/main at push time; no
rebase needed — `git merge-base --is-ancestor origin/main HEAD` holds).

**Passed:**
- `python tools/check_no_ggml.py --sources` → **0 problems**
- `cmake -S engine/src/cascade3/quant -B .scratch/build-c3-quant` (Ninja from `.venv/bin`) + build +
  `ctest --test-dir .scratch/build-c3-quant --output-on-failure` → **ctest 7/7** (including
  `c3_pack_stats_test` with the CLI subtests), compile clean under `-Wall -Wextra`
- `cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON` + build + `ctest
  --test-dir .scratch/build-c3 --output-on-failure` → **ctest 21/21**, compile clean under `-Wall -Wextra`
- `c3_pack_stats_test` itself: **128 checks, 0 failures**
- `python tools/check --only ... docs` → **docs 7/7 passed**
- Timing (reviewer change 8): `g++ -O2 -std=c++20` bench, same box — 20,000 rows × 2,688 cols made up in
  memory (1.68M groups, 53.76M weights) counted in **0.173 s** warm / **0.171 s** first run (the 65,536-entry
  scale table costs ~2 ms). Projected whole pack (458,981,376 groups): **~47 s** of counting.

**Failed:**
- none observed in the touched code; see the pre-existing red under cmake-cpu below.

**Not run:**
- **The real pack** (`cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes, SHA-256
  `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`): not downloaded and not measured here —
  the coordinator runs the finished tool on another machine and adds the numbers (Part B takes them into
  `docs/CASCADE3.md`). The ~47 s projection above is a synthetic-tensor projection, not a measurement of the
  real pack.
- `tools/check --only cmake-cpu`: **red on clean main too** — `arch_defaults_test` (engine/src/core) fails
  its two `getenv("STRATA_PF_FUSED") == nullptr` assertions in this sandbox; verified identical with a
  worktree build of main `89d7f2462` (2 FAILED both on the branch and on main). Named per the ticket and
  left. cmake-cpu also needs cmake/ninja on PATH (this sandbox carries them only in `.venv/bin`).
- Any GPU / the RTX 4000 SFF Ada / the RTX 5060 Ti / the MacBook: not needed — no GPU code changed.
- Metal build (`-DSTRATA_CASCADE3_METAL=ON`): not run in this sandbox (no macOS); the reviewer's Mac build
  covers it — no Metal file is touched and no Metal file includes the new header.
- KL and top-1 quality runs: n/a — no weight change, nothing to compare (compile vs run kept separate above).

## Quality and parity

n/a — a statistics reader changes no model math, no kernel and no pack; there is no numerical behaviour to
compare.

## Limits

- Part A only: the TSV's `expert`, `block_role` and `block` levels, the unit counters (`units`, `zero_units`,
  `dead_units`, `weak_units`, `unpaired`), the router lines and the free-bytes estimate are Part B (a
  separate task, started after this merges). Part A's record and TSV already reserve those columns (0).
- Statistics for dtypes 3-5, a BF16-source mode, a trial quantization, routing counts and threads are out of
  scope (ticket "Not in scope").
- The real-pack numbers (including the expected whole-pack arithmetic: per kind 2,944 tensors,
  14,687,404,032 weights, 458,981,376 groups, 8,261,664,768 bytes; `c_n8` 0; `badscale_groups` 0) arrive
  with the coordinator's runs, not with this PR.
