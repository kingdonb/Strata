# Design: Add c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)

## Overview

Three new files under `engine/src/cascade3/quant/` plus two CMakeLists edits. No existing file is touched.
All logic lives in a header-only module so the unit tests drive it in-process (no tool spawn needed, except
nothing — test 9 also walks a file in-process). Names and numbers below were read at fork/main `89d7f2462`.

```
c3_pack_stats.hpp        all logic: decode, counters, records, merge, TSV rendering, file walk
c3_pack_stats.cpp        main(): argv parsing, calling the walk, stdout lines, writing --tsv
c3_pack_stats_test.cpp   tests 1-9, in the c3_qg64a_test.cpp style (check/check_eq + SplitMix64)
quant/CMakeLists.txt     + test target (as c3_qg64a_test, lines 58-63) + tool target (as c3_quantize, 65-67)
engine/src/cascade3/CMakeLists.txt   + test target (as c3_qg64a_test, lines 128-132) + add_test (~line 288)
```

## The container and the decode (facts read from `c3_q4g32.hpp`)

- File: 24-byte header (`'C','3','Q','4'`, version 1, n_tensors, group_size 32, 8 reserved zero bytes), then
  n_tensors × 160-byte entries, then tensor data back to back. Entry: `name char[128]` (NUL-terminated),
  `rows u32`, `cols u32`, `data_offset u64`, `data_bytes u64`, `dtype u8`, 7 zero pad bytes. All little-endian.
- dtypes: 0 = FP32, 1 = BF16, 2 = Q4G32, 3 = Q8G32, 4 = Q3G64A, 5 = Q2G64A.
- Q4G32 row: cols/32 groups × 18 bytes; group = 2-byte FP16 scale (LE) + 16 bytes of nibbles (lo = even
  column, hi = odd column). Parse with `c3_q4g32_pack_header_parse` / `c3_q4g32_pack_entry_parse_expert`
  (knows dtypes 0-5; strict on data_bytes = dtype footprint, pad, NUL, overflow).
- Decode: `s = c3_fp16_unpack(scale_bits)`; `q = (nibble ^ 8) - 8` in [-8, 7]; weight `= q * s`.
  **Nibble `0x8` decodes to -8, `0x0` to 0.** The comment at `c3_q4g32.hpp:20` mis-states the stored value of
  -8; the decode is authoritative and the comment stays as it is.
- BF16 decode: 16 bits into the top half of a uint32, zeros below, memcpy to float.
- The writer aligns tensors to 16 bytes and an open branch pads between experts; `data_bytes` stays exact.
  **Every data position comes from the entry's `data_offset`** — never derived from a neighbour's end.

## Architecture

### `c3_pack_stats.hpp` (header-only, std-only, includes only `c3_q4g32.hpp`)

```cpp
namespace strata::cascade3::quant {

struct C3PackStatsRecord {          // one per tensor; merged copies aggregate
    std::string name, kind;         // kind per the rules below
    uint8_t dtype = 0;
    uint64_t rows = 0, cols = 0, weights = 0, groups = 0, bytes = 0;
    uint64_t code[16] = {};         // c_n8 .. c_0 .. c_p7 (index = q + 8)
    uint64_t zero_weights = 0, zero_groups = 0, scale0_groups = 0, badscale_groups = 0;
    uint64_t live_groups = 0, levels_sum = 0, few_level_groups = 0;
    uint64_t outlier_groups = 0, one_sided_groups = 0;
    uint64_t zero_rows = 0, zero_cols = 0;
    double h_code = 0, log2s_min = 0, log2s_max = 0, log2s_std = 0;
    double var_row = 0, var_col = 0, var_resid = 0, h_scale = 0, alloc_gain = 0;
    // Part B reserves these; Part A always writes 0:
    uint64_t units = 0, zero_units = 0, dead_units = 0, weak_units = 0, unpaired = 0;
};

struct C3PackStatsOptions { std::string only; };   // --only substring ("" keeps all)

// Pure counting over in-memory tensor data (tests 1-8 use these directly):
void c3_pack_stats_count_q4g32(const uint8_t* data, uint64_t rows, uint64_t cols,
                               C3PackStatsRecord& r);
void c3_pack_stats_count_bf16(const uint8_t* data, uint64_t rows, uint64_t cols,
                              C3PackStatsRecord& r);   // zero_rows/zero_cols only
C3PackStatsRecord c3_pack_stats_merge(const std::vector<const C3PackStatsRecord*>& rs,
                                      std::string level, std::string name);
std::string c3_pack_stats_tsv(const std::vector<C3PackStatsRecord>& tensor_records); // header + rows

// One walk over a .c3q file (test 9 uses this; c3_pack_stats.cpp's main calls it once):
// parses header + table, bounds-checks every entry, counts kept entries, returns the
// tensor-level records in file order. Returns false + one-line reason for a bad pack.
bool c3_pack_stats_read_pack(const std::string& path, const C3PackStatsOptions& opt,
                             std::vector<C3PackStatsRecord>& out, std::string& err);
}
```

Reading (`c3_pack_stats_read_pack`): one thread, one `std::ifstream`. Open binary; read the 24-byte header;
read the table `n_tensors × 160` bytes in reads of at most 4 MiB (the real pack's table is 6,243 × 160 =
998,880 B, one read); parse every entry with `c3_q4g32_pack_entry_parse_expert`; bounds-check **every** entry
(`data_offset <= size && data_bytes <= size - data_offset` — two comparisons, no addition) before any
counting, so a truncated file fails with exit 1 even where `--only` would have skipped the bad entry. Then,
for each kept entry in file order: `seekg(data_offset)` and read whole rows — a batch of `k` whole rows where
`k × row_bytes <= 4 MiB` (row_bytes = cols/32 × 18 for Q4G32; rows × cols × 2 for BF16; a batch is never a
partial row; real rows are 1,044-7,424 B). Filtered-out entries are never read. `--only` is a plain
`name.find(substr) != npos` on the entry name.

### `c3_pack_stats.cpp`

`main()` only: parse argv (exactly one positional pack path; `--only SUBSTR`; `--tsv FILE`; anything else →
usage line to stderr, exit 2). Call `c3_pack_stats_read_pack` (false → `c3_pack_stats: error: <reason>` on
one stderr line, exit 1). Print the per-kind stdout lines from the records. If `--tsv` was given, write the
TSV text (from the header function) to the file. Exit 0.

## Counter formulas (pinned; every expected test value re-derived by hand)

Per Q4G32 tensor, group by group: `s = c3_fp16_unpack(bits)`, `q = (nibble ^ 8) - 8`, `w = q * s`.

| Counter | Formula |
| --- | --- |
| `code[16]` | one increment per nibble, index `q + 8` (covers q = -8..7). Bad-scale groups count here too. |
| `zero_weights` | weights with `q == 0 \|\| s == 0` (the decoded value; a scale-0 group's nibbles still count by decode) |
| `zero_groups` | all 32 weights decode to zero |
| `scale0_groups` | `s == 0.0f` (either sign of zero) |
| `badscale_groups` | `!std::isfinite(s)` (inf/NaN); also counts in `code[]`, nowhere else; weights not zero |
| `live_groups` | `s` finite, `s != 0`, and not a zero group |
| `levels_sum` | per live group: the number of **distinct** code values in the group; summed over live groups |
| `few_level_groups` | live groups with ≤ 8 distinct code values |
| `outlier_groups` | live groups where, sorting \|q\| descending, the **second** value is ≤ 3 |
| `one_sided_groups` | live groups where all non-zero codes have one sign |
| `zero_rows` | rows whose every weight decodes to zero |
| `zero_cols` | columns whose every weight decodes to zero |
| `h_code` | Shannon entropy, bits, of the tensor's 16 `code[]` counts (all groups); 0 when weights = 0 |
| `log2s_min/max` | min/max of `l = log2(\|s\|)` over live groups (double; `-inf` scale impossible — s ≠ 0 here) |
| `log2s_std` | population std of `l` over live groups: `sqrt(mean(l^2) - mean(l)^2)` |
| `var_row` | rows' mean `l` (row mean = Σl/live_r), each row weighted by `live_r/live_total`: Σ_r w_r·(mean_r - mean_all)² |
| `var_col` | the same over group positions along the row (col mean weighted by `live_c/live_total`) |
| `var_resid` | `max(0, total_var - var_row - var_col)` where total_var = population var of all live `l` |
| `h_scale` | entropy, bits, of the raw 16-bit scale patterns over live groups (65,536-entry table) |
| `alloc_gain` | `0.5 * log2(mean(s*s)) - mean(l)` over live groups |

**The three variances are in octaves squared, not octaves** — the stdout heading and the docs say so.
All entropy/variance math in double. With no live groups, every scale-derived number is 0 (and every % is 0).

Hand re-derivations that pin the formulas (all confirmed against the ticket):

- Test 1 `[3.5, -0.5, -3.5, 3.5, 0×28]`: scale = 3.5/7 = 0.5 → codes {+7×2, -1×1, -7×1, 0×28}; `h_code` =
  -(2/32)·log2(2/32) - 2·(1/32)·log2(1/32) - (28/32)·log2(28/32) = 0.25 + 0.3125 + 0.168564 = **0.731064**;
  `levels_sum` = 4 distinct; outlier: sorted |q| = 7,7,7,7,0.. → second 7 > 3 → 0; one_sided 0 (both signs);
  `log2s_min = log2s_max = log2(0.5) = -1`.
- Test 4 scale `0x0000`, bytes `0x11` (nibbles all +1): `c_p1` 32, zero_weights 32 (decode q·0 = 0),
  scale0_groups 1, zero_groups 1, live 0. Proves "go by the decoded value".
- Test 5 scale `0x3C00` (1.0), bytes `0x88`: all nibbles `0x8` → q = -8, `c_n8` 32, zero_weights 0, live 1,
  levels_sum 1, outlier 0 (second |q| = 8 > 3). Proves the nibble trap.
- Test 6 scale `0x7C00` (+inf), bytes `0x11`: `c_p1` 32, badscale_groups 1, live 0, zero_weights 0.
- Test 7 (rows × 64 cols, groups `[7s, 0×31]`, s = 1,2 / 4,8): l = {0,1,2,3}; row means 0.5/2.5 (equal live
  weights) → `var_row` = ((0.5-1.5)² + (2.5-1.5)²)/2 = **1.0**; col means 1/2 → `var_col` = **0.25**; total
  var = 1.25 → `var_resid` = **0**; `log2s_std` = sqrt(1.25) = **1.118034**; `h_scale` = log2(4 distinct
  patterns × 1 each) = **2.0**; `alloc_gain` = 0.5·log2(21.25) - 1.5 = 0.5·4.4093877 - 1.5 = **0.704695**.

## Kinds and records

```
kind(name):
  name contains ".shared_experts."                         -> moe_shared
  name contains ".experts."  and ends ".up_proj.weight"    -> moe_expert_up
  name contains ".experts."  and ends ".down_proj.weight"  -> moe_expert_down
  name contains "e_score_correction"                       -> router_bias
  else                                                     -> other
```

Check `.shared_experts.` first (shared names contain `.experts.` too). Real names: routed
`backbone.layers.<B>.mixer.experts.<E>.{up,down}_proj.weight`; shared
`backbone.layers.<B>.mixer.shared_experts.{up,down}_proj.weight`; bias
`backbone.layers.<B>.mixer.gate.e_score_correction_bias`.

Per-entry reading (Part A):

| Entry | Counters kept |
| --- | --- |
| dtype 2 (any name; the shipped pack's dtype-2 entries are all routed experts) | all counters |
| dtype 1 + `.shared_experts.` | `zero_rows`, `zero_cols` (BF16 value `== 0.0f`, +0 and -0 both zero) |
| dtype 0 + `e_score_correction` | none (Part B adds the router line); weights = rows × cols |
| everything else (incl. dtype 3/4/5 shared) | none; a dtype 3/4/5 shared entry gets one stdout line saying it has no unit counters |

Tensor-record TSV rows show the entry's table `rows`/`cols`/`weights` for every level-tensor row (table
facts); decoded counters are 0 where the table row above says none.

## Merge rules (kind and total levels)

A merged record (kind row, total row) over records R:

- `tensors` = |R|; `rows = cols = 0`; whole-number counters (weights, groups, bytes, code[16], zero_weights,
  zero_groups, scale0_groups, badscale_groups, live_groups, levels_sum, few_level_groups, outlier_groups,
  one_sided_groups, zero_rows, zero_cols, units, zero_units, dead_units, weak_units, unpaired) = Σ.
- `h_code` recomputed from the summed `code[16]`.
- `log2s_min`/`log2s_max` = min/max over records with live groups > 0 (0 if none).
- `log2s_std`, `var_row`, `var_col`, `var_resid`, `h_scale`, `alloc_gain` = means weighted by each record's
  `live_groups` (0 if no live groups anywhere).
- Total level = merge over all kinds. Kind level = merge over that kind's tensor records.

## TSV and stdout

TSV header row = the exact column list in `requirements.md` (44 columns), tab-separated. Level order
`tensor, expert, block_role, block, kind, total` with file order inside a level; Part A emits only
`tensor`, `kind`, `total` (a `level` column value: `tensor` / `kind` / `total`; `name` = the tensor name /
the kind name / `total`). Whole-number columns print as integers; `h_code log2s_min log2s_max log2s_std
var_row var_col var_resid h_scale alloc_gain` print `%.6f` always (even when integral: `-1.000000`).

stdout: for each kind present (any order; implementation: first-seen file order), one line with: name,
tensors, weights, bits per weight (Σbytes/Σweights × 8), zero-weight %, zero-group %, `h_code`, `4 - h_code`,
mean levels per live group, few-level %, outlier %, `h_scale`, `(16 - h_scale) / 32`, `alloc_gain`,
`var_resid` (labelled "octaves^2"), zero rows, zero columns. Percentages and means print 0 where the
denominator is 0. Plus the per-entry "no unit counters" lines for dtype 3/4/5 shared entries.

## CLI, exit codes, failures

- `c3_pack_stats <pack.c3q> [--only SUBSTR] [--tsv FILE]` — bad args (no/extra positional, unknown flag,
  missing value): usage line on stderr, exit 2.
- Bad pack (parse failure, bounds failure): `c3_pack_stats: error: <reason>` on one stderr line, exit 1.
  Reasons come from the parser's own `err` strings or the bounds check.
- Success: exit 0, stdout lines, optional TSV file.

## Test plan (tests 1-9; every value hand-derived above)

Rows packed with `c3_q4g32_pack_row` unless the test says "hand bytes". Test style and RNG
(SplitMix64 + Box-Muller) copied from `c3_q4g32_test.cpp`; pack assembly from `c3_q4g32_expert_test.cpp`
(`c3_q4g32_pack_header_append` + `c3_q4g32_pack_entry_append`, data at 24 + n×160, no padding).

1. One group `[3.5, -0.5, -3.5, 3.5, 0×28]` → `c_p7` 2, `c_n1` 1, `c_n7` 1, `c_0` 28, zero_weights 28,
   live_groups 1, levels_sum 4, few_level_groups 1, outlier_groups 0, one_sided_groups 0, zero_cols 28,
   `h_code` 0.731064 (±1e-6), `log2s_min` = `log2s_max` = -1.
2. One row of 64 zeros → `c_0` 64, zero_groups 2, scale0_groups 2, live_groups 0, zero_rows 1, zero_cols 64,
   every scale number 0.
3. One group `[7, 1×31]` → outlier_groups 1, levels_sum 2, few_level_groups 1, one_sided_groups 1.
4. Hand bytes, scale `0x0000`, 16 bytes `0x11` → `c_p1` 32, zero_weights 32, scale0_groups 1, zero_groups 1,
   live_groups 0.
5. Hand bytes, scale `0x3C00`, 16 bytes `0x88` → `c_n8` 32, zero_weights 0, live_groups 1, levels_sum 1,
   outlier_groups 0.
6. Hand bytes, scale `0x7C00`, 16 bytes `0x11` → `c_p1` 32, badscale_groups 1, live_groups 0, zero_weights 0.
7. 2 rows × 64 cols, groups `[7s, 0×31]`, s = 1,2 / 4,8 → `var_row` 1.0, `var_col` 0.25, `var_resid` 0,
   `log2s_std` 1.118034, `h_scale` 2.0, `alloc_gain` 0.704695, each ±1e-6.
8. 4,096 Gaussian groups (SplitMix64 + Box-Muller), 128 rows × 1,024 cols → zero share in [0.125, 0.140],
   `h_code` in [3.60, 3.65], mean levels in [11.5, 11.9], `log2s_std` in [0.24, 0.30], `c_n8` 0. A failing
   band is reported, never widened.
9. A tiny pack built as `c3_q4g32_expert_test.cpp` builds one, written under
   `std::filesystem::temp_directory_path()`: one bias entry (`backbone.layers.1.mixer.gate.e_score_correction_bias`,
   dtype 0, 128×1), one routed pair (`backbone.layers.1.mixer.experts.0.{up,down}_proj.weight`, dtype 2),
   one BF16 shared pair (`backbone.layers.1.mixer.shared_experts.{up,down}_proj.weight`, dtype 1). Asserts:
   `kind` rows and the `total` row add up (weights, bytes); two walks give byte-identical TSV text; the file
   cut short by one byte fails with the bad-pack error.

Each test fails without the change (the files do not exist yet). Test 8's bands come from the roadmap's
bell-shaped yardstick (zero share ~13.2%, `h_code` ~3.62 — `docs/CASCADE3_QUANT_ROADMAP.md`, "What we measure
first"); if a band fails on the real distribution of the deterministic RNG stream, report it — do not widen.

## Validation plan (sandbox; no model download, no GPU)

1. `python3 tools/check_no_ggml.py --sources` → 0 problems.
2. Standalone: `.venv/bin/cmake -S engine/src/cascade3/quant -B .scratch/build-c3-quant -G Ninja` +
   build + `.venv/bin/ctest --test-dir .scratch/build-c3-quant --output-on-failure` → all tests pass,
   including the new `c3_pack_stats_test` (compile clean under `-Wall -Wextra`).
3. Engine: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON` + build +
   ctest → `c3_pack_stats_test` green there too (and no other test regressed).
4. `python3 tools/check --only cmake-cpu,docs` (settings-register red on clean main → name it in the PR).
5. `git diff --stat` review: only the five files. Skip `tools/check --only py-tests` and the full check
   (fork policy: the Python suite is slow and hang-prone here; no Python file changes).
6. Docker CUDA compile: **not needed** — no `.cu`/`.cuh` includes `c3_pack_stats.hpp`; the CUDA targets and
   `c3_q4g32.*` are untouched. Listed under "Not run" with that reason.
7. No GPU parity run (no kernel or decode-path change). The real pack is measured by the coordinator on
   another machine; under "Not run": the real pack, any GPU, the RTX 5060 Ti, the MacBook, Metal, KL/top-1
   (no weight changes, so there is nothing to compare).

Size guard: if `git diff --stat` grows past 600 changed lines, stop, push what is green, and say in the task
what a follow-up ticket should hold (most likely: split tests 8-9 into a follow-up).

## Implementation notes (written during the build, 2026-12-24)

- The accumulator caught two of its own bugs in the split test before any pack test ran: the non-zero
  tallies were decremented from `rows` (so a zero column tested as "all non-zero"); switched to increment
  semantics (tally non-zero weights; a zero row/column is a zero tally at the end). The same split test is
  the regression net for any future change to the column/row state.
- `h_scale` must use the 65,536-entry pattern table, not the 16-slot code-entropy helper — the first draft
  reused it and returned 0 for every tensor (the patterns sit far beyond index 16). One entropy helper now
  takes (counts, length, total); the code entropy calls it with 16, `h_scale` with 65,536.
- The container's entry parser reads a FILE-shaped buffer (its own 24-byte header first, then the table at
  +24). A chunk of bare entries therefore fails: every table chunk re-carries the 24 header bytes and the
  parser is called on the chunk. Caught by test 9 as `dtype 49` ('1' read out of the next entry's name).
- `std::ifstream` batching: whole-row reads when `row_bytes <= 4 MiB` (every real tensor), whole-group
  slices otherwise; the accumulator fires row ends on group counts, so both paths agree bit for bit.
- Merge min/max need explicit first-seen flags: log2 scales can legitimately be exactly 0 (s = 1) and all
  negative (scales below 1), so "value != 0" is not a "has value" test.
- Sandbox quirks: cmake/ninja live only in `.venv/bin` (not on PATH) — pass
  `-DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja` or put `.venv/bin` on PATH for `tools/check --only cmake-cpu`.
- Pre-existing reds on clean main `89d7f2462` in this sandbox (verified with a worktree build, not guessed):
  `arch_defaults_test` fails its two `getenv("STRATA_PF_FUSED") == nullptr` assertions in the cpu-check
  preset (engine/src/core, no connection to Cascade-3), and `check_no_ggml.py --sources` prints one note
  about `terminal/tools/strata_tokenizer.py` being listed but gone (0 problems either way).
- Bench (reviewer change 8, `g++ -O2 -std=c++20` on the sandbox): 20,000 rows × 2,688 cols in memory
  (1.68M groups, 53.76M weights): 0.173 s warm, 0.171 s first (scale table ~2 ms). Whole pack (458,981,376
  groups) projects to ~47 s of counting. Packed 28.8 MiB in 1.41 s (the packing is not this tool's work).
- Final size: 1,775 changed lines (header 758, tool 174, test 814, CMake 29) — over the 600 guideline with
  the reviewer's blessing ("keep the tests and say the number"); stated in the PR body.

## Learnings for future agents

- The quant/ directory builds standalone: `cmake -S engine/src/cascade3/quant` needs no GPU, no downloads;
  tests register in both `quant/CMakeLists.txt` (standalone) and `engine/src/cascade3/CMakeLists.txt`
  (so Fork check's ctest runs them). Copy the `c3_qg64a_test` registration block verbatim.
- Test style lives in `c3_qg64a_test.cpp` / `c3_q4g32_test.cpp`: plain `check()`/`check_eq()` + a `main()`
  that returns `failures == 0 ? 0 : 1`; deterministic SplitMix64, never `<random>`.
- The pack format's strictness is a feature: the parser already rejects wrong footprints, so the tool only
  adds the file-bounds check (`data_offset <= size && data_bytes <= size - data_offset`, no addition).
- Tensor naming: `backbone.layers.<B>.mixer.experts.<E>.{up,down}_proj.weight`,
  `.mixer.shared_experts.{up,down}_proj.weight`, `.mixer.gate.e_score_correction_bias` (flat, FP32).
  Dims: hidden 2688, routed intermediate 1856, shared intermediate 3712, 128 experts, top-6
  (`moe/c3_moe_ref.hpp` `C3MoeDims`).
- Real-pack arithmetic to check measurements against (all consistent): per routed tensor up = 1856×2688 =
  4,989,696 weights, 155,904 groups, 2,806,272 B; down the same transposed; per expert 5,612,544 B. Whole
  pack: 2,944 up + 2,944 down, each kind 14,687,404,032 weights / 458,981,376 groups / 8,261,664,768 B;
  moe_shared 46 tensors, 458,981,376 weights, 917,962,752 B (BF16, 2 B/weight).
- `c3_quantize` stores exact entries flat (rows = numel, cols = 1) — the router bias is 128×1 dtype 0.
- The nibble trap: `0x8` = -8, `0x0` = 0; the comment at `c3_q4g32.hpp:20` is wrong and must stay untouched.
- Shell discipline: `/bin/sh` has no bashisms; wrap GPU/test binaries in `timeout`; scratch under `.scratch/`.
