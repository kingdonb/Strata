# Requirements: Add c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)

## Background

The shipped Cascade-3 pack (`cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes) stores the 2,944 routed
experts as Q4G32: 4-bit codes in groups of 32, one FP16 scale per group, 4.5 bits per weight, 15.39 GiB of
19.51 GiB (`docs/CASCADE3.md`, "Live Q4G32 benchmarks on chudmax"). Nobody knows how those bits are used, or
whether any unit or expert is dead. The owner put quantization research on the roadmap on 2026-12-23
(`docs/CASCADE3_QUANT_ROADMAP.md`, PR #189), and that roadmap names `c3_pack_stats` as the tool to write:
"For each tensor, expert and block of a pack it counts how the 16 codes are used, how the scales vary, and
which units are dead."

This task is **Part A only**: the pack reader, the counters, and the `tensor`, `kind` and `total` TSV levels.
Part B (expert/block levels, unit counters, router lines, free-bytes estimate, the `docs/CASCADE3.md` section)
is a separate task that starts after Part A is merged.

The tool runs no model, needs no GPU, reads one `.c3q` file, changes no pack. The coordinator runs the
finished tool on the real pack on another machine; **no model file is downloaded in the sandbox**.

## User stories

1. As a quantization researcher, I run `c3_pack_stats <pack.c3q> [--only SUBSTR] [--tsv FILE]` on a pack and
   get, per tensor and per kind, how the 16 Q4G32 codes are used, how the FP16 scales are distributed, and
   how many rows/columns/groups decode to zero — so I can judge whether a better code, a zero-skipping layout
   or a table format is worth building.
2. As a researcher, I can filter to one block with `--only .layers.3.` and get exact whole-number counts
   (weights, groups, bytes) that add up across levels, so my measurements can be checked against arithmetic.
3. As a researcher, I can write the per-record table to a TSV file (`--tsv FILE`) and analyze it with any
   spreadsheet or script, while stdout stays human-readable (one line per kind).
4. As the tool's author, I get exit 0 on success, exit 1 with a one-line reason on stderr for a bad pack, and
   exit 2 for bad arguments, so scripts can tell the failures apart.
5. As a future ticket author (Part B), I inherit a record type that already reserves the five unit columns
   (`units`, `zero_units`, `dead_units`, `weak_units`, `unpaired`) and a full TSV header, so Part B adds
   levels and logic without reworking Part A's format.

## Functional requirements

Files and names at fork/main `89d7f2462`. All paths under `engine/src/cascade3/`.

1. New files in `quant/`: `c3_pack_stats.hpp` (header-only, std-only, includes only `c3_q4g32.hpp`; all the
   logic), `c3_pack_stats.cpp` (arguments and printing only), `c3_pack_stats_test.cpp` (tests 1-9 below).
2. Build registration: in `quant/CMakeLists.txt` add the test target exactly as `c3_qg64a_test` is added
   (lines 58-63) and the tool exactly as `c3_quantize` is (lines 65-67). In `engine/src/cascade3/CMakeLists.txt`
   register the test target as `c3_qg64a_test` is (now lines 128-132) and add `add_test(NAME c3_pack_stats_test
   COMMAND c3_pack_stats_test)` beside the other `add_test` lines (now line ~288). The tool is NOT registered
   in the engine CMakeLists (nothing there runs it).
3. CLI: `c3_pack_stats <pack.c3q> [--only SUBSTR] [--tsv FILE]`. Exit 0 when done; exit 1 on a bad pack with a
   one-line reason on stderr; exit 2 on bad arguments. One thread, `std::ifstream`, whole rows, at most 4 MiB
   per read.
4. Parsing with `c3_q4g32_pack_header_parse` and `c3_q4g32_pack_entry_parse_expert`. Every entry is checked to
   lie inside the file: `data_offset <= size && data_bytes <= size - data_offset` (never add the two numbers —
   the sum can overflow). `--only` keeps the entries whose name contains SUBSTR (plain substring).
5. What is read, per entry:
   - dtype 2 (Q4G32): every counter of the counter table (below).
   - dtype 1 (BF16) with `.shared_experts.` in the name: `zero_rows`, `zero_cols` (decoded BF16 value zero).
   - dtype 0 (FP32) with `e_score_correction` in the name: recognized as `router_bias`; its router line is
     Part B (step 12), not Part A.
   - Every other entry: name, dtype and bytes only. For a shared expert among these (dtype 3, 4 or 5), print
     one stdout line that says it has no unit counters.
6. Decode rules (the three traps):
   - A group with stored scale 0 can hold non-zero nibbles; go by the decoded value (`q * s`).
   - Nibble `0x8` is -8: `q = (nibble ^ 8) - 8`. The comment at `c3_q4g32.hpp:20` says `0x0`; follow the
     decode and **leave the comment alone** (`c3_q4g32.hpp` is not touched).
   - Take every data position from the entry's `data_offset`; never compute one from a neighbour (an open
     branch adds alignment padding between experts).
   - BF16: put the 16 bits in the top half of a 32-bit float, zeros below.
   - Q4G32: `s` is `c3_fp16_unpack` of the group's FP16 bits, `q = (nibble ^ 8) - 8`, weight `= q * s`.
     "Decodes to zero" when `q == 0` or `s == 0`. A group whose `s` is not finite counts in the code counts
     and in `badscale_groups` and nowhere else; its weights count as not zero.
7. Counters per Q4G32 tensor (exact formulas in `design.md`): `c_n8 .. c_n1, c_0, c_p1 .. c_p7`,
   `zero_weights`, `zero_groups`, `scale0_groups`, `badscale_groups`, `zero_rows`, `zero_cols`, `live_groups`,
   `levels_sum`, `few_level_groups`, `outlier_groups`, `one_sided_groups`, `h_code`, `log2s_min`, `log2s_max`,
   `log2s_std`, `var_row`, `var_col`, `var_resid`, `h_scale`, `alloc_gain`.
8. Kinds by name: `.experts.` without `.shared_experts.` → `moe_expert_up` / `moe_expert_down` by the ending
   (`.up_proj.weight` / `.down_proj.weight`); `.shared_experts.` → `moe_shared`; `e_score_correction` →
   `router_bias`; else `other`.
9. TSV (`--tsv FILE`): one header row, one row per record, tabs, levels in this order (file order inside a
   level): `tensor`, `expert`, `block_role`, `block`, `kind`, `total`. Part A emits `tensor`, `kind`, `total`
   rows only. Columns exactly:
   `level name kind dtype tensors rows cols weights groups bytes c_n8 c_n7 c_n6 c_n5 c_n4 c_n3 c_n2 c_n1 c_0 c_p1 c_p2 c_p3 c_p4 c_p5 c_p6 c_p7 zero_weights zero_groups scale0_groups badscale_groups live_groups levels_sum few_level_groups outlier_groups one_sided_groups zero_rows zero_cols h_code log2s_min log2s_max log2s_std var_row var_col var_resid h_scale alloc_gain units zero_units dead_units weak_units unpaired`
   Whole numbers exact, others `%.6f`; `rows` and `cols` are 0 on merged records; the five unit columns hold
   0 in Part A. Merged (kind/total) records add whole-number counters, take `h_code` from the summed code
   counts, take `log2s_min`/`log2s_max` as min/max, and take the other scale numbers as means weighted by
   live groups. BF16 tensors have 0 in the code and scale columns.
10. stdout: one line per kind — weights, bits per weight, zero-weight %, zero-group %, `h_code`, `4 - h_code`,
    mean levels per live group, few-level %, outlier %, `h_scale`, `(16 - h_scale) / 32`, `alloc_gain`,
    `var_resid`, zero rows, zero columns.
11. The three scale variances are in **octaves squared**, not octaves — the printed heading and (Part B) the
    docs say so.

## Acceptance criteria (Done when)

- Both builds pass ctest and are clean under `-Wall -Wextra`:
  `cmake -S engine/src/cascade3/quant -B .scratch/build-quant && ctest ...` and
  `cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON && ctest ...`.
- `git diff --stat` shows only the files of requirements 1-2 (three new files, two CMakeLists edits).
- `python3 tools/check_no_ggml.py --sources` passes, and so does `python3 tools/check --only cmake-cpu,docs`.
  If its settings-register check is red on a clean main too, name that in the PR and leave it.
- Tests 1-9 (in `tasks.md`) all pass; each expected value was worked out by hand in the ticket and re-derived
  in `design.md`. Tests fail without the change (the files do not exist today).
- `c3_quantize.cpp` and `c3_q4g32.hpp` are untouched (the default path stays byte for byte the same).
- `terminal/data/settings-register.json` is NOT regenerated.
- The PR body draft (`pr-body-draft.md` in this folder) follows `.github/pull_request_template.md` in order and
  lists "the real pack" under "Not run".

## Out of scope

- Part B: the `expert`, `block_role`, `block` levels; unit counters (steps 11); router lines (step 12); the
  free-bytes estimate and its cost line (step 13); the "Pack statistics" section in `docs/CASCADE3.md`.
- A mode that reads the BF16 source, a trial quantization, routing counts, threads, statistics for dtypes 3-5,
  any new format, any change to a pack or to `c3_quantize`.
- Downloading or measuring the real pack (the coordinator does that on another machine).

## Open Questions

1. Step 5 says "dtype 2 (Q4G32), routed or shared: every counter below" while step 7 says "Counters per Q4G32
   tensor" unconditionally. We read step 7 as the rule: **every** dtype-2 entry gets the full counters (a
   dtype-2 tensor matching no known name pattern gets kind `other` with full counters). The shipped pack has
   no such tensor, so this only shows on synthetic packs. Shout if the literal step-5 reading (count only
   routed/shared names) is wanted instead.
2. Step 5 lists `zero_rows`/`zero_cols` for BF16 shared tensors but not `zero_weights`; we follow it literally
   (BF16 shared records have `zero_weights` 0 in the TSV and 0.0% on the stdout line). Confirm that is wanted
   — counting BF16 zero weights would be a one-line change.
3. For non-counted entries ("name, dtype and bytes only"), the TSV row still shows the entry's table `rows`,
   `cols` and `weights = rows x cols` (table facts, not decoded stats); all counter columns are 0. Confirm, or
   ask for zeros in `rows`/`cols`/`weights` too.
4. The exit-1 one-line reason format: we propose `c3_pack_stats: error: <reason>` on stderr (one line). Any
    wording preference?
