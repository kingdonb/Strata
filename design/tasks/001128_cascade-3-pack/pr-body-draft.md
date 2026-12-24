# PR body draft (coordinator opens the PR; the implementing agent fills the counts before hand-off)

Title: `[Engine] Cascade-3: c3_pack_stats, a CPU-only statistics tool for .c3q packs (Part A)`

Fill every count marked `<FILL>` from the actual run before the PR is opened. Keep the headings below
verbatim and in order, per `.github/pull_request_template.md`.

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
rows/columns, scale-zero and non-finite-scale groups, live-group level statistics (levels sum, few-level,
outlier, one-sided), the code entropy `h_code`, and the scale-distribution numbers (`log2s_min/max/std`,
`var_row`, `var_col`, `var_resid` — octaves squared, `h_scale`, `alloc_gain`). Output: one line per kind on
stdout and, with `--tsv FILE`, a tab-separated table at the `tensor`, `kind` and `total` levels (the full
header already carries the `expert`/`block_role`/`block` levels and the five unit columns; those stay 0 and
are Part B's work — its own task, after this merges). Exit 0 done, 1 bad pack (one-line reason on stderr),
2 bad arguments. One thread, `std::ifstream`, whole rows, at most 4 MiB per read.

Before: no way to see how a pack's quantization bits are spent. After: `c3_pack_stats <pack.c3q>
[--only SUBSTR] [--tsv FILE]` prints the counts; the coordinator runs it on the real pack on another machine
and the numbers land in `docs/CASCADE3.md` in Part B.

## Related discussion

Scope-approved ticket: Helix spec task `001128_cascade-3-pack` (this PR = Part A; Part B is a separate task).
Motivation on record: `docs/CASCADE3_QUANT_ROADMAP.md` ("What we measure first"), added by the owner on
2026-12-23 in PR #189. A third-party zero-unit scan (`gdevenyi/ffn-neuron-audit`) is cited as motivation
only; nothing from it is reproduced or claimed here.

## Scope and cleanroom

Single engine/area: the Cascade-3 quant module (`engine/src/cascade3/quant/`) plus its two CMakeLists
registrations. `c3_q4g32.hpp` and `c3_quantize.cpp` are untouched — the default path stays byte for byte the
same. Cleanroom: `python tools/check_no_ggml.py --sources` → `<FILL: 0 problems>`; no `ggml`, `llama.cpp`,
`MMQ`, copied codebooks or `MITNC-1.0` code; the module is written fresh against the format constants and
parsers this repository already ships. AI assistance (Helix coding agent) wrote the change under review;
every line was read and the checks below were run by the implementing agent.

## Approach

- `c3_pack_stats.hpp` (header-only, std-only, includes only `c3_q4g32.hpp`) holds all the logic: the
  Q4G32/BF16 counters, the kind rules, the merge rules and the TSV renderer, plus one file-walk function.
- `c3_pack_stats.cpp` is arguments and printing only; `c3_pack_stats_test.cpp` carries the nine hand-worked
  tests (single-group pins, hand-byte pins for the three scale traps, the scale-variance pack, the Gaussian
  distribution bands, and the tiny-pack end-to-end: kind/total add up, two walks byte-identical, a file cut
  short by one byte refused).
- Decisions worth review: every position comes from the entry's `data_offset` (an open branch pads between
  experts); entry bounds are `data_offset <= size && data_bytes <= size - data_offset` (never the sum — it
  can overflow); the decode is `q = (nibble ^ 8) - 8` so `0x8` is -8 (the `c3_q4g32.hpp:20` comment says
  `0x0`; the decode wins and the comment is left alone); a scale-0 group's nibbles still count by their
  decoded value; a non-finite scale counts in the code counts and `badscale_groups` and nowhere else; with
  no live groups every scale number is 0; the three variances are octaves squared and the output says so.

## Validation

Machine for everything below: Helix sandbox, Linux x86_64, no GPU used (CPU-only tool; CUDA targets
untouched). Base commit: `<FILL base SHA>` (fork `main` `89d7f2462` or later; rebased onto `<FILL rebase
target SHA>` before opening).

**Passed:**
- `python tools/check_no_ggml.py --sources` → `<FILL: 0 problems>`
- `cmake -S engine/src/cascade3/quant -B .scratch/build-c3-quant && cmake --build .scratch/build-c3-quant -j
  && ctest --test-dir .scratch/build-c3-quant --output-on-failure` → `<FILL: ctest N/N>`, compile clean under
  `-Wall -Wextra`
- `cmake -S engine/src/cascade3 -B .scratch/build-c3 -DSTRATA_CASCADE3_MAIN=ON && cmake --build
  .scratch/build-c3 -j && ctest --test-dir .scratch/build-c3 --output-on-failure` → `<FILL: ctest N/N>`,
  including `c3_pack_stats_test`
- `python tools/check --only cmake-cpu,docs` → `<FILL result>` (if the settings-register check is red on a
  clean main too, it is named here and left)
- `c3_pack_stats_test`: 9 hand-worked tests, `<FILL: N checks, 0 failures>` — every expected value derived
  by hand (see the Helix spec task's design.md for the derivations)

**Failed:**
- `<FILL: none observed, or the failure and its resolution>`

**Not run:**
- **The real pack** (`cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes, SHA-256
  `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`): not downloaded and not measured here —
  the coordinator runs the finished tool on another machine and adds the numbers (Part B takes them into
  `docs/CASCADE3.md`).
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
  separate task, started after this merges). Part A's header and TSV already reserve those columns (0).
- Statistics for dtypes 3-5, a BF16-source mode, a trial quantization, routing counts and threads are out of
  scope (ticket "Not in scope").
- The real-pack numbers (including the expected whole-pack arithmetic: per kind 2,944 tensors,
  14,687,404,032 weights, 458,981,376 groups, 8,261,664,768 bytes; `c_n8` 0; `badscale_groups` 0) arrive
  with the coordinator's runs, not with this PR.
