<!-- PR body for ticket 001137, filled per .github/pull_request_template.md, in order.
     The PR is opened by the coordinator (per their instruction); this file is the ready body.
     Everything below was run and its numbers are real; "Not run" items are named. -->

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other].**

Title: `[Engine] c3_quantize --q4-search: opt-in per-group scale search (same size, less rounding error)`

## Problem and result

The quant roadmap's counts (c3_pack_stats, #217) fired none of the rules D, Z, H, O, so rule P sent the
work to follow-up B: better scales. Today every Q4G32 group takes scale = max|w|/7 and never writes
code -8. The coordinator's measurement on NVIDIA's BF16 weights (40 routed-expert matrices, layers
1/13/27/40/51, numpy, same 18 bytes per group) gives relative RMS 0.0979 today vs **0.0817** for a
24-scale search with codes -8..+7 and possibly negative scales: -16.6% relative RMS, -30.4% squared
error, vs today's codes.

Result: `c3_quantize --q4-search` (off by default) searches the grid plus today's scale per group, plus
at most two least-squares fit passes, and keeps the scale with the least error computed exactly as the
reader decodes it. Pack size, dtype, version and every offset are unchanged; readers need no changes.
Rows split over `--threads N` (default: the core count) so the ~26x rounding cost stays practical; the
pack is byte-identical for every N. Without the switch the pack is byte for byte what main writes.

Note on quality: the coordinator has since measured a searched pack against the shipped one on 384
positions ("What better scales gave" in docs/CASCADE3_QUANT_ROADMAP.md): the weights are a sixth
closer in every layer, the answers are not better, and the shipped pack stays. This PR proposes the
opt-in switch itself - the tool can produce such a pack, nothing defaults to it.

## Related discussion

Scope agreed in docs/CASCADE3_QUANT_ROADMAP.md ("The order of work", step 2, follow-up B) and the spec
task 001137 in helix-specs. The changed lines are 963 (of which tests 557, docs 45, source ~360) - over
the 600-line guideline, on purpose: the reviewer said not to cut a test for it, and to say the number.

## Scope and cleanroom

Single engine/area: `engine/src/cascade3/quant/` (plus one test case each in `gpu/` and `metal/`, and
docs). No other engine touched. Cleanroom: `python3 tools/check_no_ggml.py --sources` - **0 problems**
(73 files carry provenance wording). The search is a plain least-squares scale search written for this
format; no ggml, llama.cpp, MMQ or copied quantizer code. AI assistance: written with a coding agent;
every line read and the checks below run by the author.

## Approach

- New header-only `c3_q4g32_search_pack_group/_row` beside the untouched `c3_q4g32_pack_row` (the
  per-group math moved into `c3_q4g32_pack_group`, which `pack_row` calls - byte-identical, pinned by
  the align test's sha256). Format, container and all readers unchanged: readers already sign-extend,
  so -8 and negative scales decode correctly - proven by tests, not assumed.
- Candidate 1 is byte for byte what `c3_q4g32_pack_row` writes, and its error is computed from those
  bytes - "never worse than today" is true by construction, per the reviewer. Every other candidate and
  the fit passes round their codes at the candidate's FP16-stored scale and are scored at that scale.
- The ratio rounder clamps to [-9, 9] first, then converts to int (no guard, no branch), then rounds
  ties away from zero on the exact fraction; bit-exact with `clamp(std::round(x))` - tested at the .5
  borders, one ulp around each, the clamp edges, huge magnitudes and a 400k random-bit sweep, including
  the 0.5 - 2^-25 double-rounding trap the naive `x + 0.5` form fails.
- The error and fit sums use 8 fixed lanes added up in lane order - the lanes are part of the
  definition - so the result is the same for every vector width; the targets compile with
  `-ffp-contract=off` (GCC, Clang, AppleClang) so the searched bytes do not depend on the host's FMA
  habits. The pinned no-flag digest did not move.
- Threading: per searched tensor, N contiguous row chunks on `std::thread` fork/join (the
  `c3_parallel_read.hpp` shape - no pool, no barriers, no shared mutable state beyond disjoint output
  slices); per-row RMS partials merged in row order, so bytes and the printed report are identical for
  every N. `--threads` without `--q4-search` is refused, in the `--q8-trunk-no-embed` style.
- `c3_pack_stats`: verified negative-scale-safe by reading (the scale table already takes log2|s|; the
  code counters are sign-blind) - ZERO source lines changed there; the ticket's change is four
  hand-pinned test cases plus the TSV c_n8 cell check. Rebased over statistics Part B (see below).

## Validation

**Passed** (branch rebased onto origin/main `4e889a6de`, i.e. after statistics Part B and the Wolf
docs merges; each line: command, machine, count):

- `.venv/bin/cmake -S engine/src/cascade3/quant -B .scratch/build-q -G Ninja && .venv/bin/cmake --build .scratch/build-q -j && .venv/bin/ctest --test-dir .scratch/build-q --output-on-failure` - Helix sandbox (i5-13500 + RTX 4000 SFF Ada), **ctest 7/7** (includes `c3_q4g32_test` at 1,310,400 checks / 0 failures, the align test at 297 checks / 0 failures with the pinned `main` digests, and the pack-stats suite at 176 checks / 0 failures).
- `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && ... ctest ...` - same machine, **ctest 23/23** (22 before this PR; Part B added one).
- `python3 tools/check_no_ggml.py --sources` - **0 problems**.
- `.venv/bin/python tools/check --only docs` - **7/7 passed**.
- Docker CUDA compile: `docker run --rm -v "$PWD:/w" -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04 ... cmake -DCMAKE_CUDA_ARCHITECTURES="89;120" -DCMAKE_CXX_FLAGS="-Wall -Wextra"` - **compiles clean on sm_89 and sm_120** (compile check, not a run; the only warnings are pre-existing, in `runtime/c3_forward.hpp`).
- 1-shot GPU parity: the same binary run on the RTX 4000 SFF Ada host (`LD_LIBRARY_PATH=.scratch/cudalibs timeout 30 ./.scratch/build-c3cuda/gpu/c3_gpu_moe_batch_cuda_test`) - **47 checks, 0 failures**, including the new -8 rows (GEMV bitwise vs the CPU reference, batched vs single bitwise, BF16 dequant element-exact, on positive and negative scales).

**Failed:**
None observed. (One test-side API fix after the rebase: Part B gave `c3_pack_stats_tsv_text` an
`experts` argument; the new test passes `{}`.)

**Not run:**
- Metal: the one added Metal test case cannot be compiled or run here (needs macOS) - unverified; the
  coordinator runs it on a Mac.
- The real 30B pack: not built or measured here (no download on Helix). The coordinator builds it,
  counts it, and measures KL/top-1 against today's pack on the owner's PC.
- sm_120 on hardware (compile-only here); HIP/SYCL builds.
- `python tools/check --only py-tests` / full `tools/check` - skipped per the fork's validation policy
  for pure engine tickets (unrelated Python suite; hangs in this sandbox); the fork-check workflow will
  run them.

## Speed (weights/s, with command and machine)

`g++ -O2 -std=c++20 -Wall -Wextra -ffp-contract=off -I engine/src/cascade3/quant .scratch/q4search_bench.cpp -o .scratch/q4search_bench && .scratch/q4search_bench N` - Helix sandbox (i5-13500, cgroup-capped at 12 cores, `cpu.max` 1200000/100000; 12000 x 2688 = 32.3M synthetic weights per run):

- 1 thread: 4.11M weights/s - 29.4 billion weights ~ 119 min.
- 2 threads: 8.09M/s (~61 min, 2.0x).
- 12 threads: 34.6-35.6M/s over three runs (spread about 3%) - 29.4 billion weights ~ **13.8 to 14.2 min**, inside the under-30-minutes aim.
- Past the box's 12-core cgroup cap, more threads only add throttle stalls (16 threads ~ 40 min, 20 threads ~ 50-57 min); on an uncapped machine the default (the core count) is the right choice.

## Quality and parity

n/a - no engine math, kernel or reader changed; this PR changes only the pack builder's writer side
and its tests. Weight-error numbers above are the coordinator's numpy measurement; this PR's own error
claims are limited to the unit-level property (searched group error <= today's group error, as decoded,
in the 8-lane measure, on 1,424 synthetic groups - random, outlier, constant, tie-for-max, FP16-limit
tiny, zero - where 511 changed bytes and none got worse). Real-model quality is the coordinator's
measurement already recorded in the roadmap ("What better scales gave"); no quality claim is made here.

## Limits

- With the switch on, a group whose winner is today's scale can still differ from today's bytes in
  rare weights (rounding at the FP16 scale vs the pre-FP16 scale); the switch-off pack is the one
  pinned byte-identical.
- The 24-step grid is the measured default; fewer steps are allowed only with a measured loss shown.
- Less weight error is not yet better answers - the coordinator's 384-position measurement found no
  quality gain; the switch stays opt-in and nothing defaults to it.
