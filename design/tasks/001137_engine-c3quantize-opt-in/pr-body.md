<!-- Draft PR body for ticket 001137, filled per .github/pull_request_template.md, in order.
     Slots marked <TBD> are filled by the implementer as each measurement actually runs;
     items the coordinator owns (Metal run, real-pack KL/top-1) stay explicit and unticked.
     The PR itself is opened by the coordinator - this file is the ready body. -->

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other].**

Planned title: `[Engine] c3_quantize --q4-search: opt-in per-group scale search (same size, less rounding error)`

## Problem and result

The quant roadmap's counts (c3_pack_stats, #217) fired none of the rules D, Z, H, O, so rule P sent the
work to follow-up B: better scales. Today every Q4G32 group takes scale = max|w|/7 and never writes
code -8. The coordinator's measurement on NVIDIA's BF16 weights (40 routed-expert matrices, layers
1/13/27/40/51, numpy, same 18 bytes per group) gives relative RMS 0.0979 today vs **0.0817** for a
24-scale search with codes -8..+7 and possibly negative scales (-30.4% squared error vs today's codes).

Result: `c3_quantize --q4-search` (off by default) searches the grid plus today's scale per group, plus
at most two least-squares fit passes, and keeps the scale with the least error computed exactly as the
reader decodes it. Pack size, dtype, version and every offset are unchanged; readers need no changes.
Rows split over `--threads N` (default: core count) so the ~26x rounding cost stays practical; the pack
is byte-identical for every N. Without the switch the pack is byte for byte what main writes.

## Related discussion

<TBD — the roadmap is the agreed scope: docs/CASCADE3_QUANT_ROADMAP.md "The order of work", step 2,
follow-up B; ticket 001137 spec in helix-specs. Link the tracking issue #number if one exists, else
"n/a — scope agreed in the roadmap and the spec task; under 600 changed lines">

## Scope and cleanroom

Single engine/area: `engine/src/cascade3/quant/` (plus one test case each in `gpu/` and `metal/`, and
docs). No other engine touched. Cleanroom: `python3 tools/check_no_ggml.py --sources` — <TBD: result,
target 0 problems>. The search is a plain least-squares scale search written for this format; no ggml,
llama.cpp, MMQ or copied quantizer code. AI assistance: written with a coding agent; every line read
and the checks below run by the author.

## Approach

- New header-only `c3_q4g32_search_pack_group/_row` beside the untouched `c3_q4g32_pack_row`; format,
  container and all readers unchanged (readers already sign-extend, so -8 and negative scales decode
  correctly - proven by tests, not assumed).
- One uniform evaluation rule: every candidate (today's scale, the 24-step grid 0.62..1.16, the fit
  passes) derives codes by rounding at its FP16-stored scale and computes the error at that scale.
  This makes "never worse than today" provable: rounding at the stored scale is per-weight optimal at
  the dequant scale, and the -8..+7 clamp only widens today's ±7. Ties go to the earlier candidate;
  all-zero and FP16-zero-scale groups pack exactly as today.
- `std::round` is a libm call the compiler cannot vectorize; the inner loop uses a trunc + exact-
  fraction formulation, bit-exact with `std::round` for every finite float (tested at the .5 borders
  and on the 0.5 - 2^-25 double-rounding trap the naive `x + 0.5` trick fails).
- Threading: per searched tensor, N contiguous row chunks on `std::thread` fork/join (the
  `c3_parallel_read.hpp` pattern - no pool, no barriers, no shared mutable state); per-row RMS
  partials merged in row order, so bytes and the printed report are identical for every N.
- `c3_pack_stats`: verified negative-scale-safe by reading (the scale table already takes log2|s|;
  code counters are sign-blind); the ticket's change there is a test plus at most a minimal fix -
  Part B (feature/001134-cascade-3-pack) is in flight on the same files.

## Validation

**Passed:**
<TBD — each line: exact command, commit SHA, machine, count. Planned:
- `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` — sandbox (i5-13500 + RTX 4000 SFF Ada), ctest <N>/<N>
- `python3 tools/check_no_ggml.py --sources` — 0 problems
- Docker CUDA compile, `-Wall -Wextra`, `sm_89` and compile-only `sm_120` — compile check, not a run
- 1-shot GPU parity of the extended CUDA test on the RTX 4000 SFF Ada via the `.scratch/cudalibs/` recipe, `timeout 30`
- Search speed: weights/s one thread and all threads on the ~30M-weight synthetic; extrapolation to 29.4B weights (target: under 30 min on 12 threads)>

**Failed:**
<TBD — "none observed" or the failures with their commands>

**Not run:**
- Metal: the one added Metal test case cannot be compiled or run here (needs macOS) — unverified; the
  coordinator runs it on a Mac.
- The real 30B pack: not built or measured here (no download on Helix). The coordinator builds it,
  counts it, and measures KL/top-1 against today's pack.
- sm_120 on hardware (compile-only here); HIP/SYCL builds.
- `python tools/check --only py-tests` / full `tools/check` — skipped per the fork's validation policy
  for pure engine tickets (unrelated Python suite; hangs in this sandbox); the fork-check workflow will
  run them.

## Quality and parity

n/a — no engine math, kernel or reader changed; this ticket changes only the pack builder's writer
side and its tests. Weight-error numbers above are the coordinator's numpy measurement; this PR's own
error claims are limited to the unit-level property (searched group error ≤ today's group error, as
decoded, on synthetic shapes) — <TBD: test names + counts>. Real-model KL/top-1 against today's pack
is the coordinator's follow-up measurement and is explicitly not claimed here.

## Limits

- With the switch on, a group whose winner is today's scale can still differ from today's bytes in
  rare weights (rounding at the FP16 scale vs the pre-FP16 scale); the switch-off pack is the one
  pinned byte-identical.
- The 24-step grid is the measured default; fewer steps are allowed only with a measured loss shown.
- Less weight error is not yet better answers — no quality claim is made until the coordinator's
  KL/top-1 run.
