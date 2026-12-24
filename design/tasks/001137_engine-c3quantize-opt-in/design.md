# Design: Add opt-in Q4G32 scale search to c3_quantize (--q4-search)

## Where the code lives

| File | Change |
| --- | --- |
| `engine/src/cascade3/quant/c3_q4g32.hpp` | Add the search function next to `c3_q4g32_pack_row` (which stays untouched) + the vectorizable rounder + header-comment update |
| `engine/src/cascade3/quant/c3_quantize.cpp` | `--q4-search`, `--threads N`, validation, threaded row packing, report keeps working |
| `engine/src/cascade3/quant/c3_q4g32_test.cpp` | Search unit tests, rounder border tests, reader -8/negative-scale tests (CPU + AVX2) |
| `engine/src/cascade3/quant/c3_quantize_align_test.cpp` | Synthetic-checkpoint end-to-end: pinned no-flag sha, same-size searched pack, `--threads` byte-identity, usage errors |
| `engine/src/cascade3/quant/c3_pack_stats_test.cpp` | One case: a searched-style pack (negative scales, -8 codes) reads correctly |
| `engine/src/cascade3/quant/c3_pack_stats.hpp/.cpp` | Verification first; touch as few lines as possible (Part B ticket is in flight on the same files) |
| `engine/src/cascade3/gpu/c3_gpu_moe_batch_cuda_test.cu` | Extend with the -8/negative-scale rows vs CPU (the existing test that includes `c3_q4g32_cuda.cuh`) |
| `engine/src/cascade3/metal/` (existing test only) | One case with -8 + negative scale; nothing else in `metal/` may change |
| `docs/CASCADE3.md`, `docs/CASCADE3_QUANT_ROADMAP.md` | New short section; roadmap step 1 tick + D/Z/H/O results |

Build/test (pure C++/CUDA ticket; the full `tools/check` py suite is skipped on purpose in this sandbox):
`.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure`, plus `python3 tools/check_no_ggml.py --sources`, plus the Docker CUDA compile.

## The search, per group of 32

```
w_max  = max |w_i|                      // the same scan c3_q4g32_row_scale uses (NaN never wins)
s0     = w_max / 7                      // today's scale, the unrounded float
sb0    = fp16_pack(s0); s_r0 = fp16_unpack(sb0)

if (s_r0 is 0 or not finite)            // all-zero group, or the FP16 underflow edge
    pack exactly as c3_q4g32_pack_row   // byte-identical to today, done
    return

candidates, in this fixed order:
  1. s = s0                             // today's scale
  2. k ascending over 24 grid steps in [0.62, 1.16]:
       s = -sign(w_max) * (w_max_abs / 8) * k     // sign(w_max): the sign of the first weight
                                                  // reaching max_abs - deterministic under ties
for each candidate:                     // ONE uniform evaluation rule
    sb = fp16_pack(s); s_r = fp16_unpack(sb)
    if s_r is 0 or not finite: skip     // a scale never becomes infinite
    q_i = clamp(round_half_away(w_i / s_r), -8, +7)     // float divide, float round, as today
    err = sum_i (double(q_i) * double(s_r) - double(w_i))^2   // double, fixed column order
    winner = the smallest err; ties -> the earliest candidate
after the winner, at most 2 fit passes:
    s_fit = sum(w_i q_i) / sum(q_i q_i) // doubles, from the winner's codes
    evaluate s_fit exactly like a candidate
    keep it only when err is strictly smaller than the current best
write: grp[0..1] = the winner's FP16 scale bits, nibbles = the winner's q (two's complement,
       lo = even column) - the reader decodes exactly the scale and codes the error used
```

Notes:

- **One uniform evaluation rule** (open question 2 in requirements.md): every candidate derives its
  codes by rounding at the candidate's FP16-stored scale and computes the error at that scale. This
  matches how the coordinator's numpy script measured the -30.4% row, and it makes the property below
  provable. The one cost: with the switch on, a group whose winner is today's scale can still differ
  from today's bytes in rare weights (rounding at the FP16 scale vs the pre-FP16 scale). That is
  acceptable - the decided byte-identity is only for the switch-off path - and it is called out in the
  docs.
- **Why "never worse than today" is a theorem, not a hope.** Today's group rounds its codes at `s0`
  but every reader dequantizes at `s_r0 = fp16(s0)`. For the today-candidate, `q_i = round(w_i / s_r0)`
  is the closest integer to the true ratio `w_i / s_r0`, so its per-weight error `(q_i - w_i/s_r0)^2`
  is minimal over all integers - including today's `round(w_i / s0)`. The `[ -8, +7 ]` clamp only
  widens today's `[ -7, +7 ]`, and on the negative side (where -8 can fire, `|w/s_r| >= 7.5`) the -8
  code is never worse than today's clamped -7. So today-candidate error <= today's actual error, and
  the winner's error is <= the today-candidate's. The property test asserts it on all listed shapes.
- **Ties for the largest weight** (a `+M` and a `-M` in one group): the grid candidates put only one
  twin near -8 and strand the other at +7 (`~0.875 M` dequant), so they lose to today's candidate; the
  search naturally keeps today's scale there. The property test covers this shape explicitly.
- **The fit pass** is the textbook least-squares scale for fixed codes; unconstrained, so it may be
  negative. Error comparison in double makes "strictly smaller" well-defined and thread-independent.
- **Grid**: 24 steps, endpoints included (`k_i = 0.62 + i * (0.54 / 23)`), stored as a `constexpr`
  array of 24 doubles so every build evaluates the same candidates. Fewer steps only with a measured
  loss shown (decided text allows it; default stays 24).

## The vectorizable rounder (replaces `std::round` in the inner loop)

`std::round` is a libm call; the compiler cannot vectorize it, and the search multiplies the rounding
work by ~26. Replacement, bit-exact with `std::round` for every finite float:

```
c3_q4_round_half_away(x):
    ax = |x|
    t  = ax < 8388608.0f ? (float)(int)x : x     // int conversion truncates toward zero;
                                                 // every |x| >= 2^23 is already an integer
    f  = x - t                                   // EXACT for |x| < 2^23 (Sterbenz / mantissa subset)
    return t + (|f| >= 0.5f ? (x < 0 ? -1.0f : 1.0f) : 0.0f)   // ties away from zero, like roundf
```

- Exactness: for `|x| < 2^23` the subtraction `x - t` is exact, so there is no double rounding - the
  `x + 0.5` trick is rejected precisely because it double-rounds (e.g. `x = 0.5 - 2^-25`: `x + 0.5`
  rounds up to 1.0 and the trick answers 1, while `roundf` answers 0; this formulation answers 0).
- Vectorizable: int conversion (`cvttps2dq`), and/compare/blend - SSE2 baseline, no SSE4.1 needed; no
  libm call in the loop.
- Range: no int-overflow UB (the conversion only runs under the `< 2^23` guard); `w/s_r` can be huge
  when `s_r` is a tiny subnormal - then `t = x`, `f = 0`, and the clamp handles it, exactly like
  `roundf` + clamp would.
- Scalar and (future) SIMD paths share this one helper, so they cannot drift.
- Tests: 0.5, -0.5, 2.5, -2.5, 1.5, -1.5, 0.5 - 2^-25 and its negation, values within one ulp of the
  borders, large integers at and past 2^23, plus a sweep of random bit patterns compared against
  `std::round`.

## Threading model (search only)

- Shape: per searched tensor, split its rows into `N` contiguous chunks; spawn `N` `std::thread`
  workers (fork/join, the `loader/c3_parallel_read.hpp` pattern - spawn per tensor, join before
  returning; no persistent pool, no barriers, no shared mutable state except disjoint output slices).
  This avoids the whole `C3CpuMoePool` barrier class of bugs by construction; the guidelines' phase
  rules do not apply because nothing is reused across epochs.
- Each worker packs its rows with the search into the tensor's staging buffer (rows never share bytes)
  and computes per-row `(sq_err, sq_src)` doubles against the source.
- The main thread writes the staged bytes, then merges the per-row partials **in row order** into the
  existing accumulators (`record_expert_rms` path). Row-ordered double merging makes the pack bytes
  and the printed RMS the same for every N. `N == 1` runs the same code path (one worker), so there is
  no separate serial variant to keep in step.
- Memory: one searched tensor staged at a time; worst case the embedding table (131072 x 1512 B ~=
  197 MB), experts ~2.8 MB per matrix - bounded, and smaller than today's 2.1 GB FP32 staging on the
  same path. Documented in the file header comment.
- Default `N = std::thread::hardware_concurrency()`, 0 -> 1 (the `c3_cpu_miss_default_threads`
  pattern). `--threads N` accepts digits only, `1..256`, in the `--align-experts` validation style.

## Tool integration (`c3_quantize.cpp`)

- `Options` gains `bool q4_search` and `int threads = 0` (0 = auto). Flag parsing in the existing
  if-chain; bad `--threads` value -> the message + `usage(2)` style.
- Validation, in order, after the existing mutual-exclusion checks:
  `--threads` without `--q4-search` -> `fail(...)` (the `--q8-trunk-no-embed` pattern; open question 1).
- After the job list is built (both dry-run and write modes): if `q4_search` and no job has dtype
  Q4G32 -> usage error in the option-check style (covers `--expert-dtype q3g64a/q2g64a` and
  trunk-only shards).
- `write_tensor`: when `q4_search` and the job's dtype is Q4G32, take the threaded search path
  described above; every other dtype/path byte-identical to today. The Q8G32 and affine paths are not
  touched. `--q4-search` + `--q8-trunk` is allowed (trunk is Q8G32, experts are searched);
  `--q4-search` + `--keep-bf16-trunk` likewise (trunk stays BF16).
- The report: no new format. The searched path feeds the same `record_expert_rms` accumulators, so the
  worst-10 list and the per-block up/down table print for a searched run exactly as they do today;
  with the switch off, nothing changes at all.

## `c3_pack_stats`: verify, then touch little

Verified by reading (recorded here so the implementer does not redo it):

- The scale-pattern table already stores `log2(|s|)` (`c3_pack_stats.hpp` ~L100: `fabs` before
  `log2`), and patterns whose value is 0 or non-finite are marked dead and never read. A negative
  scale therefore flows through as its magnitude - the main "use the magnitude" worry is already
  satisfied.
- `add_one_group` decodes nibbles with sign extension (`(nibble ^ 8) - 8`) and counts `cnt[q + 8]`,
  so -8 lands in the existing `c_n8` TSV column; `zero_weights` counts `q == 0` codes, sign-blind;
  `outlier_groups` (`wide <= 1`) and `one_sided_groups` count codes, not weights - sign-blind.
- `-0.0` scale: `s == 0.0f` is true for negative zero, so it would count as a scale-0 group - but a
  searched pack never stores -0 (a -0 scale gives error = sum(w^2), which always loses; +0 appears
  only for all-zero groups, as today). `badscale_groups` (non-finite) never fires because the search
  skips non-finite scales.

Planned change: test-only (one negative-scale + -8 case in `c3_pack_stats_test.cpp`, asserting finite
`log2s_min/max/std`, the `c_n8` count, `badscale_groups == 0`), plus a fix only if the run exposes a
real defect. Keep the diff in these two files to a handful of lines; rebase onto
`feature/001134-cascade-3-pack` when it merges.

## Docs

- `c3_q4g32.hpp` header comment: today it says -8 never appears and scales come from max/7. Rewrite
  that paragraph: a pack written without the search holds only codes -7..+7 with scale = max/7; a
  pack written with `--q4-search` may hold -8 and scales chosen by a least-error search, possibly
  negative; readers decode both the same way (sign extension, `q * scale`).
- `docs/CASCADE3.md`: a short section near the quantization material - the switch, the coordinator's
  table (credit: "measured on 40 matrices - 4 up + 4 down in layers 1, 13, 27, 40, 51 - on the RTX
  5060 Ti machine's processor, numpy, NVIDIA's BF16 source weights"), the speed measurement, and what
  is not known yet (no KL/top-1 against today's pack, no real-pack time, 40 matrices is not the whole
  model).
- `docs/CASCADE3_QUANT_ROADMAP.md`: tick step 1 (`c3_pack_stats`, #217) and write the measured
  D/Z/H/O results (0.044 GiB / 13.8% / 0.66 bpw / 0.7% + 1.6% - none fires, rule P -> follow-up B)
  next to the measure-first table.

## Speed measurement method (AC10)

A throwaway harness under `.scratch/` (not committed - no helper scripts nobody asked for): a ~20-line
C++ file that includes `c3_q4g32.hpp`, fills a ~30M-weight synthetic tensor, and times
`c3_q4g32_search_pack_row` over it - once single-threaded, once split like the tool splits rows. It
prints weights/s for both. The extrapolation (29.4B weights at the measured rate) goes into the PR
body and the `CASCADE3.md` section, with the command and the machine named. Target: under 30 minutes
on 12 threads.

## Learnings for the implementer (codebase notes)

- `c3_q4g32.hpp` is deliberately self-contained (std-only, no engine deps) - the search must stay
  header-only and std-only too; the tool includes `c3_q8g32.hpp` / `c3_qg64a.hpp`, never the reverse.
- Today's packer rounds codes at the pre-FP16 scale but readers dequant at the FP16 scale - a
  pre-existing quirk the search's uniform rule sidesteps (it evaluates at the FP16 scale end to end).
- The align test pins sha256 digests of the no-flag pack (`dump::c3_sha256`) and drives the real
  `c3_quantize` binary over a synthetic BF16 shard built from integer math (same bytes on every
  host) - extend it, do not invent a new harness.
- Fork/join thread patterns to copy: `loader/c3_parallel_read.hpp` (pool + join),
  `c3_gpu_engine.hpp::c3_cpu_miss_default_threads` (hardware_concurrency, 0 -> 1, cap).
- `quant/CMakeLists.txt` registers each test as its own executable with `-Wall -Wextra`; the CUDA side
  builds only when a toolkit is present, default `sm_80`, override with
  `-DCMAKE_CUDA_ARCHITECTURES=89` (sandbox) or `120` (Blackwell release shape).
- Helix GPU runs: `docker run --gpus all` fails under rootless Docker - compile in
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, copy the binary plus `libcudart/cublas/libstdc++` into
  `.scratch/cudalibs/`, run on the host with `LD_LIBRARY_PATH`, wrapped in `timeout 30`.
- Shell is `/bin/sh` (dash): no bashisms; wrap multi-command steps in `bash -lc` if needed.

## Not designed here (on purpose)

- Real-pack quality (KL/top-1), real-pack build time, and the pack v2 / Q3 mixed-bit follow-ups - the
  coordinator owns those measurements; this ticket only makes the tool able to produce the pack.
- Any reader-side fast path for -8 (readers are already correct by sign extension).
