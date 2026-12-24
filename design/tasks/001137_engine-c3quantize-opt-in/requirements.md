# Requirements: Add opt-in Q4G32 scale search to c3_quantize (--q4-search)

## Background

The Cascade-3 quant roadmap (`docs/CASCADE3_QUANT_ROADMAP.md`, "The order of work") said: count first
(`c3_pack_stats`, done in #217), then follow what the counts point to. The counts are in for the shipped
pack: dead units 0.044 GiB (limit 0.15), zero codes 13.8% (limit 16%), 0.66 bits per weight to save
(limit 0.9), groups stretched by one weight 0.7% (limit 5%), groups with 8 codes or fewer 1.6% (limit
10%). None of the rules D, Z, H, O fires, so rule P sends us to follow-up B: better scales.

Today each Q4G32 group of 32 weights gets one scale, its largest weight divided by 7, and the 16th
code -8 is never written. The coordinator measured a better scale rule on NVIDIA's own BF16 weights
(40 routed-expert matrices: 4 `up` + 4 `down` in layers 1, 13, 27, 40, 51; numpy; same 18 bytes per
group):

| How the group's scale is chosen | Relative RMS | vs today |
| --- | --- | --- |
| today: largest weight / 7, codes -7 to 7 | 0.0979 | - |
| today's codes, scale fitted by least squares | 0.0961 | -3.7% |
| search over 24 scales + two fit passes, codes -7 to 7 | 0.0916 | -12.5% |
| same search, codes -8 to 7, scale may be negative | **0.0817** | **-30.4%** |

The last row wins in all ten layer/role pairs by about the same amount. A negative scale is what makes
code -8 useful on both sides: when the largest weight is positive the scale is negative, and that weight
becomes (-8) x (-s). The readers (CPU, AVX2, CUDA, Metal) already decode -8 by sign extension; what is
missing is proof, plus the writer.

## User stories

1. As a pack builder, I want `c3_quantize --q4-search` to search a small grid of scales per group and
   keep the one with the least rounding error, so the pack has the same size but less weight error.
2. As an engine user, I want a searched pack to load and run with no reader changes anywhere (the
   format, dtype 2 / version 1 / 18 bytes per group, does not change).
3. As the stats tool, I want `c3_pack_stats` to read a searched pack where a negative scale is a normal
   scale and code -8 is a normal code.
4. As the coordinator, I want the search to be deterministic and parallel over rows, so the same run
   with `--threads 1, 3 or 8` writes byte-identical data, and the whole 29.4B-weight pack stays within
   about 30 minutes on 12 threads.
5. As the owner, I want the default unchanged: without `--q4-search` the pack is byte for byte what
   `main` writes.

## Decided (do not choose again)

1. One switch, `--q4-search`, off by default. It covers only tensors the run packs as Q4G32: the
   routed experts, and the trunk when neither `--keep-bf16-trunk` nor `--q8-trunk` is given. With no
   Q4G32 tensor in the run it is a usage error, in the style of the option checks there now.
2. Without the switch the pack is byte for byte what `main` writes. `c3_q4g32_pack_row` is not
   changed; the search is a function of its own next to it.
3. The format does not change (dtype 2, version 1, 18 bytes per group, FP16 scale, two's-complement
   nibbles). No reader changes. The `c3_q4g32.hpp` header comment says what a searched pack holds.
4. Per group of 32 the candidates are `s = -sign(w_max) x |w_max| / 8 x k` for a fixed grid of k
   (0.62 to 1.16, 24 steps), plus today's `s = |w_max| / 7`. After the best candidate, at most two
   passes of: fit `s = sum(w q) / sum(q q)`, round again, keep it only when the error got smaller.
   The error is always computed with the scale as FP16 stores it. Ties go to the earlier candidate.
   All-zero groups and groups whose scale rounds to FP16 zero pack as today. A scale never becomes
   infinite.
5. Rows of one tensor split over `--threads N` (default: the number of cores), for the search only.
   The pack is byte for byte the same for every N. No OpenMP; `std::thread` as elsewhere in cascade3.
   The inner-loop rounding must be writable so the compiler can vectorize it, with the same result as
   `std::round` for every value in range (tested at the .5 borders).
6. The end-of-run report (relative RMS, worst 10, and per MoE block per role) prints for a searched
   Q4G32 run too. A run without the switch prints what it prints today.
7. `c3_pack_stats` must read a searched pack: a negative scale is a normal scale; look at every use of
   `log2` and use the magnitude. The numbers for the shipped pack stay the same. Another ticket
   (statistics Part B, branch `feature/001134-cascade-3-pack`) changes the same file right now: touch
   as few lines as possible there, and rebase when it has merged.

## Acceptance criteria ("Done when")

- [ ] AC1 Without `--q4-search`, `c3_quantize` on the synthetic checkpoint writes the pack whose
      sha256 equals the pinned digest from `main` (the `c3_quantize_align_test` mechanism).
- [ ] AC2 With `--q4-search`, the pack has the same size and every table offset (name, rows, cols,
      data_offset, data_bytes, dtype) equal to the no-flag pack; only tensor data differs. No change
      to dtype 2, version 1, or any reader.
- [ ] AC3 The never-worse property holds and is tested: for every group of the listed shapes (random,
      one large outlier, constant, ties for the largest weight, tiny values near the FP16 limit,
      all-zero), the searched group's error (as the reader decodes it) is never larger than today's
      group's error.
- [ ] AC4 Readers proven on -8 with positive and negative scales, against hand-worked values:
      `c3_q4g32_dequant_row`, `c3_q4g32_dot_row_fp32` and the AVX2 rows (CPU tests); the three
      functions of `c3_q4g32_cuda.cuh` against the CPU on the same rows (existing `*_cuda_test.cu`
      extended, no new program); one case in the existing Metal test (compiled by nobody here - it
      goes under "Not run", the coordinator runs it).
- [ ] AC5 The searched pack's data bytes are identical for `--threads 1`, `3` and `8`; `--threads`
      defaults to the core count; it has an effect only with `--q4-search`.
- [ ] AC6 A searched run prints the same end-of-run report structure as today's Q4G32 run (worst 10
      tensors, per MoE block up/down). A run without the switch prints exactly what it prints today.
- [ ] AC7 `c3_pack_stats` on a synthetic searched pack (negative scales, -8 codes) reports finite
      `log2s_*`, correct `-8` code counts, no `badscale_groups`; on a pack built with today's packer
      its output is unchanged.
- [ ] AC8 `--q4-search` with no Q4G32 tensor in the run (for example `--expert-dtype q3g64a`) exits
      with the option-check style message; `--threads` without `--q4-search` is rejected the same way.
- [ ] AC9 `c3_q4g32.hpp`'s header comment describes both packs (searched and not); `docs/CASCADE3.md`
      has a short section (the switch, the table above with its credit line, what is not known yet);
      the roadmap ticks step 1 and writes the D/Z/H/O results next to the table.
- [ ] AC10 The search speed is measured and recorded: weights per second for one thread and for all
      threads on the synthetic workload, and the extrapolated time for 29.4 billion weights (aim:
      under 30 minutes on 12 threads).
- [ ] AC11 `python3 tools/check_no_ggml.py --sources` reports 0 problems; the whole change with tests
      stays under 600 lines; the branch starts from `main`; the lines touched in `c3_pack_stats.*`
      stay minimal.

## Out of scope

- No model download and no full-size pack on Helix. The coordinator builds the real pack, counts it,
  and measures KL/top-1 against today's pack.
- No change of a default, no pack upload, no quality claim (less weight error is not yet better
  answers).
- No `ggml`, `llama.cpp` or copied quantizer code - a plain least-squares search in our own words.
- No edit under `engine/src/cascade3/metal/` except the one test case.

## Open Questions

1. `--threads` without `--q4-search`: I plan to reject it with a `fail()` message, following the
   `--q8-trunk-no-embed` pattern ("only means something with ..."). Accept-and-ignore would also fit
   the decided text. Reject or ignore?
2. The today-candidate's evaluation: I plan one uniform rule - every candidate (today's scale, grid,
   fits) derives its codes by rounding at the candidate's FP16-stored scale and computes the error at
   that same scale. This matches the coordinator's measured method and makes the never-worse property
   provable; the cost is that a group whose winner is today's scale can still differ from today's
   bytes in rare weights (an FP16-ulp rounding effect). The alternative (round today's codes at the
   pre-FP16 scale, exactly as `c3_q4g32_pack_row` does, as candidate 1) would keep untouched groups
   byte-identical to today's pack even with the switch on, but is per-weight never better. Uniform
   rule, or byte-preserving rule?
