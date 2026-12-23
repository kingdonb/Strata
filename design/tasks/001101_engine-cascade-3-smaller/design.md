# Design: Cascade-3 Smaller Routed Experts, Part 1: Q3G64A and Q2G64A Affine Formats with the Quality Numbers

## The formats

A row of `cols` weights splits into `cols/64` groups of 64 consecutive weights. Every group is:

```
Q3G64A (dtype 4): [2 B FP16 min LE][2 B FP16 scale LE][24 B codes] = 28 B  (3.5 bpw)
Q2G64A (dtype 5): [2 B FP16 min LE][2 B FP16 scale LE][16 B codes] = 20 B  (2.5 bpw)
```

Codes are unsigned, LSB-first, little-endian: code `k` of the group occupies bits `[3k, 3k+3)` (Q3)
or `[2k, 2k+2)` (Q2) of the group's code bytes. 64 x 3 = 192 bits = 24 B and 64 x 2 = 128 bits =
16 B exactly — no group straddles a byte boundary awkwardly, and a future GPU kernel reads fixed
strides in place.

Quantization (per group, mirroring Q4G32/Q8G32's canon — q from the float min/scale):

```
min_f = min(w), max_f = max(w), scale_f = (max_f - min_f) / qmax   (0 when max_f == min_f)
store min16 = fp16(min_f), s16 = fp16(scale_f)      (c3_fp16_pack / c3_fp16_unpack)
q_k = clamp(round((w_k - min_f) / scale_f), 0, qmax)   float math; qmax = 7 (Q3), 3 (Q2)
dequant: w'_k = min16 + q_k * s16
```

Worst-case error, the three stored-value terms the ctest bounds:

1. quantization step: `|q - q_true| <= 0.5` → `0.5 * scale_f`;
2. fp16 rounding of `min`: `<= 0.5 * ulp16(min_f)`;
3. fp16 rounding of `scale`: `q_k * |s16 - scale_f| <= qmax * 0.5 * ulp16(scale_f)`;

plus one float rounding of the dequant sum. A safe ctest bound: `|w' - w| <= 0.5 * s16 * (1 + 2^-9)
+ 2 * ulp16(min16) + qmax * s16 * 2^-11`, derived from the group's own stored values, asserted
element-wise over random and adversarial rows. An all-equal group (`max_f == min_f`) stores
`scale = 0`, packs q = 0 codes and dequantizes exactly. A full-range row (min and max weights) must
land on q = 0 and q = qmax.

Byte arithmetic (predictions, to be replaced by the quantizer's measured output in the PR):

| | Q4G32 (today) | Q3G64A | Q2G64A |
| --- | --- | --- | --- |
| row_bytes(2688) | 1,512 | 42 x 28 = 1,176 | 42 x 20 = 840 |
| row_bytes(1856) | 1,044 | 29 x 28 = 812 | 29 x 20 = 580 |
| expert slot (up+down) | 5,612,544 B (5.35 MiB) | 2 x 2,182,656 = 4,365,312 B (4.16 MiB) | 2 x 1,559,040 = 3,118,080 B (2.97 MiB) |
| all 2,944 experts | 16,523,329,536 B (15.39 GiB, measured) | 12,851,478,528 B (~11.97 GiB) | 9,179,627,520 B (~8.55 GiB) |
| whole pack (BF16 trunk kept) | 20,948,321,024 B (19.51 GiB, measured) | ~17,276,470,016 B (~16.09 GiB) | ~13,604,619,008 B (~12.67 GiB) |

## Key decisions

1. **Dtype codes 4 and 5 live in the container** (`quant/c3_q4g32.hpp`): `kC3Q4DtypeQ3G64A = 4`,
   `kC3Q4DtypeQ2G64A = 5` join the unnamed enum. `c3_q4g32_entry_data_bytes` gains the two
   footprints (`rows * (cols/64) * 28` / `* 20`, 0 unless `cols % 64 == 0`). The container stays
   self-contained: new constants `kC3Q4Q3GroupBytes = 28` and `kC3Q4Q2GroupBytes = 20` beside
   `kC3Q4Q8GroupBytes`, and `c3_qg64a.hpp` `static_assert`s its own group bytes equal them.
   `c3_q4g32_pack_entry_append` accepts dtypes 4 and 5.

2. **The container version stays 1 and its header `group_size` stays 32.** The dtype byte is the
   container's extension point (the Q8G32 ticket's landed learning); a per-entry dtype code governs
   the group layout, so affine entries carry their own group size 64 while the v1 header field stays
   pinned at 32. Document this in the container comment (a reader must not assume the header's
   group_size applies to every entry). No version bump: a bump would make every v1 reader refuse
   packs that also carry v1 dtypes.

3. **Strict parses stay; one new parse beside them.** `c3_q4g32_pack_entry_parse` (max dtype 2) and
   `_parse_q8` (max 3) keep their contracts — the Metal engine and shipped builds keep refusing
   unknown codes with zero metal/ edits, and the existing "dtype 4 refused" test pins stay green.
   Add `c3_q4g32_pack_entry_parse_expert` (name may differ) wrapping the shared impl with max dtype
   5; the refusal message's known-list tiers gain "4=Q3G64A, 5=Q2G64A". `PackSource::open`
   (`c3_main.cpp`) switches to it. A dtype-6 poke is refused by all three parses.

4. **One shared header for both affine formats** (`quant/c3_qg64a.hpp`), not two files: the formats
   differ only in `qmax` and code width, so the min/scale scan and the affine math are written once
   with two thin per-format entry points (`c3_q3g64a_pack_row` / `c3_q2g64a_pack_row`, the matching
   `dequant_row`s, `cols_ok` / `row_bytes` / `tensor_bytes` per format, and
   `c3_q3g64a_expert_bytes` / `c3_q2g64a_expert_bytes` mirroring `c3_q4g32_expert_bytes` for the
   future GPU slot layout). Bent one-header-per-format convention on purpose to share the core and
   stay under the line budget; the header comment carries the format spec and byte arithmetic only
   (no unmeasured tok/s or residency predictions — the Q8 spike's rewritten-comment lesson).

5. **`--expert-dtype q4g32|q3g64a|q2g64a` (default `q4g32`) maps the expert role only.** `classify()`
   is unchanged; in the job loop `Role::kExpertQ4` takes the chosen dtype (rename the role enum's
   usage only if free — the trunk and exact roles keep their dtypes in every mode). The expert cols
   gate becomes dtype-aware (`% 64` for the affine formats; the trunk's `% 32` gate untouched). The
   flag composes freely with `--q8-trunk` / `--q8-trunk-no-embed` / `--keep-bf16-trunk`
   (orthogonal: trunk dtype vs expert dtype); the two existing mutual-exclusion checks stay.
   `Stats` buckets grow 4 → 6; `dtype_name` and the summary print gain the cases.

6. **Comparison packs keep the trunk BF16**, built as
   `c3_quantize <model-dir> --keep-bf16-trunk --expert-dtype q3g64a --out …` (and `q2g64a`), so the
   trunk bytes are identical to the v1 pack's and the harness measures the expert change alone
   ("Trunk unchanged" in the ticket).

7. **Per-block per-role RMS in the quantizer.** For expert dtypes, accumulate relative RMS
   `sqrt(sum(dq - w)^2 / sum(w^2))` two ways while packing: per tensor (the existing Q8 pattern,
   worst-10 list) and **per MoE block per role** — the 128 up_proj matrices of one block pool into
   one number, the 128 down_proj into another; after the run print a 23-row table (block | up RMS |
   down RMS) per expert dtype. Run the same accumulator on the default `q4g32` path too (uniform
   code path, ~10 lines) so part 2 gets the Q4G32 per-block reference table for free.

8. **CPU read = dequantize at load, no new CPU kernels.** `PackSource::f32_vec_entry`
   (`c3_main.cpp`) gains the dtype-4/5 branches: read the packed rows, dequantize row by row into
   the FP32 vectors the CPU reference already consumes — the exact road Q4G32 and Q8G32 take. The
   routed-expert LRU cache holds FP32 vectors regardless of pack dtype, so dump-mode RAM is
   unchanged from the v1 road. `PackSource::dtype_name` gains the two cases. The GPU
   `validate_experts_pack` refusal message is updated to name the new dtypes ("no CUDA kernel in
   this build for Q3G64A/Q2G64A — the experts are Q4G32 in a .c3q pack"); behaviour unchanged, it
   already refuses non-Q4G32 experts.

9. **ctest strategy (container-level; no real-size pack in CI).** New `quant/c3_qg64a_test.cpp`:
   format constants and size arithmetic pins (the table above); hand-computed bit-packing patterns;
   round trip + the error bound over seeded random rows and adversarial rows (all-equal, all-zero,
   min==max, huge range, tiny/large magnitudes); full-range codes land on 0/qmax; the expert-bytes
   arithmetic; and the container cases — a mixed pack (FP32 + BF16 + Q4G32 + Q3G64A + Q2G64A)
   appends, parses back through the new parse, and its affine bytes dequantize to the source floats;
   the strict parse and `_parse_q8` refuse dtypes 4/5 with the clear message; a dtype-6 poke is
   refused by all three; a v1-only pack parses identically through all three. Register
   `c3_qg64a_test` at the cascade3 top-level CMakeLists beside `c3_q8g32_test` (quant/ does not fold
   into the full build — Fork check's ctest runs it from the top level; full-build ctest goes
   16/16 → 17/17).

## File-by-file changes

| File | Change | ~Lines |
| --- | --- | --- |
| `quant/c3_qg64a.hpp` | new: both affine formats, shared core, expert-bytes helpers | +200 |
| `quant/c3_qg64a_test.cpp` | new: the ctest cases of Decision 9 | +300 |
| `quant/c3_q4g32.hpp` | dtype codes, footprints, group-byte constants, append tier, parse variant | +35 |
| `quant/c3_quantize.cpp` | `--expert-dtype`, dtype-aware gates, 6 buckets, dtype_name, RMS + 23-row tables, help | +100 |
| `c3_main.cpp` | parse switch, f32_vec_entry branches, dtype_name, GPU refusal message | +25 |
| `engine/src/cascade3/CMakeLists.txt` | `c3_qg64a_test` target + ctest entry | +8 |
| `docs/CASCADE3.md` | section "Smaller routed experts: the quality cost" | +65 |

Total ≈ 730 raw. Per requirements.md Open Question 1's default, split into two stacked PRs:
slice 1 ≈ 540 (header + test + container + CMake), slice 2 ≈ 190 plus the measured numbers and docs.

## Validation plan (this sandbox, all CPU — the GPU stays untouched)

Long runs go detached (`nohup … > .scratch/<name>.log 2>&1 &`), logs and artifacts under
`.scratch/`, polled across turns (turns are short); nothing model-sized outside `.scratch/`; scratch
cleaned before the PR.

1. **Fast, before any download:** standalone `quant/` CMake + CTest and the full
   `engine/src/cascade3` CPU CMake + CTest (`.venv/bin/cmake -S engine/src/cascade3 -B
   .scratch/build-c3 -G Ninja`), `python3 tools/check_no_ggml.py --sources` (0 problems), Docker
   CUDA compile (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, sm_89 and sm_120, compile-only —
   `c3_main.cpp` is shared engine code).
2. **Downloads** (nothing model-sized survives between tasks on this sandbox):
   `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` BF16 shards (~55 GB) into `.scratch/`, and the v1 pack
   `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` (19.51 GiB; verify sha256
   `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09` from docs/CASCADE3.md).
3. **Quantize x2 (detached, hours each):** `--keep-bf16-trunk --expert-dtype q3g64a` and
   `q2g64a`. Record: `--dry-run` bucket lines, measured file sizes in bytes, the worst-10 per-tensor
   RMS lists and the 23-row per-block tables per format.
4. **Dumps (the long pole):** 3 packs x the six `tools/cascade3_prompts/*-short.ids` through
   `--logits-dump --backend cpu`, serial (3-way concurrency thrashes the shared pack file — 001091's
   lesson), the same `--expert-cache-mb 16384` on every run so the comparisons are like-for-like;
   ~11-15 min a run at ~0.10-0.11 tok/s → ~5-7 h total. Check every dump is exactly 16,777,472
   bytes before comparing. Plus the France-check token file on each pack (tiny).
5. **Compare:** `python3 tools/cascade3_pack_compare.py base cand --json` for the 12 pairs; the
   overall row via the small driver that reuses the module's own `log_softmax` / `read_rows` (the
   `.scratch/overall.py` pattern from 001091 — the tool exposes aggregates + 5 worst only). Paste
   the JSONs. The France check: next-token argmax id 6993 = " Paris" on each pack.
6. **Docs + PR(s):** rebase onto `main`, fill `.github/pull_request_template.md` in order, list every
   command + machine + count, the "Not run" list (Metal build, any GPU run, `tools/check`), no
   speed/VRAM claims. If a format is bad (big KL), the docs table says so plainly — a bad result is
   a finished ticket.

## Implementation Notes (as the work lands)

- **Reviewer adjustments taken in.** (2) main `9b6932ba2` runs **18** full-build ctests (not 20 as
  the review note said, not 17 as this design estimated): 17 pre-existing + `c3_qg64a_test`.
  (3) the affine formats compute `q` against the **stored** FP16 min/scale (dequant-exact) — the
  reviewer's suggestion; it departs from Q4G32/Q8G32's q-from-float-scale canon on purpose and the
  docs section records one line on it. (4) downloads and both quantize runs went detached before
  the code was finished.
- **Measured pack bytes (sandbox, 2026-12-23):** Q3G64A 17,276,470,016 B (16.09 GiB), experts
  12,851,478,528 B (11.97 GiB); Q2G64A 13,604,619,008 B (12.67 GiB), experts 9,179,627,520 B
  (8.55 GiB); both exactly the design's arithmetic table.
- **Per-MoE-block relative RMS (dequantized vs source, 128 matrices pooled per block per role),
  from the quantize logs (`.scratch/quantize-q{3,2}.log`):**

  Q3G64A:

  ```
    block  up_proj      down_proj
     0     2.0272e-01   1.9343e-01
     1     1.9423e-01   1.9543e-01
     2     1.9352e-01   1.9459e-01
     3     1.9352e-01   1.9334e-01
     4     1.9353e-01   1.9306e-01
     5     1.9393e-01   1.9343e-01
     6     1.9365e-01   1.9349e-01
     7     1.9429e-01   1.9374e-01
     8     1.9433e-01   1.9357e-01
     9     1.9538e-01   1.9419e-01
    10     1.9405e-01   1.9356e-01
    11     1.9444e-01   1.9358e-01
    12     1.9511e-01   1.9393e-01
    13     1.9426e-01   1.9367e-01
    14     1.9398e-01   1.9341e-01
    15     1.9362e-01   1.9323e-01
    16     1.9320e-01   1.9304e-01
    17     1.9316e-01   1.9300e-01
    18     1.9309e-01   1.9284e-01
    19     1.9301e-01   1.9275e-01
    20     1.9316e-01   1.9285e-01
    21     1.9303e-01   1.9306e-01
    22     1.9298e-01   1.9409e-01
  ```

  Q2G64A:

  ```
    block  up_proj      down_proj
     0     4.8301e-01   4.5347e-01
     1     4.5499e-01   4.6125e-01
     2     4.5309e-01   4.5708e-01
     3     4.5315e-01   4.5323e-01
     4     4.5313e-01   4.5233e-01
     5     4.5404e-01   4.5300e-01
     6     4.5338e-01   4.5307e-01
     7     4.5488e-01   4.5365e-01
     8     4.5496e-01   4.5319e-01
     9     4.5743e-01   4.5463e-01
    10     4.5431e-01   4.5318e-01
    11     4.5522e-01   4.5322e-01
    12     4.5675e-01   4.5402e-01
    13     4.5476e-01   4.5340e-01
    14     4.5410e-01   4.5281e-01
    15     4.5327e-01   4.5241e-01
    16     4.5231e-01   4.5195e-01
    17     4.5220e-01   4.5185e-01
    18     4.5203e-01   4.5148e-01
    19     4.5185e-01   4.5127e-01
    20     4.5219e-01   4.5153e-01
    21     4.5189e-01   4.5204e-01
    22     4.5178e-01   4.5455e-01
  ```

  Read for part 2: at 3.5 bpw affine both roles sit at ~0.19-0.20 relative RMS, up marginally
  worse than down on average (block 0's up is the single worst at 0.203); at 2.5 bpw both roles
  sit at ~0.45-0.46, up again marginally worse. The two roles' errors are nearly identical, so
  the mixed-by-role format choice (part 2) will rest on the logits-level KL numbers more than on
  the per-role reconstruction gap.

- **Q4G32 per-block relative RMS (the reviewer's requested third table, run 2026-12-23 16:42Z
  finished 16:58Z, `.scratch/quantize-q4rms.log`, `.scratch/cascade3-q4g32-rms.c3q` deleted after
  extraction):**

  ```
    block  up_proj      down_proj
     0     1.0046e-01   9.7506e-02
     1     9.8117e-02   9.7149e-02
     2     9.7765e-02   9.7734e-02
     3     9.7750e-02   9.7653e-02
     4     9.7745e-02   9.7774e-02
     5     9.7992e-02   9.7957e-02
     6     9.7861e-02   9.8038e-02
     7     9.8211e-02   9.8058e-02
     8     9.8229e-02   9.7948e-02
     9     9.8844e-02   9.8233e-02
    10     9.8082e-02   9.7943e-02
    11     9.8312e-02   9.7883e-02
    12     9.8687e-02   9.8075e-02
    13     9.8205e-02   9.7925e-02
    14     9.8052e-02   9.7752e-02
    15     9.7841e-02   9.7645e-02
    16     9.7610e-02   9.7548e-02
    17     9.7584e-02   9.7522e-02
    18     9.7551e-02   9.7419e-02
    19     9.7505e-02   9.7365e-02
    20     9.7597e-02   9.7425e-02
    21     9.7519e-02   9.7535e-02
    22     9.7490e-02   9.8127e-02
  ```

  Read: Q4G32 sits at ~0.098 per block both roles — half Q3G64A's error and a quarter of Q2G64A's,
  tracking the bit rates; the worst-10 Q4G32 tensors are all up_proj at 1.02-1.04e-1 (the fixed
  bytes column prints 2,806,272 B per matrix). The affine formats' step is set by the group's
  actual min/max range (a uniform grid over the real weights), so their error is roughly 2x/4.6x
  Q4G32's — which is what the KL rows below then pay for.

- **First KL rows (teacher-forced CPU dumps, 64 positions each; baseline = the v1 Q4G32-experts
  pack; `tools/cascade3_pack_compare.py --json`; sandbox, 2026-12-23):**

  | pair | mean KL | p99 KL | max KL | top-1 agreement |
  | --- | --- | --- | --- | --- |
  | v1 -> q3, prose-01 | 0.2986 | 1.2758 | 1.3380 | 76.6% |
  | v1 -> q3, prose-02 | 0.1816 | 1.4755 | 2.6650 | 71.9% |
  | v1 -> q3, code-01 | 0.1287 | 0.6947 | 0.7722 | 82.8% |
  | v1 -> q2, prose-01 | 1.1582 | 4.8126 | 4.9832 | 53.1% |
  | v1 -> q2, prose-02 | 0.5943 | 3.3010 | 4.2190 | 56.2% |
  | v1 -> q2, code-01 | 0.5057 | 3.4660 | 5.1536 | 57.8% |

  **Early read (6 of 12 pairs; prose-01/02 + code-01 for both formats):** both affine formats cost
  far more than the Q8G32 trunk did (mean 0.0186, top-1 96.6%): Q3G64A lands at mean 0.13-0.30
  with 72-83% top-1 (code-01 the best of the three), and Q2G64A at mean 0.51-1.16 with 53-58% —
  the 2.5-bpw affine grid badly damages the routed experts. The reconstruction RMS ratio (0.098
  -> 0.19 -> 0.45) tracks it. This is the honest answer the ticket was built to produce: the
  affine min/max grid is a crude 3-bit/2-bit codebook for these weight distributions, which is
  exactly the case part 2's Lloyd-Max format addresses. The France check still passes on both
  (one strong-prior token is not sensitive evidence against a large KL).
- **c3_quantize stdout is block-buffered when redirected** — a detached run shows nothing until
  exit; monitor by output-file size. The Q3+Q2 pair ran concurrently in ~22 min (the shard loader
  streams; two processes share the 59 GB page cache fine) — the "hours each" estimate was wrong
  on this sandbox.
- **The worst-10 bytes column printed `0.00 B` (GiB-rounded)** in the finished runs' logs; fixed
  in code afterwards (`fix(cascade3): print the worst-10 RMS list's per-tensor bytes raw`) — the
  true per-matrix sizes are the known constants (Q3G64A up/down 2,182,656 B; Q2G64A 1,559,040 B).
- **Docker gotcha:** the CUDA devel image carries no cmake/ninja and `--rm` throws an apt install
  away — install the tools inside the same `docker run` that compiles.
- GPU idle policy held: nothing touched the GPU (nvidia-smi read once, 1.2/20.5 GiB used by
  another task).

- GCC 15 gotcha: intrinsics-bearing code must not put the body in a lambda inside a
  target-attributed function (001091). The affine core is scalar; keep it that way.
- Rebase collisions on `docs/CASCADE3.md` are common (several tickets add sections near the end);
  keep both sections in order and re-grep for conflict markers after resolving.
- The full cascade3 build does not fold `quant/` in — new quant tests register at the cascade3 top
  level (the `c3_q8g32_test` pattern).
- The harness's baseline dumps do not survive between tasks: all 18 short dumps are made fresh in
  step 4, the v1 pack among them.
- Keep `docs/CASCADE3.md` style: plain words, short sentences, measured numbers with their machine;
  mark the size table's predictions as arithmetic and replace them with the measured bytes.

## Learnings for the next agent

- The `.c3q` container is owned by `quant/c3_q4g32.hpp`: 24-byte header (`C3Q4`, version 1,
  group_size 32 pinned), 160-byte entries (128-byte name, rows, cols, offset, bytes, dtype @152,
  zero pad 153..159), 16-byte-aligned data. The dtype byte is the extension point; the strict parse
  is the v1 reader contract that Metal and shipped builds depend on for refusing what they do not
  know.
- All CPU pack roads (`PackSource`, `WeightSource::f32`'s pack branch, the CPU expert LRU) live in
  `c3_main.cpp`; container-level ctests are the unit-testable surface — the dump binary pins the
  real 52-block config (vocab 131072), so real-size pack ctests are infeasible in CI.
- CPU dump speed on the real pack: ~0.10-0.11 tok/s measured (PR #164, 001091 reruns) — serial runs,
  `--expert-cache-mb 16384`, ~11-15 min per 64-token dump; 18 dumps ≈ 5-7 h, span turns with
  detached runs.
- The BF16 shard download (~55 GB) and the pack re-download happen once per task; ~308 GB free, 62 GB
  host RAM on this sandbox.
