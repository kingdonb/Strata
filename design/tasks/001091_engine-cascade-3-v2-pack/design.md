# Design: Cascade-3 Q8G32 Trunk Quantization, Pack Side Only

## The format (from the spike, unchanged)

A row of `cols` weights splits into `cols/32` groups; every group is 34 bytes:
2 bytes FP16 scale (IEEE-754 binary16, low byte first, `c3_fp16_pack`/`c3_fp16_unpack`) +
32 symmetric signed int8 weights. `scale = max_abs/127` (0 when the group is all-zero);
`q = clamp(round(w/scale), -127, +127)`; dequant is `q * scale`; a stored `-128` dequants as
`-128 * scale`. Container dtype tag **3** (0=FP32, 1=BF16, 2=Q4G32, 3=Q8G32). Group size 32 —
the same width Q4G32 and the CUDA warps use, so every Cascade-3 projection width (2688, 4096,
256, 10304, 3712) divides.

## Key decisions

1. **The dtype tag lives in the container** (`quant/c3_q4g32.hpp`): `kC3Q4DtypeQ8G32 = 3` joins
   the existing unnamed enum, and `c3_q4g32_entry_data_bytes` gains the Q8G32 footprint
   (`rows * (cols/32) * 34`, 0 unless `cols % 32 == 0`). The container must stay self-contained
   (c3_q8g32.hpp includes c3_q4g32.hpp, never the reverse), so the 34-byte group size is a
   container constant (`kC3Q4Q8GroupBytes`) and c3_q8g32.hpp `static_assert`s its own
   `kC3Q8GroupBytes` equals it. The spike's duplicate `kC3Q4DtypeQ8G32` constexpr in
   c3_q8g32.hpp is removed (it would collide with the enum member).

2. **Strict v1 parse stays; the Q8G32-aware parse is added beside it.**
   `c3_q4g32_pack_entry_parse` keeps refusing `dtype > 2` — this is load-bearing:
   - `c3_q4g32_test.cpp:773` pins "dtype 3 fails" and must stay green untouched;
   - the Metal engine's pack reader (`c3_metal_engine.cpp:136`) and every already-shipped build
     call the strict parse, so a Q8G32 pack is refused there with the clear one-line dtype
     message — "a build that does not know a dtype refuses, never misreads", with **zero metal/
     edits**;
   - the refactor is a shared body with a max-dtype parameter: `c3_q4g32_pack_entry_parse`
     wraps it with Q4G32; the new `c3_q4g32_pack_entry_parse_q8` (name may differ) wraps it
     with Q8G32 and updates the message to "0=FP32, 1=BF16, 2=Q4G32, 3=Q8G32". Both refuse
     dtype ≥ 4.
   `c3_q4g32_pack_entry_append` (writer-side, used only by c3_quantize and the tests) is
   extended in place to accept dtype 3.

3. **`--q8-trunk` maps the existing trunk role to Q8G32.** `classify()` is unchanged; in the job
   loop the kTrunk role takes `kC3Q4DtypeQ8G32` when the flag is set (kExpertQ4 stays Q4G32,
   kExactFp32 stays FP32). The default (no flag) keeps the trunk Q4G32 and
   `--keep-bf16-trunk` keeps BF16 — both unchanged. The two flags are mutually exclusive
   (error, not silent precedence). The existing cols-%32 gate and the non-finite gate already
   cover Q8G32 tensors. `Stats` grows a fourth bucket; `dtype_name` and the summary print gain
   the Q8G32 case; the Q8G32 branch also accumulates per-tensor relative RMS
   `sqrt(sum(dq-w)^2 / sum(w^2))` (dq = dequantized, w = source) and prints the worst 10 Q8G32
   tensors at the end.

4. **CPU read = dequantize at load, no new CPU kernels.** All roads live in `c3_main.cpp`:
   - `PackSource::open` switches to the Q8G32-aware parse (this build knows 4 dtypes).
   - `PackSource::f32_plan` gains an explicit Q8G32 case (row bytes via c3_q8g32_row_bytes;
     `out_bytes = numel * 4`); its old fall-through must not see dtype 3.
   - `PackSource::f32_vec_entry` gains the Q8G32 branch: read the packed bytes, dequantize row
     by row (`c3_q8g32_dequant_row`) into the FP32 vector the CPU reference already consumes,
     set `trunk_dequant_ = true` (the existing banner picks it up). The AVX2 GEMV in the header
     stays **unwired** — nothing calls it in this ticket.
   - `WeightSource::f32` (the dump road) already routes to `f32_vec_entry`, so lm_head and the
     trunk projections load once `want_fp` opens: `want_fp` accepts the pack's fabricated Q8G32
     view (`dtype == UNKNOWN` and `dtype_name == "Q8G32"` from `PackSource::dtype_name`, which
     gains the case; the checkpoint road can never produce that name). The Q4G32-trunk dump
     refusal stays as it is.
   - **Embeddings:** the dump road reads the table as raw bits (`want_fp` + `bytes()`), which
     would misread packed bytes. When the entry is Q8G32, the embed branch instead dequantizes
     the whole table to FP32 at load (`src_.f32(...)`, `embed_elem_ = 4` — the F32-table road
     already exists) and never calls `bytes()` on it. Cost, stated honestly: the dump road's
     table is then 1.31 GiB FP32 host RAM instead of 0.66 GiB BF16 bits — an offline-tool cost
     only.
   - **The GPU pack serve road refuses Q8G32 with a clear line:** `bf16_plan` (and defensively
     `bf16_bytes_entry`, whose Q4G32 fall-through would miscompute row bytes) gains an explicit
     dtype-3 check: "this build's CUDA trunk upload reads BF16/FP32/Q4G32; Q8G32 arrives with
     the CUDA ticket". An error with the right message, never a misread. The checkpoint road's
     `gpu_want_fp` is untouched (packs never reach it).

5. **Spike re-read against today's main.** The spike predates PR #164; `c3_main.cpp`'s pack
   roads moved (bf16_plan/f32_plan, the trunk plan/upload split). The edits above are written
   against today's `main` shapes, not the spike's. The header comment is rewritten per Open
   Question 3's default: format spec + byte arithmetic, no unmeasured tok/s or residency
   predictions. The tested AVX2+F16C GEMV and the `-128` decode rule stay.

6. **Expected pack arithmetic (to be replaced by the measured numbers in the PR).** With
   embeddings included: BF16 bucket 4,388,536,320 B → Q8G32 4,388,536,320 × 8.5/16 =
   2,331,409,920 B (2.171 GiB); routed experts unchanged 15.39 GiB; exact FP32 0.03 GiB; total
   ≈ 17.6 GiB vs the v1 pack's 20,948,321,024 B. The quantizer's summary prints the exact
   buckets; the PR reports the measured file sizes in bytes beside the v1 pack's.

7. **ctest strategy.** The container-level tests go into the brought-over
   `quant/c3_q8g32_test.cpp` (no new binary):
   - the spike's four cases (constants, zero/edge rows incl. `-128`, round-trip + GEMV parity,
     size arithmetic);
   - a mixed-pack case in the `c3_q4g32_expert_test.cpp` style: write a small pack holding
     FP32 + BF16 + Q4G32 + Q8G32 entries through `c3_q4g32_pack_entry_append`, parse it with the
     Q8G32-aware parse (footprints, offsets, dtypes round-trip), read the Q8G32 tensor's bytes
     and dequantize back to the source floats; parse the same table with the strict parse and
     confirm it refuses dtype 3 with the clear message (v1 behaviour);
     a 0/1/2-only pack parses identically through both parses (v1 pack loads as before); a
     dtype-4 poke is refused by both with the clear message.
   A dump-binary ctest over a synthetic full-size pack is deliberately not attempted: the dump
   mode pins the real 52-block config (a valid pack is ~17.6 GB; the Fork check runner has
   neither the disk nor the 600 s/test budget for it). The CPU-path proof is the real-pack run
   (see the validation plan).

## File-by-file changes

| File | Change | ~Lines |
| --- | --- | --- |
| `quant/c3_q8g32.hpp` | new, from the spike; duplicate constant removed, comments rewritten | +220 |
| `quant/c3_q8g32_test.cpp` | new, from the spike + mixed-pack container cases | +190 |
| `quant/c3_q4g32.hpp` | enum + footprint case + append accepts 3 + parse split | +35 |
| `quant/c3_quantize.cpp` | `--q8-trunk`, stats/summary, rel-RMS worst-10, help text | +85 |
| `c3_main.cpp` | parse switch, f32_plan/bf16_plan cases, f32_vec_entry branch, want_fp, embed detour, dtype_name | +65 |
| `quant/CMakeLists.txt` | `c3_q8g32_test` target + ctest entry | +10 |
| `docs/CASCADE3.md` | short Q8G32 section: format, dtype 3, flag, measured sizes + quality numbers, "CUDA loader is the next ticket" | +30 |

Total ≈ 635 raw, but the two spike files (~380) are verbatim additions; net new writing ≈ 255.
Aim the PR under ~600 by keeping the docs section tight.

## Validation plan (this sandbox, all CPU — the GPU stays untouched)

Long runs go detached (`nohup … > .scratch/<name>.log 2>&1 &`), logs and artifacts under
`.scratch/`, polled across turns; nothing model-sized in `/tmp`; scratch cleaned before the PR.

1. **Fast, before any download:** standalone `quant/` CMake + CTest and the full
   `engine/src/cascade3` CPU CMake + CTest (`.venv/bin/cmake -S engine/src/cascade3 -B
   .scratch/build-c3 -G Ninja`), `python3 tools/check_no_ggml.py --sources` (0 problems), and
   the Docker CUDA compile (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, sm_89 and sm_120 arch flags,
   compile-only — c3_main.cpp is shared engine code).
2. **Downloads:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` BF16 shards (~55 GB) and the public
   v1 pack `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` (19.51 GiB; verify sha256
   `7078e81d…b09` from docs/CASCADE3.md).
3. **Quantize:** `c3_quantize <model-dir> --q8-trunk --out .scratch/cascade3-q8g32-trunk.c3q`
   (detached; hours, time unknown). Record: pack size in bytes, per-dtype buckets, trunk+lm_head
   bytes in each pack, worst-10 relative-RMS list.
4. **Dumps:** the six `tools/cascade3_prompts/*.ids` through `--logits-dump --backend cpu` on
   both packs (12 runs, ~4.5 h per pack at the measured 0.11 tok/s; run up to 4 in parallel —
   ~62 GB host RAM covers it), plus the small France-check token file. Q8G32 dump-road RAM note:
   ~0.65 GiB more than the v1 road (FP32 table).
5. **Compare:** `tools/cascade3_pack_compare.py` per pair (6) with `--json`, paste the table +
   JSON; aggregate an overall row; the France argmax check on both dumps (expect the same token,
   the " Paris" piece).
6. **PR:** rebase onto `main`, fill the template in order, list every command + machine + count,
   the "Not run" list (Metal build, GPU run of any kind, `tools/check`), and no speed/VRAM
   claims anywhere.

## Implementation Notes (as the work lands)

- Split into two PRs per the reviewer and guideline 6 (total diff ≈ 890 lines):
  **PR 1** = format + container dtype + tests (`c3_q8g32.hpp`, the `c3_q4g32.hpp` dtype work,
  `c3_q8g32_test.cpp`, both CMake registrations); **PR 2** = `--q8-trunk` + CPU read + docs +
  the numbers, stacked on PR 1, proposed only when every Done-when line has evidence.
- The full cascade3 build does **not** fold `quant/` in (`add_subdirectory(quant)` is a
  planned one-liner nobody pulled), so Fork check's ctest never ran the quant tests — not even
  the pre-existing `c3_q4g32_test`. Registered `c3_q8g32_test` at the cascade3 top level beside
  `c3_parallel_read_test` (the established pattern for subdir tests) so Fork check runs it:
  full-build ctest is now 16/16.
- GCC 15 gotcha: a lambda inside a `target("avx2,...")`-attributed function does **not**
  inherit the attribute — its body compiles as baseline ISA and the always_inline intrinsics
  fail with "target specific option mismatch". The spike's AVX2 GEMV used a lambda; converted
  to a small attributed helper (`c3_q8g32_dot_grp_`), matching `c3_q4g32_avx2.hpp`'s no-lambda
  shape. (The spike's 3/3 predates this toolchain.)
- Corrected arithmetic: 4,388,536,320 × 8.5/16 = **2,331,409,920** B (2.171 GiB) — an earlier
  draft said 2,330,786,170; the test pins the right number.
- Reviewer additions baked in: `--q8-trunk-no-embed` (12 lines, reversible decision), the
  embedding table always gets its own RMS row plus an embeddings-bytes line in the summary,
  and the KL table uses the `-short` prompt files (6 × 64 ids = 384 positions, ≈1 h per pack
  at 0.11 tok/s).
- Synthetic end-to-end check (scratch, not committed): a hand-written BF16 safetensors model
  dir through `c3_quantize` in all three modes (default unchanged; `--q8-trunk` → dtype 3 on
  disk; `--q8-trunk-no-embed` → BF16 table; conflict refused; RMS table right) and both packs
  through the real binary's pack reader (both parse, both fail at the same clear shape line —
  the tiny synth model cannot satisfy the real 52-block config).
- **The real-pack dump runs:** 3-way concurrent dumps thrash the shared pack file (load 10.7,
  ~40% CPU each, rows crawl) — serial runs with `--expert-cache-mb 16384` (up from 4096) hold
  ~0.10 tok/s per run and finish a 64-token dump in ~11-15 min. Same math either way (the
  dequant is per-read deterministic), so the KL numbers are unaffected by the cache size.
  Every `-short` dump is exactly 16,777,472 bytes; check sizes before comparing.
- **Rebase collisions on docs/CASCADE3.md are common** (main moves often; several tickets add
  sections near the end). When resolving, keep both sections in order and re-grep for conflict
  markers after the fact — a `git add` during a conflicted rebase can commit leftover markers
  (caught here by a post-commit grep and fixed with an amend before pushing).
- The measured KL table (v1 vs Q8G32-trunk, 384 positions): overall mean 0.0186, p99 0.1139,
  max 0.3373 (json-02 pos 4), top-1 96.6%; per-pair worst mean KL 0.0314 (json-02), best
  0.0055 (code-01). The compare tool exposes aggregates + 5 worst only — the overall row needs
  a small driver that reuses the module's own `log_softmax`/`read_rows` (see
  `.scratch/overall.py`).

## Learnings for the next agent

- The `.c3q` container is owned by `quant/c3_q4g32.hpp`: 24-byte header (`C3Q4`, version 1),
  160-byte entries (128-byte name, rows, cols, offset, bytes, dtype @152, zero pad 153..159),
  16-byte-aligned data. Version stays 1; the dtype byte is the extension point — the strict
  parse is the version-1 reader contract and other readers (Metal, shipped builds) depend on
  refusing what they do not know.
- All CPU pack roads (`PackSource`, `WeightSource`'s pack branch, `CpuEngine::load_pack`) live
  in `c3_main.cpp`, not in a header — container-level ctests are the unit-testable surface; the
  `--logits-dump` binary pins the real 52-block config (vocab 131072), so pack-road ctests at
  real size are infeasible in CI.
- The harness has two slices: the dump writer (`--logits-dump`, merged as PR #164) and the
  compare tool + prompt set (`tools/cascade3_pack_compare.py`, `tools/cascade3_prompts/`, task
  001111, not merged at spec time). Dump files: 256-byte header + one 256 KiB FP16 row per
  teacher-forced token; the token file's sha256 and the backend tag gate every comparison.
- Nothing model-related lives on this sandbox between tasks: the shards and packs are
  re-downloaded each time (HF: `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`,
  `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`). ~265 GB free, 62 GB host RAM.
- CPU dump speed on the real pack: 0.11 tok/s measured (PR #164) — size CPU measurements in tens
  of tokens except the harness's fixed prompt set, which is the one place the full cost is the
  point.
