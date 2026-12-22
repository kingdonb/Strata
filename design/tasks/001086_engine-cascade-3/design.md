# Design: Diagnose Cascade-3 conv-state parity drift on sm_89

## How the two paths differ (all on one stream, same weights)

```
Path A (sequential)          Path B (chunked, n=16 -> ONE chunk)
-------------------------    -----------------------------------------
decode_step per token        prefill_chunk(all 16 tokens)
  f32->bf16 x                  f32->bf16 x (whole chunk)
  gemv_bf16(in_proj, n=1)      gemm_bf16(in_proj, n=16)      <-- different cuBLAS kernel
  conv_decode_kernel           conv_chunk_kernel             <-- identical math (static)
  dt/ssm/gated-norm kernels    dt/ssm/gated-norm batch kernels
  gemv_bf16(out_proj)          gemm_bf16(out_proj)
  -> conv_state[t] = (x[t-2],x[t-1],x[t])  -> conv_state after last token, same shape
```

`conv_state` per layer = 6144 channels x 3 = 18,432 floats holding the **raw xBC in_proj
outputs** of the last 3 tokens (the conv tap window's x_new values, NOT post-conv). The
parity gate compares all 24 layers' pools in one cos against 0.999
(`c3_main.cpp` `prefill_parity`, `pass = ... && cos_conv >= 0.999 ...`).

## Why conv is the most sensitive comparison

- Its content is one GEMM/GEMV's raw output — every FP32 accumulation-order difference in
  in_proj lands in it directly.
- Only 3 tokens' worth, so there is no averaging or decay damping (the SSM state, which
  PASSED, multiplies old state by `decay < 1` every token).
- The two paths' x_norm inputs already differ slightly (trajectory drift from ALL the
  chunk-vs-step GEMV/GEMM pairs in earlier blocks), so the conv delta =
  in_proj GEMM-vs-GEMV kernel drift on near-identical inputs + trajectory drift.
- A pool-wide cos also mixes layers with very different state norms: layers whose last-3
  xBC is small-magnitude or highly collinear drag the pool cos down even when the
  per-element drift is ULP-scale.

This explains the observed ordering (hidden 0.99986 > ssm >= 0.999 > conv 0.99808) and
why argmax + 8/8 continuation still MATCH: the drift is far below functional significance.

## Hypotheses and how the evidence separates them

| # | Hypothesis | Evidence that confirms/kills it |
| --- | --- | --- |
| H1 | cuBLAS GEMM(n=16) vs GEMV(n=1) FP32 accumulation drift on sm_89, amplified by small/collinear conv-state norms | Micro-test (identical inputs) shows the SAME 1e-3-scale cos deficit; per-layer parity deltas flat across depth |
| H2 | Trajectory drift compounding through 24 blocks dominates | Per-layer conv cos degrades monotonically with layer depth; micro-test drift alone is much smaller than observed |
| H3 | Real bug in `c3_gpu_conv_chunk_kernel` (write order, off-by-one, uninitialized state) | Static read says identical math; a per-layer/top-offender dump would show one layer or one channel region wildly off (cos near 0 / huge max_abs), not ULP-scale spread. Kill with the micro-test + a CPU unit check of chunk-kernel math vs decode-kernel math on synthetic inputs if the dump looks pathological |
| H4 | Kernel selection difference between CUDA 13.0.2 (sm_89) and 13.0 (sm_120) heuristics | Micro-test run on both archs (owner/chudmax for sm_120); same wrapper, different default kernels |

Expected outcome (labeled inference): H1, possibly with a mild H2 contribution — both
binaries failing identically on the pre-existing code plus all functional outputs
matching is a tolerance signature. The work below makes it a measurement, not a guess.

## Key decisions

1. **Per-layer breakdown is host-side only** — `c3_gpu_bridge_debug_read_states` already
   returns the whole conv/ssm pool; slice it per layer (18,432 floats each) in
   `prefill_parity` and reuse the existing `row()` math. No new GPU plumbing, no kernel
   changes for the diagnostic itself.
2. **Opt-in flag `--parity-detail`** in `c3_main.cpp` arg parsing; default output stays
   byte-identical so existing scripts/CI logs are untouched. With the flag: per-layer conv
   (and ssm, cheap and symmetric) rows + top-N offenders `(layer, channel, t, seq, chunk)`
   for the conv row (N ~ 8).
3. **Micro-test `c3_gpu_cublas_drift_test.cu`** in `engine/src/cascade3/gpu/`, following
   the existing `c3_gpu_sample_cuda_test.cu` shape (own executable, `add_test`, runs only
   when CUDA is on). It allocates a realistic in_proj (10,304 x 2,688 BF16, unit-scale
   random) and X (16 x 2,688), runs `gemm_bf16` n=16 and `gemv_bf16` per row, and prints
   per-6144-row-slice ("layer-like") cos/max_abs for the last-3-row xBC columns. It
   asserts nothing at first (report-only) so it can't flake; the measured table goes in
   the PR. Guard: exits with SKIP when no device, like the sibling tests.
4. **Decision rule** (follows the user's framing):
   - Evidence shows a real defect (H3-style signature, or the chunk kernel's state
     provably differs from 16 sequential decode-kernel applications on identical inputs)
     -> fix the kernel cleanly, parity must go green at the existing 0.999 gate.
   - Evidence shows tolerance (H1/H2/H4) -> adjust the gate honestly: preferred form is a
     documented conv threshold derived from the measured pure-drift margin (pool-level
     and/or worst-layer), stated in code comment + `docs/CASCADE3.md` with the sm_89 and
     sm_120 numbers; hidden/ssm gates stay at 0.999. Never loosen silently.
5. **Validation harness (Helix policy)** — compile in
   `docker run --rm -v /home/retro/work/Strata:/w -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04`
   with `-DCMAKE_CUDA_ARCHITECTURES=89` (plus a compile-only check for 120); copy binary
   + `libcudart/cublas/cublasLt.so.13*` + `libstdc++.so.6*` into `.scratch/cudalibs/`;
   run on the host with
   `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 ./.scratch/cudalibs/strata-cascade3 --prefill-parity 16 --pack <pack> --parity-detail`
   (`/dev/nvidia0` is directly reachable; `--gpus all` fails under rootless Docker).
   CPU validation: standalone CMake+CTest under `.scratch/build-c3`, and
   `python3 tools/check_no_ggml.py --sources` must report 0 problems.
6. **Cleanroom**: any kernel change lives in `engine/src/cascade3/` only; no ggml/llama.cpp
   patterns; scratch under `.scratch/`, cleaned before commit.

## Codebase notes for the implementer

- Dims (`mamba2/c3_mamba2_ref.hpp`): `kDInner=4096, kXBC=6144, kInProjRows=10304,
  kDConv=4, kConvStatePerSlot=18432`; 52-block pattern `MEMEM*E...` = **23** Mamba + 3
  Attn + 26 E-blocks' worth of letters (23 MoE + 3 attn ride the same pattern; num_mamba
  comes from `parse_c3_pattern`, which takes an `err` out-param).
- The chunk conv kernel reads `ip[t * kInProjRows + kDInner + c]`; the decode kernel gets
  `ip + kDInner` (n=1 row). Same layout — verify this stays true in both if either moves.
- `prefill_parity` prints via `std::printf("[c3] parity: ...")`; keep that prefix style.
- The parity gate constants are inline in the `pass =` expression; if the gate changes,
  keep the printed "gates:" line in sync with reality.
- PR rules: title starts `[Engine]`, push to kingdonb/Strata only, fill the PR template
  verbatim, mark static-analysis findings as such until measured.

## Implementation notes (measured 2026-12-22, Helix RTX 4000 SFF Ada)

- **The failure did not reproduce on the current tree.** The one GPU run (`--prefill-parity 16
  --pack <19.51 GiB .c3q> --parity-detail`, exit 0 PASS) measured conv pool cos **0.9994558**
  against the then-0.999 gate, vs the PR-#131-era **0.9980805**. Hidden cos agrees across both
  (0.999862 vs 0.9998607) - same drift level; the conv pool cos is the knife-edge quantity.
- **Layer 0 is the bug discriminator and it is clean**: conv cos 1.000000000, max_abs 5.6e-05
  (= the micro-test's pure kernel-drift floor). No write-order bug, no off-by-one, no
  uninitialized state. The per-layer cos degrades with depth (worst ~0.9980-0.9983 mid-trunk) -
  the compounded trajectory drift, H2. Top offenders are all x-region in_proj channels
  (tokens 13-15), with sign flips at depth (e.g. l21 ch1863: seq 0.585 vs chunk -0.241).
- **Micro-test numbers** (`c3_gpu_cublas_drift_test`, sm_89, CUDA 13.0.2): pure gemm_bf16(n=16)
  vs gemv_bf16(n=1) on identical in_proj-shaped BF16 inputs - pool cos 1.000000000 (9 decimals),
  max_abs 2.3e-05, mean_abs 2.6e-06. H1 (pure kernel drift) rejected as the cause; the observed
  state drift comes from the paths' standing tolerance compounded through 52 blocks.
- **Gate decision applied**: conv pool gate 0.998 (code comment cites the two measured pool
  values + the functional checks), hidden/ssm stay 0.999, argmax/continuation equality
  unchanged; the printed "gates:" line updated. Full write-up in `docs/CASCADE3.md` section
  "The `--prefill-parity` conv gate and the sm_89 drift (2026-12-22)".
- **Gotchas hit along the way**:
  - The venv cmake needs `PATH="$PWD/.venv/bin:$PATH"` to find the venv ninja.
  - A fresh `nvidia/cuda:13.0.2-devel-ubuntu24.04` container needs BOTH `cmake` and
    `ninja-build` installed before `cmake --build` (an apt run that installs only
    ninja-build leaves `cmake: not found` - and a swallowed error makes the stale binary
    look fresh; verify binary mtimes before copying into `.scratch/cudalibs/`).
  - `parse_c3_pattern` takes a trailing `std::string& err`; `CUDA_VERSION` is not defined
    by `cuda_runtime.h` - use `CUDART_VERSION`.
  - The drift probe's gemv side returns ONE row per call; do not index the buffer as if it
    held all 16 rows (first version read OOB and reported cos 1.0 on zeros - caught because
    `seq 0` offenders were absurd).
  - The `.c3q` pack downloads from HF at ~114 MB/s (19.51 GiB in ~3 min); 20,948,321,024
    bytes exactly.
- Evidence files: `parity-detail-2026-12-22.log` (this task's helix-specs dir) holds the full
  parity run output; the drift table is in the PR description.
