# Requirements: Diagnose Cascade-3 conv-state parity drift on sm_89

## Background

During PR #131 GPU validation on the Helix RTX 4000 SFF Ada (sm_89, CUDA 13.0.2, real
`cascade3-q4g32-bf16trunk.c3q` pack), BOTH the pristine baseline and the post-change
binaries exited rc=1 on `strata-cascade3 --prefill-parity 16`:

- argmax MATCH, 8/8 greedy continuation MATCH
- hidden cos 0.999862 (PASS), ssm cos >= 0.999 (PASS)
- **conv cos = 0.9980805 (FAIL, gate is >= 0.999)**

The same run passed the conv gate on `chudmax` (RTX 5060 Ti, sm_120), so the drift is
arch-dependent (cuBLAS picks different GEMM/GEMV kernels per arch) and pre-existing, not
caused by the change under test. The task: find the cause with measurements, then either
fix a real bug or adjust the parity gate honestly with evidence.

## Code facts established by static analysis (this planning pass)

- The parity tool is `C3Engine::prefill_parity()` in `engine/src/cascade3/c3_main.cpp`
  (~L2580). Path A = one `decode_step` per token; Path B = `prefill_chunk` (n=16 fits in
  one chunk, `kC3ServePrefillChunk = 512`). It compares the FULL conv pool
  (`num_mamba` x 18,432 floats = 24 layers x 6144 channels x 3) in ONE cos, gate
  hardcoded `cos_conv >= 0.999`.
- `conv_state` holds the RAW in_proj xBC values (pre-conv, post-in_proj) of the last 3
  tokens — no accumulation, no decay damping. It is the most numerically sensitive state:
  SSM state (cos PASSED) damps drift via `decay`; conv state does not.
- Sequential in_proj = `C3GpuBlas::gemv_bf16` (cuBLAS `cublasGemmEx`, n=1); chunked
  in_proj = `gemm_bf16` (same wrapper, n=16). Both BF16 x BF16 with
  `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT` (`engine/src/cascade3/gpu/c3_gpu_engine.cu`
  ~L1320/L1345). Different n -> different cuBLAS kernel per arch -> different FP32
  accumulation order. The code already calls this "the engine's standing cuBLAS
  tolerance" (prefill_chunk doc comment).
- The conv kernels' math is identical: `c3_mamba2_conv_decode_kernel`
  (`mamba2/c3_mamba2_cuda.cuh` L139) vs `c3_gpu_conv_chunk_kernel`
  (`gpu/c3_gpu_engine.cu` L813) use the same tap order, the same silu, the same state
  shift; the chunk kernel keeps the window in registers and writes the state once after
  the last token. Each thread owns its channel's 3 state floats (no race). No off-by-one
  found by reading. This is unconfirmed static analysis until measured.

## User stories

1. As an engine maintainer validating a PR on the Helix RTX 4000 (sm_89), when
   `--prefill-parity 16` fails only the conv gate, I want the output to show WHERE the
   drift lives (which layer, which channel, how big) so I can tell a tolerance signature
   from a real bug in minutes, not days.
2. As the PR author, I need a measured isolation of the pure cuBLAS GEMM-vs-GEMV drift
   (identical inputs, n=16 vs n=1, in_proj shape) on sm_89, so the "tolerance, not bug"
   claim is backed by a number, not an argument.
3. As a reviewer, I want any gate change to be evidence-based: the PR must state the
   measured per-layer cause, the measured pure-drift number, and keep the gate able to
   catch real regressions (e.g. an actual uninitialized state or write-order bug produces
   a far larger delta than 1e-3-scale accumulation drift).

## Acceptance criteria

- [ ] `--prefill-parity` prints, for the conv (and ssm) rows, a per-layer breakdown
      (layer index, cos, max_abs, worst channel) behind an opt-in flag
      (e.g. `--parity-detail`); default output unchanged.
- [ ] With the flag on, the tool also prints the top-N diverging conv elements as
      (layer, channel, token-index, seq value, chunk value).
- [ ] A standalone CUDA micro-test (new `c3_gpu_cublas_drift_test.cu`, following the
      existing `c3_gpu_*_cuda_test.cu` pattern) measures `gemm_bf16(n=16)` vs
      `gemv_bf16(n=1)` on in_proj-shaped BF16 tensors and prints per-"layer-block"
      (6144-row slice) cos/max_abs on sm_89.
- [ ] ONE GPU `--prefill-parity 16` run on the Helix RTX 4000 with the real pack, flag
      on, produces the evidence; the numbers (per-layer rows, top offenders, micro-test)
      are recorded in the PR description.
- [ ] The outcome follows the decision rule in design.md:
      real bug -> clean fix + parity goes green; tolerance -> gate adjustment (pool
      and/or per-layer) with the measured justification, documented.
- [ ] Validation: cascade3 standalone CMake+CTest green (including the new micro-test),
      `python3 tools/check_no_ggml.py --sources` reports 0 problems, Docker CUDA compile
      clean with `-Wall -Wextra` for sm_89 (and compiles for sm_120).
- [ ] `docs/CASCADE3.md` parity section records the sm_89 numbers, the cause, and the
      (possibly new) gate.

## Out of scope

- Rewriting kernels to force bitwise GEMM==GEMV agreement (would cost prefill perf for
  no functional gain).
- Benchmark sweeps or chudmax runs from this sandbox (owner's hardware policy); the
  micro-test binary is built so the owner can run the same isolation on sm_120 with one
  command if wanted.
- `tools/check --only py-tests` and the full `tools/check` (fork policy: skipped for
  C++/CUDA-only Cascade-3 work in this sandbox).

## Open Questions

- Where should the implementer get the ~19.5 GiB `.c3q` pack for the one GPU run — is it
  still attached in the Helix filestore from the PR #131 validation, or should it be
  re-downloaded from HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`?
- If the cause is tolerance: do you prefer the gate loosened only for conv on sm_89
  (documented margin), or a per-layer worst-layer gate applied on all archs?
- Is a confirming `--prefill-parity 16` run on chudmax (sm_120) wanted as a follow-up by
  the owner, or is sm_89 evidence + static analysis sufficient to close this task?
