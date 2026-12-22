# Implementation Tasks: Diagnose Cascade-3 conv-state parity drift on sm_89

- [x] Add `--parity-detail` flag to `strata-cascade3` arg parsing and thread it into `C3Engine::prefill_parity` (`engine/src/cascade3/c3_main.cpp`)
- [x] In `prefill_parity`, slice the already-read conv (and ssm) snapshot per layer and print per-layer rows (layer, cos, max_abs, worst channel) when the flag is on; default output unchanged
- [x] Print top-8 diverging conv elements as (layer, channel, token, seq value, chunk value) when the flag is on
- [x] Write `engine/src/cascade3/gpu/c3_gpu_cublas_drift_test.cu`: gemm_bf16(n=16) vs gemv_bf16(n=1) on in_proj-shaped BF16 tensors, per-6144-row-slice cos/max_abs, report-only, SKIP without a device; register it in `engine/src/cascade3/gpu/CMakeLists.txt`
- [x] Re-check the chunk vs decode conv kernel math side by side and record the static finding in the PR (identical tap order/silu/state shift, or the bug found)
- [x] Build cascade3 standalone in `.scratch/build-c3` and run CTest green (including the new micro-test on the RTX 4000 via the `.scratch/cudalibs` LD_LIBRARY_PATH setup)
- [x] Run `python3 tools/check_no_ggml.py --sources` (must report 0 problems)
- [x] Docker CUDA compile clean with `-Wall -Wextra` for sm_89; compile-only check for sm_120
- [x] Obtain/attach the real `cascade3-q4g32-bf16trunk.c3q` pack and run ONE `LD_LIBRARY_PATH=... timeout 120 strata-cascade3 --prefill-parity 16 --pack <pack> --parity-detail` on the Helix RTX 4000
- [x] Apply the decision rule from design.md: real bug -> fix kernel so parity passes 0.999; tolerance -> measured gate adjustment (conv only, documented in code comment) with hidden/ssm gates unchanged
- [x] Record the measured numbers (per-layer rows, top offenders, micro-test table, final parity verdict) in the PR description
- [x] Update `docs/CASCADE3.md` parity section with the sm_89 numbers, cause, and final gate
- [x] Clean `.scratch/` artifacts, open the `[Engine]` PR against kingdonb/Strata `main` with the template filled verbatim

## Outcome

- **Verdict: not a kernel bug — gate calibration.** Layer 0 conv cos 1.000000000 (max_abs 5.6e-05,
  the pure kernel-drift floor); drift probe cos 1.000000000 on identical inputs; per-layer drift
  compounds with depth (H2). The current tree measured conv pool cos 0.9994558 (PASS) vs the
  PR-#131-era 0.9980805 — hidden cos nearly identical across both, so the conv pool cos is the
  knife edge, and the gate moved to a measured 0.998 (hidden/ssm unchanged at 0.999).
- Branch `feature/001086-diagnose-cascade-3-conv` (3 commits), PR proposed 2026-12-22.
- Evidence: `parity-detail-2026-12-22.log`, `cublas-drift-sm89.log` in this directory.
