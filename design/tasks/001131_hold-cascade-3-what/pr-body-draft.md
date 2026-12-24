# PR body draft (coordinator: paste into the PR, title below)

**Title:** `[Engine] Cascade-3: measure what limits the prefill attention kernel (no kernel change)`

**Branch:** `feature/001131-measure-what-limits-the` (based on `origin/main` `10adfa2c4`; diff is `docs/CASCADE3.md` +80 lines, nothing else)

---

## Problem and result

Two readings of what limits the Cascade-3 chunked-prefill attention kernel
(`c3_gpu_attn_prefill_tiled_kernel<4>`) conflicted and neither was measured: "bandwidth-bound at
long context" (the tiling change's design sentence) against "limited inside the core" (0.57 GB of
K/V reads at position 4,096 and 2.18 GB at 16,384 over ~31/~117 ms ≈ 19 GB/s on a 280 GB/s card).
The next kernel ticket differs with the answer, so this ticket measured first and ships no kernel.

Result, on the Helix RTX 4000 SFF Ada (`sm_89`, driver 590.48.01, CUDA 13.0.2, ncu 2025.3.1.0):
**the kernel is limited inside the core — specifically waiting with too few warps (72 regs/thread
→ one block/SM, 16 of 48 warps resident) — not by memory.** Wrapping every K/V read into L1 (the
strongest possible memory fix, a throwaway twin kernel) saves only ~3%; DRAM is at ~0.05% of peak
for the launch's unique bytes (~7% even counting every L2 request); derived issue-slot occupancy
is ~36%, under the 70% instruction-diet gate. **Recommendation: raise occupancy (fewer registers
per thread or smaller blocks), not a taller tile and not fewer instructions per key.** Registers
on `sm_89` (never recorded before, 0 spills): height 4 → 72, height 8 → 128; `sm_120` reproduces
the earlier report (64 / 96). Full detail: the new `docs/CASCADE3.md` section "What limits the
attention kernel: measured (2026-12-24, no kernel change)".

Full-section ncu profiling is refused on this sandbox —
`ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM`
— enabling it needs an administrator; nothing on the host was changed. The measurement used ncu's
permission-free source metrics plus timed twin runs instead. Raw outputs are attached to the spec
task (not committed): `attachments/` on the helix-specs branch, task 001131.

## Related discussion

Helix spec task 001131 (owner approved 2026-12-23; reviewer-approved design). n/a — no GitHub
issue: docs-only measurement ticket, scope agreed in the Helix task.

## Scope and cleanroom

Single area: `docs/CASCADE3.md` only (the diff holds that file and nothing else; the shipped
kernel, launcher and all defaults are byte-for-byte unchanged). Cleanroom check:
`python3 tools/check_no_ggml.py --sources` → **0 problems** (73 files carry provenance wording).
Note: the run prints one pre-existing note on `main` ("terminal/tools/strata_tokenizer.py: listed
but gone... delete the entry") — present before this PR, left untouched. AI assistance (GLM
coding agent) produced the docs; every line was read and the checks were run by the agent on the
sandbox.

## Approach

Measure-first ticket per the approved spec: ptxas register rows for both always-compiled heights
at both arches; ncu source metrics for the two profiled launches (launch 31 = pos 4,096/512 tok,
launch 39 = pos 16,384/512 tok, verified by sector counts matching the traffic arithmetic); a
throwaway twin-timing harness (L2-wrapped and L1-wrapped K/V reads, 10 launches × 2 passes, every
value recorded) because the counters are permission-gated. The compatibility effect is nil: no
code, no defaults, no schema. No env-var soup, no speculative abstractions; the twin harness is
scratch, never committed.

## Validation

Machine for everything below: Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, AD104, 60 SMs by
datasheet), driver 590.48.01; builds inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` (CUDA 13.0.2),
runs on the sandbox host directly (rootless Docker cannot see the card).

**Passed:**
- `python3 tools/check_no_ggml.py --sources` → 0 problems (73 files carry provenance wording).
- `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 .scratch/attn-89/c3_gpu_attn_prefill_cuda_test` → **83 check(s), all passed, worst diff 0** (bit-exact vs the frozen pre-tiling reference), at `main` `10adfa2c4`'s tree.
- ptxas `--resource-usage` rows extracted from both builds (`.scratch/attn-89.log`, `.scratch/attn-120.log`): 4 rows, 0 spills each (sm_89 72/128, sm_120 64/96).
- ncu 2025.3.1.0 source metrics, one profile per launch (`-k c3_gpu_attn_prefill_tiled_kernel -s 31 -c 1`, then `-s 39`): sectors×32 B = 0.587 GB / 2.198 GB against predicted 0.57 / 2.18 GB; warp instructions 4.884 G / 18.668 G (ratio 3.82×).
- Twin timing (throwaway harness, never committed): shipped 114.8 ms mean vs twin-L2 113.7 (−1.0%) and twin-L1 111.7 (−2.7%) at pos 16,384; 30.6 / 29.5 / 29.3 ms at pos 4,096; 20 launches per row; shipped ratio 16,384/4,096 = 3.75× (predicted 3.8×).
- Reads-not-dropped check: twin warp-instruction counts within ±1% of shipped (18.685 G / 18.549 G vs 18.668 G), L2 sector counts identical.
- Clocks during measurement: SM 1,860 of 3,105 MHz, mem 6,801 of 7,001 MHz, 68 W drawn (the ~70 W envelope).

**Failed:**
- Full-section ncu profile (Occupancy, SpeedOfLight, SchedulerStats, WarpStateStats,
  InstructionStats, MemoryWorkloadAnalysis + Tables) — `ERR_NVGPUCTRPERM` (word-for-word message
  in the docs section). Expected in this sandbox; the fallback measurements above replace it.

**Not run:**
- The permission-gated profiled counters (issue-slot %, stall shares, L2 hit rate, Mem Busy / Max
  Bandwidth / Mem Pipes Busy) — refused as above; issue-busy ~36% is derived arithmetic (measured
  time and clock against datasheet throughput), not a counter.
- `sm_120` execution — build was compile-only by design (the sandbox card is `sm_89`; profiling
  `sm_120` binaries on it would measure the wrong arch).
- Metal build, the real 30B pack (no model downloaded — the test runs on a synthetic cache), the
  RTX 5060 Ti / `chudmax`, height-8 execution (only the shipped height 4 ran), the KV-quant
  kernels, and `tools/check --only py-tests` (no Python is touched; the fork-check workflow runs
  it).

## Quality and parity

n/a — no model math or kernels changed (docs-only). The engine's own GPU parity test
(`c3_gpu_attn_prefill_cuda_test`) was re-run green under the measurement setup: 83 checks, max
abs diff 0.

## Limits

The per-scheduler stall mix and the profiled occupancy counters are unknown until an
administrator enables GPU performance counters; the verdict rests on the twin timing (memory
ruled out), the derived issue arithmetic (~36%, row-2 gate at 70%), and the register arithmetic
(16/48 warps). The conclusion is for `sm_89` on this card only — the `sm_120` numbers here are
compile-time register shapes, not behavior. Any follow-up kernel change (occupancy-raising) must
run the full gates: Golden-36 KLD/top-1 and greedy/speculative parity.
