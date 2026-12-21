# Requirements: Coalesced Warp-Per-Row Float4 Mamba-2 SSM Decode Kernel

## Problem

`c3_mamba2_ssm_decode_kernel` (`engine/src/cascade3/mamba2/c3_mamba2_cuda.cuh:155-176`) assigns
one thread per `(head, dim)` row (idx 0..4095) and loops `s = 0..127` over
`ssm_state[idx * 128 + s]`. Adjacent threads in a warp therefore read AND write addresses
512 bytes apart. Every warp memory instruction over the SSM state splits into ~32 separate
DRAM transactions for 128 bytes of useful data — completely uncoalesced.

The SSM state is 2 MiB per layer per slot (524,288 FP32), and Cascade-3 has 23 Mamba-2
blocks of 52, so each decoded token moves ~92 MiB of state traffic (46 MiB read + 46 MiB
write) through this kernel. At the current access pattern most of that bandwidth is wasted
(~8-16x — an estimate from static analysis, to be confirmed by measurement, not a measured
claim).

## User Stories

1. As a user running Cascade-3 on an NVIDIA GPU, I want the Mamba-2 SSM decode kernel to
   use fully coalesced state accesses, so tokens decode faster.
2. As a maintainer, I want the replacement to be parity-checked against the previous kernel
   (state and output within FP32 tolerance), so model outputs do not change.
3. As a maintainer, I want the bonus bf16 mirror in the gated-norm kernel, so 23 redundant
   f32→bf16 conversion launches per decode token disappear.

## Scope

- Replace `c3_mamba2_ssm_decode_kernel` in place (same name, same signature) with a
  warp-per-row float4 version; update both call sites.
- Bonus (optional, separate task): let `c3_mamba2_gated_norm_kernel` also write a
  `__nv_bfloat16` mirror of the normalized y for the GPU engine's out_proj.

## Non-Goals

- No changes to the CPU reference (`c3_mamba2_ref.hpp`) or any other engine family.
- No changes to the prefill chunk path (`c3_gpu_ssm_chunk_kernel` — a different kernel).
- No VRAM, buffer-layout, or dependency changes; zero extra VRAM.

## Acceptance Criteria

1. The SSM decode kernel launches 128 threads/block (4 warps = 4 `(head, dim)` rows per
   block), grid = `kDInner / 4` = 1024 blocks; geometry guarded by `static_assert`s.
2. Each lane (0..31) owns 4 consecutive state elements of its row via `float4`
   (`s_base = lane * 4`): coalesced `float4` load, per-component update
   `fmaf(dt_h * x, bv, dec * st)`, coalesced `float4` store. B and C rows are also loaded
   as `float4` (shared across all rows of the same group g, served from cache).
3. The C·h dot is reduced with warp-only `__shfl_down_sync` (offsets 16,8,4,2,1) — zero
   `__syncthreads()`. Lane 0 writes `y[idx] = p + d_skip[h] * x`.
4. Both call sites use the new launch: `c3_mamba2_decode_device` in
   `c3_mamba2_cuda.cuh` and `decode_step` `BlockKind::MAMBA2` in `c3_gpu_engine.cu`.
   `c3_mamba2_prefill_sequential_device` inherits the change via `decode_device`.
5. `float4` casts are guarded: a shared launch helper checks the 16-byte alignment of the
   state and conv_out bases and returns `cudaErrorInvalidValue` instead of faulting
   (all current buffers are `cudaMalloc`-aligned and row strides are 512-byte multiples).
6. CPU: every Cascade-3 CPU ctest target still passes (10/10 per the reference run); the
   CPU reference is untouched.
7. CUDA: the Cascade-3 Docker image builds with 0 warnings (sm_120), and the kernel change
   also compiles for the release arch set (`CUDA_ARCHS="75;80;86;89;120"`).
8. Cleanroom: `python tools/check_no_ggml.py --sources` reports 0 problems; no MMQ code.
9. GPU parity: a one-off harness runs the previous kernel vs the new kernel on random +
   edge inputs. MEASURED (RTX 4000 SFF Ada, sm_89, CUDA 13.0.2 — chudmax is not reachable
   from the sandbox): SSM state max |Δ| ≤ 3.8e-6 per step (≤ 2.7e-6 relative after 100
   accumulated steps); y within ~5 ulps on O(1) values — larger absolute differences only
   on synthetic canceling sums of ~1e3 magnitude (long-mem case: 6.1e-4, i.e. 5.5e-5 of the
   value scale) — the signature of FP32 summation reordering, the same class as the
   existing prefill-chunk kernel's different reduction order. State vs CPU reference:
   max |Δ| ≤ 3.8e-6 (bitwise where contraction matches, ~73-88% of elements).
10. Benchmarks: official numbers come from chudmax, which is NOT reachable from this
    sandbox (no DNS route). Measured instead on the sandbox's own RTX 4000 SFF Ada (sm_89,
    L2-resident working set — indicative, not official): per-launch old 46-67 µs vs new
    3.9-5.4 µs across repeats = 11.6x-16.2x per-launch speedup on the standalone kernel,
    matching the 8-16x static-analysis estimate. chudmax decode/prefill numbers remain a
    post-merge follow-up for whoever runs the official benchmarks.
11. Bonus (optional, separate checklist item): with the bf16 mirror enabled, the engine's
    Mamba-2 decode path performs no separate `c3_gpu_launch_f32_to_bf16(y, d_vec_bf16_, …)`
    launch, and its bf16 output is bit-identical to what the conversion kernel produced
    (both use `__float2bfloat16`, round-to-nearest-even).

## PR Rules

- Pull request goes to **kingdonb/Strata only**, title starts with `[Engine]`, body fills
  `.github/pull_request_template.md` verbatim. Never upstream (Niko1221/Strata).
- The bandwidth-waste figure is presented as unconfirmed static analysis; only measured
  chudmax numbers are presented as measurements.

## Open Questions

1. Parity harness: committed as a permanent test or ad hoc? RESOLVED during
   implementation: ad hoc run-and-discard (kept out of the repo per the no-unrequested-
   helpers rule); the full harness + results live in this task's design notes.
2. Policy: Golden-36 KLD vs parity + benchmarks? RESOLVED by the approver's original
   validation list (one quick GPU parity check + official benchmarks); no KLD run was
   requested. Flag in the PR that a same-weights old-vs-new greedy spot check on chudmax
   is a cheap extra assurance if wanted.
3. fma grouping / bitwise state? RESOLVED by measurement: the state is NOT bitwise-equal
   to the old kernel or the CPU reference under every contraction (73-88% of elements
   bitwise on sm_89, max |Δ| ≤ 3.8e-6); the <1e-5 tolerance gate is the operative one and
   passes everywhere.
