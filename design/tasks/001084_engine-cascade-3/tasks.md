# Implementation Tasks: Coalesced Warp-Per-Row Float4 Mamba-2 SSM Decode Kernel

## Kernel

- [x] In `engine/src/cascade3/mamba2/c3_mamba2_cuda.cuh`: replace the body of
      `c3_mamba2_ssm_decode_kernel` with the warp-per-row float4 version (128 threads/block
      = 4 rows, grid `kDInner / 4` = 1024; lane owns 4 consecutive state floats via float4;
      per-component `fmaf(dt_h * x, bv, dec * st)`; coalesced state load/store; warp-only
      `__shfl_down_sync` reduction; lane 0 writes `y[row] = p + d_skip[h] * x`); add the
      geometry `static_assert`s and update the header comment block.
- [x] Add inline `c3_mamba2_ssm_decode_launch(...)` in the same file: 16-byte alignment
      check of `conv_out` and `ssm_state` (return `cudaErrorInvalidValue` on failure), then
      the launch with the fixed geometry and `return cudaGetLastError();`.
- [x] Update call site 1: `c3_mamba2_decode_device` (same `.cuh`, ~L244-250) to use the
      launch helper.
- [x] Update call site 2: `C3GpuEngine::decode_step`, `BlockKind::MAMBA2` branch
      (`engine/src/cascade3/gpu/c3_gpu_engine.cu:1398-1400`) to use the launch helper.

## Bonus (optional, only after the kernel work is green)

- [x] Add the fifth parameter `__nv_bfloat16* y_bf16` (may be null) to
      `c3_mamba2_gated_norm_kernel` (declaration, definition, both call sites) writing
      `__float2bfloat16(y[i])` after the FP32 in-place write; include `<cuda_bf16.h>`.
- [x] In `c3_gpu_engine.cu` `decode_step`: pass `d_vec_bf16_` from the norm kernel and drop
      the separate `c3_gpu_launch_f32_to_bf16(y, d_vec_bf16_, D::kDInner, stream)` launch;
      `c3_mamba2_decode_device` passes `nullptr`.

## Validation

- [x] CPU: build + run the Cascade-3 CPU sweep in the Docker image — all 11 c3_*_test
      binaries pass (attn_ref, config, e2e, forward, gpu_lru, mamba2_ref, memory_plan,
      moe_ref, safetensors, serve_proto, weights_spec); CPU reference untouched.
- [x] Cleanroom: `python tools/check_no_ggml.py --sources` → 0 problems (74 files carry
      provenance wording, 0 problems).
- [x] CUDA compile: Docker image build for sm_120 — exit 0, 0 warnings from the change
      (the 15 log warnings are pre-existing `c3_forward.hpp:168` unused-variable noise,
      untouched by this PR); second build with `--build-arg CUDA_ARCHS="75;80;86;89;120"`
      also clean.
- [~] GPU parity (chudmax, ad-hoc run-and-discard harness): previous kernel body vs new
      kernel on random + edge inputs — max |Δy| < 1e-5 and max |Δstate| < 1e-5; record the
      bitwise-state observation in the PR.
- [ ] Benchmarks (chudmax): decode tok/s old vs new across multiple interleaved runs,
      decode and prefill both reported; do not merge if not faster.

## PR

- [ ] Open the pull request against **kingdonb/Strata** (never upstream Niko1221/Strata),
      title `[Engine] …`, body filling `.github/pull_request_template.md` verbatim;
      bandwidth-waste figures labeled as static analysis, chudmax numbers as measurements.
