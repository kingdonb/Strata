# Design: Cascade-3 Q-Tiled FlashAttention-2 Prefill (Br=4/8)

## Current state (read on main, `engine/src/cascade3/gpu/c3_gpu_engine.cu`)

`c3_gpu_attn_prefill_kernel` (lines 843–921) + launcher `c3_gpu_launch_attn_prefill`
(lines 199–213, inside the file's first anonymous namespace), called once per attention layer
per chunk from `C3GpuEngine::prefill_chunk` (line 2076):

- Grid `(kNKVHeads=2, n_tokens)`, block 512 threads = 16 warps (one warp per Q head `h` of the
  KV group), each lane holding 4 of head_dim=128.
- Shared memory `s_k[16][128]` + `s_v[16][128]` bf16 = 8 KiB; 16-KV-position tiles loaded
  cooperatively once for all 16 Q heads.
- Online softmax per warp: `m`, `l`, `a0..a3`; per tile a `__syncthreads()` pair around the
  load and the scoring.
- Chunks: `kC3GpuPrefillMaxTokens = 512` (scratch budget can lower it); the serve layer reads
  prompts in 512-token chunks. Tail chunks of any size 1..512 occur.

The cost: each of the 2·n_tokens CTAs reads its KV head's whole `[0..pos+t+1)` prefix — every
KV byte lands in VRAM reads ~n_tokens times per layer (≈8.7 GB/layer per chunk at pos=16K,
≈52 GB across 6 layers ≈ the measured 49.4 GiB; ~413 GB at 128K).

## Chosen design — Br query tokens per CTA (pure CUDA, zero extra VRAM)

Tile **Br consecutive chunk query tokens per CTA**. Grid becomes
`(kNKVHeads=2, ceil(n_tokens / Br))`; block stays 512 threads = 16 warps; SMEM stays 8 KiB.

- Kernel is templated on the tile height: `template <int kQTile> __global__ void
  c3_gpu_attn_prefill_tiled_kernel(...)`, explicitly instantiated for 4 and 8 so ptxas reports
  both. The launcher picks the shipped constant `kC3GpuAttnPrefillBr` (constexpr in the .cu).
- Per warp (Q head h), register-resident state for Br rows:
  `q[Br][4]`, `m[Br]`, `l[Br]`, `a[Br][4]` — Br·10 floats. Br=4 → 40 regs/lane; Br=8 → 80.
  At 512 threads the 64K-regs/SM budget allows ≤128 regs/thread (1 block/SM), so Br=4 fits with
  room for loop bookkeeping; Br=8 is the borderline case the ptxas report decides.
- **The row loop over accumulators MUST be `#pragma unroll`-ed** (compile-time trip count) so
  the `q/m/l/a` arrays index with immediate offsets — a dynamically indexed per-thread array
  would land in local memory (the exact hazard `tools/check_cuda_spills.py` exists for).
- KV tiles load once per CTA and score **all** Br rows in registers. Per tile: loop rows outer,
  kv inner (warp-uniform bounds — rows are warp-level, no divergence).

### Causal boundary — per-row clamped range, not -inf masking

Row `r` (token `t_base + r`, valid while `t_base + r < n_tokens`) sees
`[0, pos + t_base + r + 1)`. The block's KV loop runs to the group's largest visible prefix
`pos + t_last + 1` (`t_last = min(t_base + Br - 1, n_tokens - 1)`); inside each tile each row
iterates only `tk < min(tile_len, visible_len[r] - tile_start)`.

This is deliberate: masking with `s = -inf` before the max would produce
`expf(-inf - (-inf)) = NaN` on a row whose whole first tile were masked (impossible here —
tile 0 always contains kv 0, visible to every row — but fragile), and skipping masked kv
entirely keeps each row's processed KV sequence **identical in order and ops to the pre-change
kernel**, so the outputs are expected bit-exact, not merely close. Inactive tail rows
(`t_base + r >= n_tokens`) load no q, run no math, write no output.

### Traffic and expected effect

Per chunk per layer, KV reads drop by exactly Br: at pos=16K from ≈52 GB to ≈13 GB (Br=4) or
≈6.5 GB (Br=8). The end-to-end chunk slope shrinks proportionally to attention's share of it
(the +40 ms/1K slope also carries MoE expert PCIe H2D streaming that shares the same DRAM, so
report the measured end-to-end numbers rather than promising the full Br× on the slope).
CTAs per layer per chunk: 1024 → 256 (Br=4) / 128 (Br=8); on the 36-SM RTX 5060 Ti both still
fill the machine, and the kernel is bandwidth-bound at long context, which is the point.

### Launcher visibility (precedent: the sample parity test)

`c3_gpu_launch_attn_prefill` moves out of the anonymous namespace and is declared in
`c3_gpu_engine.hpp` — exactly how `c3_gpu_run_sample_kernels` was exposed for
`c3_gpu_sample_cuda_test.cu`. Its signature is unchanged, so `prefill_chunk`, the bridge and
`c3_main.cpp` are untouched.

## Parity test — `c3_gpu_attn_prefill_cuda_test.cu` (new, in `gpu/`)

Patterned on `c3_gpu_sample_cuda_test.cu`: links `c3_gpu_engine`, prints/skips cleanly with no
card (`cudaGetDeviceCount`), registered in `gpu/CMakeLists.txt` inside the CUDA-enabled block.

- The test TU carries a **frozen verbatim copy of the pre-change kernel** (clearly labeled as
  the parity reference) — production keeps only the tiled kernel, and the frozen copy is the
  definition of "same math" forever.
- Drives the public launcher (tiled) and its own frozen reference launch on identical synthetic
  inputs: BF16 cache + FP32 Q filled from a deterministic splitmix stream mapped to [-2, 2],
  `scale = c3_attn_softmax_scale()` (all public via `c3_gpu_engine.hpp`).
- Cases: pos ∈ {0, 63, 256, 4096, 16384} × n_tokens ∈ {1, 4, 5, 7, 8, 128, 511, 512} (the
  16384 case with capacity ≈ 17K exercises ~1K KV tiles; cache ≈ 17 MB/layer). Compare full
  outputs, assert max abs diff ≤ 1e-4 and print the observed max.
- Optional (not required): the CPU reference in `../attn/c3_attn_ref.hpp` as a second oracle.
  Kept out of scope to match the agreed validation.

## Br decision rule

1. Compile for sm_120 (chudmax's arch; the Docker default) with `-Xptxas=-v`; require
   STACK 0 / LOCAL 0.
2. Br=4 is the ship default (spill-free by register budget: 40 state + overhead ≤ ~96 regs).
3. If Br=8 also reports 0 spill, ship whichever is faster on chudmax in a same-day A/B at
   16K; if Br=8 spills or ties, ship Br=4 and leave Br=8 as a one-constant follow-up.

## Validation mapped to environments

| Check | Where | How |
|---|---|---|
| CPU ctest suites | this sandbox | `cmake -S engine/src/cascade3 -B build-c3 && cmake --build build-c3 -j && ctest --test-dir build-c3 --output-on-failure`; same for `engine/src/cascade3/gpu` |
| Cleanroom | this sandbox | `python3 tools/check_no_ggml.py --sources` → 0 problems |
| Whole check | this sandbox | `python3 tools/check` |
| CUDA compile + ptxas | this sandbox | `docker build -f engine/src/cascade3/docker/Dockerfile -t strata-cascade3:latest engine/src/cascade3` (needs no card); one-off `nvcc -Xptxas=-v` compile of the TU in a CUDA 13 devel container for the register table |
| GPU parity < 1e-4 | **chudmax** (docker GPU passthrough is blocked in this sandbox) | build with a toolkit, `ctest --test-dir build-c3-gpu` on the card |
| Long-context bench | **chudmax** (RTX 5060 Ti 16 GB, PCIe Gen3 x8) | same-day before/after: chunk ms + tok/s at ~1K, 8K, 16K (doc protocol adds 64K/120K); drift slope; decode sanity; note variance |

Facts for the implementer:

- This sandbox: docker works, images pull, **but `--gpus all` fails** (nvidia-container-cli
  BPF device-rule error) and no host nvcc exists — all card work goes to chudmax.
- chudmax arch is sm_120 (Blackwell); this sandbox's card is sm_89 but unreachable from
  containers; `CUDA_ARCHS` build-arg covers other families if ever needed.
- `tools/check_cuda_spills.py` gates the main engine's kernel libraries, not the standalone
  cascade3 tree — hence the manual `-Xptxas=-v` verification. Optionally run it against the
  built `libc3_gpu_engine.a` as belt-and-suspenders (it accepts any .a with cuobjdump).
- `check_no_ggml.py --sources` passes today (74 files with provenance wording, 0 problems).
- The upstream rule "build every backend a file touches" reduces to CUDA only here: the
  cascade3 gpu tree is CUDA + cuBLAS, no HIP/SYCL/Metal port exists.
- Docs: `docs/CASCADE3.md` item 4 in the optimization list describes this kernel; update it and
  the .cu/.hpp comments in the same PR, with the measured chudmax numbers (the repo rule: no
  claim without a measurement).
- PR discipline: fork only (`kingdonb/Strata`), `[Engine]` title, template filled verbatim and
  in order, `n/a — <reason>` (never bare `n/a`) for sections that don't apply, Draft until the
  chudmax parity + benchmarks are recorded.

## Alternatives considered (rejected)

- **Keep one-token-per-CTA and shrink work elsewhere** — does not touch the 512× redundancy;
  the drift is the redundancy.
- **Tensor-core / WMMA Q·K^T tiles (m16n8k16) or cp.async staging** — faster still in theory,
  but a rewrite of the math path (bf16 tensor-core accumulation order changes rounding), well
  past the agreed "same online-softmax math, zero extra VRAM" scope, and harder to prove
  bit-close. Rejected for this ticket; the tiled scalar kernel keeps per-warp FP32 math.
- **Staging Q tiles in shared memory** — q is read once per (head, token) either way; registers
  hold it fine at Br=4/8. Adds SMEM pressure for no traffic win.
- **Split-K across the chunk (FlashDecoding-style) for prefill** — the split-K decode kernel
  already covers decode; prefill chunks would need a second reduction kernel and a scratch
  buffer. The Q-tile removes the redundancy with one kernel and zero buffers.
