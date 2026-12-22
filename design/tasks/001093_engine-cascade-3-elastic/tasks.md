# Implementation Tasks: Cascade-3 Elastic Quantized KV Cache (Q8/FP8, 512K Context)

## Core quant + plan (CPU-only, no GPU needed)

- [x] Add `quant/c3_kv_quant.hpp`: `C3KvDtype` enum (BF16/Q8/FP8), `c3_kv_bytes_per_token()`
      (6144 / 3120 / 3120), quantized plane base helpers (data + scale, reusing the
      `c3_attn_kv_plane_base` formula shape), Q8 row encode/decode (symmetric int8, per-row
      fp16 scale, RNE, ±127), FP8 E4M3FN encode/decode bit math (per-row scale, saturating,
      host+device inline).
- [x] Add `quant/c3_kv_quant_test.cpp` + CMake registration: round-trip error bounds (q8 ≤
      1/127 of row max; fp8 envelope), exact E4M3 bit patterns on a value sweep (zero, subnormals,
      ±448, NaN bits), byte geometry pinned (3,120 B/token, 130 B/plane-token).
- [x] Extend `plan/c3_memory_plan.hpp`: `C3PlanInput.kv_bytes_per_token` (default 6144) and
      `kv_initial_tier` (0 = static); tier ladder helpers (`initial tier 16384`, next tier =
      `min(2×tier, ceiling)`); extend `c3_memory_plan_test.cpp` with tier math, elastic plan
      numbers and the new PLAN-line shapes.

## Engine: dtype plumbing + kernels

- [~] `gpu/c3_gpu_engine.hpp`: `C3GpuConfig` gains `kv_dtype` (default BF16) and `elastic_kv`
      (default false); engine members `kv_tier_`, `kv_ceiling_`, `kv_rate_`; public getters
      (`kv_dtype()`, `kv_tier()`, `kv_bytes_per_token()`); init sizes KV at the initial tier,
      tracks totals via `alloc_dev_` bookkeeping.
- [ ] Implement `ensure_kv_capacity_(slot, need, stream)` with the growth sequence from
      design §3 (new-KV alloc first → plane-prefix D2D copy → evict-all + free pool/old KV →
      pool realloc at the new tier → swap + log); call it from `decode_step_impl_`,
      `prefill_chunk` (replacing the L2416 check) and `restore_slot_kv_prefix`.
- [ ] Quantized append kernels (decode single-token + chunk): per-row max-abs reduce, scale,
      RNE quantize, store data + scale planes.
- [ ] Quantized decode kernels: split-K variant + small (≤ 256) variant, templated on the
      dtype decode (K scale folded into the score, V scale into the accumulator); launch-site
      dispatch by `cfg_.kv_dtype`; bf16 launch paths untouched.
- [ ] Quantized prefill tiled kernel (both Br heights): uint8 tiles + scale rows, same
      online-softmax and causal-cut shape as the bf16 twin; launcher dispatch.
- [ ] Dtype-aware `save_slot_kv_prefix` / `restore_slot_kv_prefix` (data + scale regions,
      per-plane chunk walk); growth-on-restore for `kv_pos > kv_tier_`.
- [ ] Bridge: `c3_gpu_bridge_kv_dtype`, `c3_gpu_bridge_kv_tier`, `c3_gpu_bridge_kv_bytes_per_token`.

## Snapshot cache + CLI

- [x] `c3_host_snap_cache.hpp`: `C3HostSnap.kv_dtype`, rate-parameterized
      `c3_host_snap_kv_bytes` / `c3_host_snap_bytes`, save validation against the snap's own
      rate, lookup rejects dtype mismatches; extend `c3_host_snap_cache_test.cpp`.
- [~] `c3_main.cpp`: `--kv-dtype bf16|q8|fp8` (default bf16; die on cpu backend or with
      `--prefill-parity`), `--elastic-kv on|off|auto` (default auto = on at `--ctx ≥ 65536`),
      `--ctx` ceiling 524288 with the trained-context log note, `compute_resident_slots` at
      the initial tier, PLAN/startup log lines (tier, ceiling, pool delta).

## Tests + validation

- [ ] Add `gpu/c3_gpu_kvq_cuda_test.cu` + CMake registration (skip-without-card shape):
      quant append → decode-split and prefill vs bf16-reference outputs on synthetic caches at
      4K/8K/16K/32K (cosine ≥ 0.999 q8 / ≥ 0.995 fp8, max-abs envelope); growth round-trip
      (decode across a tier boundary matches an un-grown run); restore-into-growth case.
- [ ] Standalone CMake + CTest for plan, quant, gpu, attn, snap cache — 100% pass.
- [ ] `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] Docker CUDA 13.0.2 compile (sm_89 + sm_120, `-Wall -Wextra`, 0 warnings) + ptxas
      spill report (0 spill) for the new kernels; per §4 of the guidelines, copy runtime libs
      and run the parity binary once on the Helix RTX 4000 SFF Ada (`timeout`-wrapped).
- [ ] `docs/CASCADE3.md`: flag table, tier/cost table, replace the "Plan KV for the full
      131072 tokens up front" note (L140), snapshot bytes note.
- [ ] Final review pass: confirm no edits to the bf16 kernels or the CPU reference cache, PR
      title `[Engine] …`, clean `.scratch/`; perf ABBA + default-flip decision left to the
      chudmax session (open questions 1, 3 in requirements.md).
