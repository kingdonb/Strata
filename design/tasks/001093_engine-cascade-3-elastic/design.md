# Design: Cascade-3 Elastic Quantized KV Cache (Q8/FP8, 512K Context)

## Current state (read on main, `engine/src/cascade3/`)

**Allocation** (`gpu/c3_gpu_engine.cu` L1437-1439): `d_kv_` is one flat BF16 buffer,
`slots × 6 layers × 2 (K,V) × 2 KV heads × cfg_.kv_capacity × 128` elements, allocated in
`init()` at the `--ctx` ceiling. `kv_pos_[slot]` tracks the written prefix. The expert pool
`d_expert_pool_` (`resident_slots_ × expert_bytes_`) is sized in `c3_main.cpp`
`compute_resident_slots` (L2883-2916) from `cudaMemGetInfo` **minus the full-ceiling KV**
(`KV_BYTES_PER_TOKEN × kv_cap_ × n_slots_`, L2894). Eviction is a relabel — the pinned store
`h_expert_store_` holds every expert, the pool is a read cache over it (`C3GpuExpertLru`).

**KV touchpoints** (all BF16 today, every one takes `capacity` as an argument):

| # | Site | Role |
|---|---|---|
| 1 | `c3_gpu_kv_append_bf16_kernel` (L397) + `c3_gpu_launch_kv_append` (L170) | decode append, 512 threads = 4 plane rows |
| 2 | `c3_gpu_kv_append_chunk_kernel` (L920) + `c3_gpu_launch_kv_append_chunk` (L226) | prefill append |
| 3 | `c3_gpu_attn_decode_split_kernel` (L1118) + reduce (L1213) | FlashDecoding decode, fires at `cache_pos > 256 && max_chunk_ ≥ 64` (L2023) |
| 4 | `c3_attn_decode_kernel` (`attn/c3_attn_cuda.cuh`, via `C3AttnDecodeArgs`, L2036) | small decode, `cache_pos ≤ 256` or squeezed scratch |
| 5 | `c3_gpu_attn_prefill_tiled_kernel` (L959) + `c3_gpu_launch_attn_prefill` (L1100) | Q-tiled FA2 prefill, Br=4/8 |
| 6 | `save_slot_kv_prefix` / `restore_slot_kv_prefix` (L1901-1944) | 24 plane memcpys to/from the host snap cache, `chunk = kv_pos × 256 B` |

**Host snap cache** (`c3_host_snap_cache.hpp`): `c3_host_snap_kv_bytes(kv_pos)` hardcodes
`plan::KV_BYTES_PER_TOKEN` (6144); chunks are "kv_pos × 256 B per plane"; `C3HostSnap` has no
dtype field (in-RAM only, never persisted — no compat surface beyond this task).

**Layout** (`attn/c3_attn_ref.hpp` L89-97): plane base
`((((slot·6 + layer)·2 + kv)·2 + head)·capacity)·128` elements; a `(kv_head, token)` run of
128 elements is contiguous — what the kernels' tiles walk. The CPU engine already grows its KV
dynamically (`c3_main.cpp` L755-759 `ensure_kv`); only the GPU path is flat.

**`C3KVDType`** (F32/BF16) is the CPU reference cache's element enum — do not extend it
(`C3KVCache::get` treats "not F32" as BF16; new values would be silently misread there).

## Chosen design

### 1. KV storage dtype + layout — one enum, two byte planes

New shared header `quant/c3_kv_quant.hpp` (host+device inline, std-only CPU side, follows the
`c3_q4g32.hpp` / `C3_ATTN_HD` pattern):

```cpp
enum class C3KvDtype : uint8_t { BF16 = 0, Q8 = 1, FP8 = 2 };   // engine's --kv-dtype
inline constexpr size_t c3_kv_bytes_per_token(C3KvDtype d);
```

Quantized layout keeps the existing plane enumeration; each of the 24 planes per slot splits
into two contiguous regions (both bases reuse the `c3_attn_kv_plane_base` formula):

- **data plane**: `capacity × 128` bytes — int8 (Q8) or E4M3FN bits (FP8), row = one token's
  128 elements, 128-B aligned rows (unchanged coalescing, tiles now `uint8[16][128]`).
- **scale plane**: `capacity` fp16 (uint16 bits) — one symmetric scale per token row.

Per token per plane: 128 B + 2 B = 130 B → **3,120 B/token/slot** (24 planes). vs 6,144 BF16.

- **Q8** (Q8_0-style): `s = max|row| / 127` (0 → `s = 1`), `q = RNE(v/s)` clamped to ±127.
  Decode: `float = q · s`. Per-element relative error ≤ 1/127 of the row max.
- **FP8** (E4M3FN: 1 sign, 4 exp bias 7, 3 mantissa; max ±448, subnormals, 0x7F/0xFF = NaN):
  `s = max|row| / 448`, saturating RNE encode. Own ~15-line bit-math encode/decode
  (`__host__ __device__`) — **not** `cuda_fp8.h`, so it compiles and runs identically on
  sm_80 through sm_120 and is cleanroom-verifiable bit by bit. Per-row scale (not per-head)
  keeps one dequant path and one layout for both dtypes.
- `bf16`: zero changes — the existing kernels and `save/restore` run exactly as today.

Scale folding math (the whole dequant cost): for the K dot product,
`q·(s·k_int) = s·(q·k_int)` — the per-token scale multiplies the **score** once, not the
128 elements; for V it multiplies the 4 accumulated elements per token. Two extra FLOPs per
element over bf16's convert.

### 2. Kernels — bf16 code frozen, quantized variants templated on the decode

Every existing kernel stays untouched (bf16 bit-parity guarantee). New variants in
`c3_gpu_engine.cu`, selected at the launch site by `cfg_.kv_dtype`:

- **Append** (decode: one block of 512 threads; prefill: one block per (token, plane-row),
  128 threads): each row's threads reduce `max|v|` (4 warp partials + shared reduce), compute
  `s`, quantize with RNE, store the row + scale. One extra `__syncthreads()` vs today.
- **Decode split** (`c3_gpu_kv_attn_decode_split_kernel<kKvQ>`): loads `uint8[16][128]`
  K/V tiles (**4 KiB SMEM total, half of bf16's 8 KiB**) + 16 fp16 scales per tile;
  `s_k[tk][lane]` reads become `kv_scale_k[tk] · decode(byte)`; the K scale folds into the
  score, the V scale into the accumulator term. The reduce kernel is unchanged (it reads
  partials, not the cache).
- **Small decode** (≤ 256 path): a quantized variant of the skeleton shape, kept in
  `c3_gpu_engine.cu` (`c3_attn_cuda.cuh` and `C3KVDType` stay CPU-reference-only).
- **Prefill tiled** (`c3_gpu_kv_attn_prefill_tiled_kernel<kKvQ>`, both Br heights): same tile
  substitution in the existing online-softmax loop; the causal-cut and launch logic are copied
  verbatim from the bf16 kernel's shape.
- `kKvQ ∈ {Q8, FP8}` is a compile-time template parameter; both instantiations exist so the
  ptxas report covers both.

### 3. Elastic tiers — grow by doubling, never lose a byte

`C3GpuConfig` gains `C3GpuKvDtype kv_dtype = BF16` and `bool elastic_kv = false`;
`cfg_.kv_capacity` becomes the **ceiling**. Engine members: `kv_tier_` (current allocation),
`kv_ceiling_`, `kv_rate_` (bytes/token from the dtype), plus `ensure_kv_capacity_(slot, need,
stream)` — called at the top of `decode_step_impl_` (`need = 1`), `prefill_chunk`
(`need = n_tokens`, replacing the L2416 capacity check) and `restore_slot_kv_prefix`
(`need = kv_pos`). Tiers: `16K` start, then `min(2 × tier, ceiling)`; when `elastic_kv` is
off, `kv_tier_ == kv_ceiling_` (today's behavior exactly).

Growth sequence (stream is quiescent between steps; single-threaded per stream — no new
threading, no barriers):

1. `cudaMalloc` the new KV buffers at `new_tier` **while the old ones and the pool are still
   live** — on failure return the error; nothing is lost, serving continues at the old tier.
2. Copy every slot's written prefix plane-by-plane (24 data + 24 scale memcpys per slot,
   D2D, exactly the snap cache's chunk walk) into the new buffers; `cudaStreamSynchronize`.
3. Evict all pool residents (LRU relabel — the pinned store keeps every expert), then
   `cudaFree` the old pool and the old KV buffers (update `vram_bytes_` accounting).
4. Re-run `compute_resident_slots`' arithmetic at the new tier (KV bytes grew by
   `(new − old) × kv_rate_`, pool shrinks by that delta over `expert_bytes_`); `cudaMalloc`
   the pool, `lru_.reset(count', total_experts_)`, retry downward if the alloc fails.
5. Swap pointers, `kv_tier_ = new_tier`, log:
   `[c3] kv tier 32768 → 65536 (kv 0.19 GiB, pool 2461 slots, +cpu-miss unchanged)`.

Failure modes: step 1 failure → clean request error (same as today's full-slot error). Step 4
degenerate (pool 0 slots) → loud log; routed-expert misses fail like today's
`resident_slots_ == 0` path (CPU-miss mode, when active at init, keeps serving). Growth past
the ceiling → `cudaErrorInvalidValue` (today's "slot is full").

`set_kv_pos` to a position above the tier needs no change — the next `decode_step`'s
`ensure` grows before appending, because the check is `kv_pos_ + need > kv_tier_`. Ring
entries (Mamba-2 device states + `kv_pos` ints) are untouched by growth. Hot experts re-stream
from the pinned store on demand after a growth (one PCIe pass per miss, the ordinary miss
path) — a growth costs the KV copy plus a cold pool, both one-time per tier crossing.

### 4. Plan, CLI, and startup logging

- `plan/c3_memory_plan.hpp`: `C3PlanInput` gains `kv_bytes_per_token` (default 6144) and
  `kv_initial_tier` (0 = static full-ceiling). `kv_bytes` uses the initial tier when set; the
  line gains `kv@tier N` + ceiling when elastic (new shapes pinned in the plan test).
- `c3_main.cpp`:
  - `--kv-dtype bf16|q8|fp8` (default `bf16`; `die()` on unknown or with `--backend cpu`;
    `die()` combined with `--prefill-parity`, which must stay an exact-reference tool).
  - `--elastic-kv on|off|auto` (default `auto`: on when `--ctx ≥ 65536`).
  - `--ctx` accepted to **524288**; `> 131072` logs the trained-context note and clamps to
    524288 (the NoPE/Mamba-2 ceiling argument is in the log line).
  - `compute_resident_slots` sizes KV at the **initial tier** when elastic is on (the pool
    gains the delta); the startup log prints the tier ladder's reachable ceiling for the
    current free VRAM.
- Bridge (`c3_gpu_bridge.cu`/`.hpp`): `c3_gpu_bridge_kv_dtype`, `c3_gpu_bridge_kv_tier`,
  `c3_gpu_bridge_kv_bytes_per_token` (the snap-cache bookkeeping and c3_main's rate plumbing
  read these).

### 5. Host snapshot cache sync (dependency PR #148)

`c3_host_snap_cache.hpp`: `C3HostSnap` gains `C3KvDtype kv_dtype`; `c3_host_snap_kv_bytes`
and `c3_host_snap_bytes` take the active rate (call sites pass the bridge getter; default
arg keeps the 6144 constant for any untouched caller). Per-plane chunk = data region
(`kv_pos × 128 B`) then scale region (`kv_pos × 2 B`) = `kv_pos × 130 B`; the 24-chunk order
is unchanged. `c3_host_snap_save` validates against the snap's own rate; **restore requires an
exact dtype match** (mismatch → `c3_host_snap_lookup` treats it as a miss, entry stays evictable).
Engine `save/restore_slot_kv_prefix` gains the scale regions in the same chunk walk and
`restore` calls `ensure_kv_capacity_` first when `kv_pos > kv_tier_`.

### Files touched

| File | Change |
|---|---|
| `quant/c3_kv_quant.hpp` (+test) | **new**: dtype enum, rates, plane bases, Q8/FP8 row encode/decode |
| `plan/c3_memory_plan.hpp` (+test) | `kv_bytes_per_token`, `kv_initial_tier`, line shapes, tier ladder |
| `gpu/c3_gpu_engine.{hpp,cu}` | config fields, tier members, `ensure_kv_capacity_`, quant append/decode/prefill kernels, dtype-aware save/restore, pool resize |
| `c3_gpu_bridge.{hpp,cu}` | 3 getters |
| `c3_host_snap_cache.hpp` (+test) | rate-parameterized bytes, dtype tag |
| `c3_main.cpp` | flags, ceiling clamp, tier-aware pool sizing, log lines |
| `gpu/CMakeLists.txt` | `c3_gpu_kvq_cuda_test` registration |
| `gpu/c3_gpu_kvq_cuda_test.cu` | **new**: quant append + decode-split + prefill parity vs bf16, growth test |
| `docs/CASCADE3.md` | flag table, tier table, L140 plan note |

## Decisions and rationale

- **Data+scale plane split** (not interleaved 130-B rows): keeps 128-B-aligned data rows so
  the kernels' tile loads and the snap cache's chunk memcpys stay simple; scales are 0.78%
  overhead.
- **Per-row scale for both q8 and fp8**: one layout, one kernel template, one CPU reference;
  fp8 needs no separate per-head scale to hit its accuracy envelope.
- **Own E4M3 bit math** instead of `cuda_fp8.h`: identical behavior sm_80→sm_120, no toolkit
  API-availability question, trivially cleanroom (spec-derived, testable bit-exact on CPU).
- **Growth allocates the new KV first, frees the pool last**: the only allocations that can
  fail happen before anything is destroyed; the worst failure leaves the engine at the old
  tier with all state intact.
- **Template on the decode, not on a cache-view abstraction**: the bf16 kernels remain
  bit-identical (frozen), the quantized variants are self-contained twins — no interface churn
  in a 2,833-line kernel file.
- **bf16 default in this task**: the flip to q8 is a one-word change gated on chudmax live
  verification, kept out of this PR per the repo's measured-claims rules.
- **512K ceiling raise**: mechanically safe (NoPE attention, unbounded Mamba-2 recurrence,
  `docs/CASCADE3.md` L70); quality beyond the trained 131072 is an empirical question the log
  note flags instead of silently blocking.

## Alternatives rejected

- **Interleaved `[128 int8 | fp16 scale]` rows**: breaks the 128-B row alignment every tile
  load relies on; rejected.
- **Pre-allocated max-tier KV with deferred commitment**: keeps the VRAM cost the task exists
  to remove; rejected.
- **Reusing `C3KVDType`/`C3KVCache` for quantized storage**: the CPU reference's "not F32 ⇒
  BF16" fallback would silently misread new enum values; the CPU reference stays bf16-only.
- **Pool bands / multi-region pool** to avoid the growth realloc: a whole-pool free+realloc at
  a growth is one `cudaMalloc` of a just-freed region and needs no LRU addressing changes;
  bands add bookkeeping for no behavior gain.

## Validation plan (per project rules)

1. `cmake -S engine/src/cascade3/plan -B .scratch/build-plan && cmake --build … && ctest …`
   (and `quant/`, `gpu/` standalone; the gpu ctest binaries skip cleanly without a card).
2. `python3 tools/check_no_ggml.py --sources` → 0 problems.
3. Docker CUDA 13.0.2 compile: `nvidia/cuda:13.0.2-devel-ubuntu24.04`, sm_89 + sm_120,
   `-Wall -Wextra`, 0 warnings, `-Xptxas=-v` spill check on the new kernels
   (`tools/check_cuda_spills.py` where it applies).
4. **One** Helix RTX 4000 SFF Ada parity run (per §2 of the guidelines, `LD_LIBRARY_PATH`
   trick): `c3_gpu_kvq_cuda_test` + the existing parity binaries at sm_89 — q8/fp8 cosines at
   4K/8K/16K/32K, growth round-trip.
5. chudmax (later, separate session): perf ABBA q8 vs bf16, live multi-turn smoke including a
   tier crossing and a snapshot save/restore across dtypes. Skip `tools/check --only py-tests`.
