# Design: Cascade-3 Multi-Turn Prompt Prefix Cache

## Current behavior (verified in repo)

Both engines in `engine/src/cascade3/c3_main.cpp` start every request from zero:

- `CpuEngine::step_impl` (~L694): `cur_pos_ = 0`, `l.states.reset(cur_slot_)` for all 23 Mamba
  layers, `ensure_kv(...)` (which **wipes** on realloc), then feeds `req.prompt` token-by-token.
- `GpuEngine::step` (~L1892): `reset_slot_(cur_slot_, err)` (zeroes the slot's device conv/SSM
  pools and `kv_pos_[slot] = 0`), then `decode_tok_` over the whole prompt.

Facts the design relies on (all from `c3_mamba2_ref.hpp` / `c3_gpu_engine.cu` / `c3_config.hpp`):

- 23 Mamba-2 blocks; per layer-slot state = `kConvStatePerSlot` (3×6144 = 18,432 floats) +
  `kSsmStatePerSlot` (4096×128 = 524,288 floats) = 542,720 floats = 2,170,880 B. Per slot:
  23 × 2,170,880 = 49,930,240 B ≈ **47.6 MiB** (equals the plan's `MAMBA2_STATE_BYTES_PER_SLOT`).
- Attention state is *just* the KV cache: each token appends K/V at its own position and attends
  `[0, pos]` (`c3_attn_decode`, GPU `c3_gpu_launch_kv_append` + `cache_pos = pos + 1`). No separate
  attention state to snapshot; stale KV beyond the current `kv_pos` is never read.
- `C3KVCache::alloc` zero-fills (`data.assign(..., 0)`), so growing the CPU KV wipes every slot's
  planes — a hit that needs a bigger KV would lose the checkpointed prefix.
- GPU KV planes are sized once at init (`kv_cap_`); no runtime realloc, so the GPU hit path needs no
  KV work, only a state restore + `kv_pos` set.

## Architecture

```
c3_prefix_cache.hpp (new, header-only)     c3_prefix_cache_test.cpp (new)
  C3PrefixCheckpoint {valid, tokens, kv_pos}      decision-logic checks
  c3_prefix_lcp(a, b)                             mamba2 snapshot/restore bitwise
  c3_prefix_cache_hit(ckpt, prompt, &reuse)       equivalence (real dims, synth weights)
  c3_mamba2_pool_save/restore (memcpy helpers)

c3_main.cpp
  CpuEngine: per-slot ckpt + host state copies; ensure_kv grows with preserve
  GpuEngine: per-slot ckpt + lazy device buffers; bridge save/restore/set_kv_pos

c3_gpu_bridge.{hpp,cu}  ->  gpu/c3_gpu_engine.{hpp,cu}
  c3_gpu_bridge_save_slot_states    ->  C3GpuEngine::save_slot_states (D2D + sync)
  c3_gpu_bridge_restore_slot_states ->  C3GpuEngine::restore_slot_states (D2D + sync)
  c3_gpu_bridge_set_kv_pos          ->  host-side kv_pos_[slot] = pos
```

### Shared decision logic — `c3_prefix_cache.hpp`

Beside `c3_config.hpp`, house style (header-only, one small test binary):

- `struct C3PrefixCheckpoint { bool valid = false; std::vector<int> tokens; int kv_pos = 0; }`.
- `c3_prefix_lcp(a, b)`: longest common prefix length.
- `c3_prefix_cache_hit(ckpt, prompt, reuse_len)`: hit iff `ckpt.valid && prompt.size() >
  ckpt.tokens.size() && lcp == ckpt.tokens.size()`; then `reuse_len = ckpt.tokens.size()`. This is
  the exact-Mamba-2-safety rule: a snapshot exists only at exactly `ckpt_len`, so nothing shorter is
  reusable and `kv_pos` is never rewound.
- `c3_mamba2_pool_save(const C3Mamba2States&, int slot, std::vector<float>& conv_out,
  std::vector<float>& ssm_out)` / `..._restore(...)` — plain copies of one slot's per-layer
  conv/SSM ranges (23 × 542,720 floats). Used by `CpuEngine` and the equivalence test.

### CPU engine (`CpuEngine`)

New per-slot state: `std::vector<C3PrefixCheckpoint> ckpts_` plus lazily-grown
`ckpt_conv_`/`ckpt_ssm_` float pools (~47.6 MiB host RAM per slot, allocated on first save).

`step_impl`, new-request branch:

1. Pick `cur_slot_` round-robin (unchanged).
2. **Hit**: `c3_prefix_cache_hit` → `ensure_kv(need)` → `c3_mamba2_pool_restore(slot)` →
   `cur_pos_ = reuse_len` → prefill only `req.prompt[reuse_len .. N)` → `sample(req)`.
3. **Miss**: mark the checkpoint invalid *first* (the full prefill is about to rewrite the KV the
   checkpoint's prefix validity rests on) → reset states + `cur_pos_ = 0` (as today) → full prefill.
4. After the prefill loop completes (any path, including `prefill=1` requests): save —
   `c3_mamba2_pool_save`, `ckpts_[slot] = {tokens: req.prompt, kv_pos: N, valid: true}`.
5. Log one stderr line: `hit <reuse>/<N> tokens` or `miss lcp=<lcp>/<N> tokens`.

`ensure_kv` grows **with content preservation**: on realloc, copy each `(slot, layer, K/V, head)`
plane's overlapping token range into the new buffer and zero the tail, and update the stale
"A realloc wipes the pool" comment. Without this, every growing conversation degrades to a miss
(capacity = prev prompt + prev max_new; the next turn's `need` exceeds it whenever the conversation
grew). The miss path is unaffected (it re-prefills from 0 regardless).

Sampling, `rng_` seeding, protocol stdout, and the DONE line are untouched.

### GPU engine (`GpuEngine` + bridge + `C3GpuEngine`)

`GpuEngine` keeps the same per-slot `C3PrefixCheckpoint` bookkeeping plus lazily `cudaMalloc`ed
device checkpoint buffers (`ckpt_conv_`, `ckpt_ssm_` per slot; caller-owned like the weight
mirrors, so the engine's `vram_bytes` and the plan check stay untouched).

`step`, new-request branch mirrors the CPU one: hit →
`c3_gpu_bridge_restore_slot_states` (D2D copy checkpoint → slot pools, stream-ordered before the
suffix's first `decode_tok_`) + `c3_gpu_bridge_set_kv_pos(slot, reuse_len)` → suffix prefill;
miss → invalidate + `reset_slot_` + full prefill; after prefill →
`c3_gpu_bridge_save_slot_states` (D2D checkpoint ← slot pools, ~47.6 MiB, sub-millisecond).

`reset_perf_stats()`, the greedy-only guard, `warmup()`, and the generated-token continuation branch
are unchanged.

Bridge/engine additions follow the existing facade pattern (one forwarder per engine call, nvcc-only
methods live in the `__CUDACC__`-visible `C3GpuEngine`; layout `static_assert`s where mirrors are
involved — none needed here, the checkpoint buffers are raw float pools).

## Key decisions and rationale

- **Exact-prefix-only reuse (no partial LCP reuse).** Mamba-2 states are recurrent; a state exists
  only at snapshotted boundaries. Rewinding `kv_pos` to an interior `lcp < ckpt_len` would pair a
  correct attention prefix with a *wrong* Mamba state. Only `lcp == ckpt_len` with ≥1 new token is
  safe. (NemoChonk's `ncx_serve.inc` solves this with multi-checkpoint histories — explicitly out of
  scope here.)
- **Checkpoint after prefill, not after generation.** Turn N+1's prompt shares turn N's *prompt*
  prefix by construction; the generated tokens between the two rarely re-tokenize identically, so a
  post-generation boundary adds snapshot cost without reliable benefit.
- **Invalidation on miss, not on generation.** Generation writes KV at positions ≥ ckpt_len and
  advances Mamba states — the snapshot is immune. Only a full from-zero prefill rewrites KV
  positions `[0, ckpt_len)` with different tokens, so only that invalidates. A failed mid-prefill
  (hit or miss) leaves either a still-valid checkpoint (hit: suffix writes are past the boundary)
  or an invalidated one (miss: marked before the reset).
- **Device-side GPU checkpoint buffers.** D2D copies are ~100× faster than PCIe round-trips and
  47.6 MiB × n_slots VRAM is small next to the KV planes; lazy allocation means unused slots pay
  nothing.
- **Per-slot checkpoints, round-robin unchanged.** Matches the stated per-slot scope; the default
  serve is `--slots 1`, where every turn of a conversation hits.

## Correctness invariants

1. Restored run ≡ fresh run, bitwise: the checkpoint stores the exact Mamba-2 floats and `kv_pos`
   after the checkpointed tokens; the suffix re-derives everything after that point with the same
   FP32 op order. No truncation, no re-derivation of the prefix — hence zero drift.
2. KV prefix validity: a hit-prefill only writes positions `≥ ckpt_len` (each token appends at its
   own `pos` first, then attends `[0, pos]`), so the checkpointed prefix KV is preserved; stale
   generated-token KV beyond the suffix is never read.
3. No cross-request state leaks beyond what exists today: the checkpoint is a copy, restores
   overwrite live state wholesale, and sampling state is re-seeded per request (unchanged).
4. The hit path never rewinds `kv_pos` below what the slot previously reached; it only *restores*
   the checkpoint boundary (which equals a position the slot passed through).

## Testing

- New `c3_prefix_cache_test.cpp`, registered in `engine/src/cascade3/CMakeLists.txt` (ctest entry
  beside `c3_e2e_test`):
  1. Decision logic: `c3_prefix_lcp`; hit for exact strict extension; miss for shorter match,
     divergence at any offset, equal-size repeat, invalid checkpoint.
  2. **Mamba-2 equivalence (goal-3 test)**: one real-`C3Mamba2Dims` layer with splitmix synthetic
     weights (the established `c3_mamba2_ref_test.cpp` pattern), 3-slot `C3Mamba2States`:
     fresh `P+S` on slot A vs `P` on slot B → save → keep stepping slot B (simulated generation) →
     restore into slot C → `S`; final conv+SSM states must be **bitwise equal**; a different suffix
     on the restored state must diverge (negative control). KV-position equivalence is asserted as
     the checkpoint's `kv_pos` bookkeeping through the same schedule.
  3. Attention prefix-reuse equivalence via the real `c3_attn_ref` on a `C3KVCache`: `P+S` in one
     pass vs `P` then `S` continuing at `kv_pos = |P|` — identical outputs and KV planes bitwise.
- Existing tests (`c3_e2e_test`, `c3_config_test`, subdir tests) stay untouched and green — they pin
  the unchanged single-turn path.
- GPU side: compile-verified (`STRATA_CASCADE3_CUDA=ON` build, sm_80) when a toolkit is present; the
  bridge additions have no CPU-testable logic beyond what `c3_gpu_lru_test` already covers. Runtime
  hit/miss behavior on a card is validated on hardware per repo rules (see
  `docs/COMMUNITY_BENCHMARKS.md` conventions); the PR notes what was and was not run.

## Files touched

- `engine/src/cascade3/c3_prefix_cache.hpp` — new (decision logic + pool save/restore helpers).
- `engine/src/cascade3/c3_prefix_cache_test.cpp` — new.
- `engine/src/cascade3/c3_main.cpp` — `CpuEngine`/`GpuEngine` step paths, `ensure_kv` preserve-grow,
  per-slot checkpoint state, logging.
- `engine/src/cascade3/c3_gpu_bridge.hpp` / `c3_gpu_bridge.cu` — three new forwarders.
- `engine/src/cascade3/gpu/c3_gpu_engine.hpp` / `c3_gpu_engine.cu` — `save_slot_states`,
  `restore_slot_states`, `set_kv_pos`.
- `engine/src/cascade3/CMakeLists.txt` — register `c3_prefix_cache_test`.

Zero ggml/llama.cpp contact; loader, other engines, and docs untouched. Contributions rules met:
one area (`engine/src/cascade3`), opt-in-free (behavior identical on miss), tests included.

## Learnings for future agents

- `C3KVCache::alloc` wipes; any feature that needs old KV across a capacity change must copy planes
  itself (layout `[slot][layer][K|V][head][token][dim]`, stride depends on capacity).
- `CpuEngine` cannot be driven in tests without a real checkpoint dir (`make_default_c3_config`
  hard-asserts the 52/23/23/6 shape at d_inner 4096) — engine-level tests stay at the mixer-ref
  level, mirroring `c3_mamba2_ref_test.cpp`'s splitmix synthetic weights.
- The GPU bridge is the only C++-linkable seam into `C3GpuEngine` (nvcc-only class under
  `__CUDACC__`); add features as engine methods + one bridge forwarder each, keep buffers
  caller-owned to leave `vram_bytes`/plan checks stable.
- Serving is strictly sequential (one GEN at a time, one sync per MoE block inside `decode_step`),
  so stream-ordered D2D copies before/after prefill need no extra synchronization beyond the
  existing pattern (`preload_expert_vram`: async copy + `cudaStreamSynchronize`).
- NemoChonk (`ncx_serve.inc`) is the in-repo prior art for prefix caching with recurrent states
  (multi-ckpt + host-RAM parking); Cascade-3's spec is deliberately the minimal single-checkpoint
  variant.
