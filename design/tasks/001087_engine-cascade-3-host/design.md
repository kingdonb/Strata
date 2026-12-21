# Design: Cascade-3 Host-RAM Conversation Snapshot Cache (KV + Mamba-2 Swap, 0 VRAM)

## Problem recap

A slot's VRAM state (KV planes `[0..kv_pos)` + Mamba-2 conv/SSM pool) is destroyed whenever a
new prompt ring-misses on that slot: `c3_ring_prune` drops non-prefix checkpoints and
`reset_slot_` zeroes the state before the full prefill. With `n_slots = 1` every side request
does exactly this to the main chat. Fix: stash the doomed state to host RAM first, restore it
when a later prompt strictly extends it.

```mermaid
flowchart TD
    A[New request arrives on slot s] --> B{c3_ring_hit?}
    B -- yes --> C[Existing D2D restore<br/>kv_pos = reuse, 0 ms]
    B -- no --> D[Stash hook: snapshot live state<br/>+ ring entries prune would drop]
    D --> E{host_snap lookup:<br/>longest strict-prefix match?}
    E -- hit --> F[H2D restore KV 0..reuse + Mamba-2<br/>set_kv_pos reuse, log hit]
    E -- miss --> G[reset_slot_, log miss]
    F --> H[Prefill only start..N<br/>save ring checkpoint]
    C --> H
    G --> H
```

## Components

### 1. Bridge helpers — `gpu/c3_gpu_engine.{hpp,cu}` + `c3_gpu_bridge.{hpp,cu}`

Four new engine methods, mirrored by four bridge forwarders (the bridge's one-forwarder-per-
call style, `void*` host pointers, int-returned `cudaError_t`, sync `stream` before return —
same contract as `save_slot_states`/`restore_slot_states`):

```cpp
// engine (C3GpuEngine, under __CUDACC__):
cudaError_t save_slot_states_host(int slot, float* dst_conv_host, float* dst_ssm_host,
                                  cudaStream_t stream);     // D2H, whole slot, 49,930,240 B
cudaError_t restore_slot_states_host(int slot, const float* src_conv_host,
                                     const float* src_ssm_host, cudaStream_t stream);  // H2D
cudaError_t save_slot_kv_prefix(int slot, void* dst_host, int kv_pos, cudaStream_t stream);
cudaError_t restore_slot_kv_prefix(int slot, const void* src_host, int kv_pos, cudaStream_t stream);

// bridge (namespace strata::cascade3::gpu::bridge):
int c3_gpu_bridge_save_slot_states_host(C3GpuBridge, int slot, void* dst_conv_host,
                                        void* dst_ssm_host, void* stream);
int c3_gpu_bridge_restore_slot_states_host(C3GpuBridge, int slot, const void* src_conv_host,
                                           const void* src_ssm_host, void* stream);
int c3_gpu_bridge_save_slot_kv_prefix(C3GpuBridge, int slot, void* dst_host, int kv_pos,
                                      void* stream);
int c3_gpu_bridge_restore_slot_kv_prefix(C3GpuBridge, int slot, const void* src_host,
                                         int kv_pos, void* stream);
```

- **KV prefix copy:** per plane `(layer 0..5, kv 0..1, head 0..1)` — 24 planes per slot — copy
  only the written slice: `kv_pos × 128` BF16 elements (= `kv_pos × 256` B) at
  `c3_attn_kv_plane_base(slot, layer, kv, head, 6, 2, capacity, 128)` + offset 0. Implemented
  as 24 `cudaMemcpyAsync` calls (`cudaMemcpyDeviceToHost` / `cudaMemcpyHostToDevice`) + one
  `cudaStreamSynchronize`. Total = `kv_pos × 6,144` B. **Never** the full 131,072-token
  capacity.
- **Host buffer layout (documented invariant):** 24 chunks in `c3_attn_kv_plane_base`
  enumeration order — layer-major, then K then V, then KV-head-major. Chunk i occupies
  `kv_pos × 256` B. The layout is capacity-independent (the device side supplies capacity).
- **Mamba-2 halves:** the same ranges `save_slot_states`/`restore_slot_states` copy today
  (`n_mamba × kConvStatePerSlot` and `n_mamba × kSsmStatePerSlot` floats), with the host kind.
  Copyable with pinned *or* pageable host pointers.

### 2. Pure decision logic — `c3_host_snap_cache.hpp` (+ `c3_host_snap_cache_test.cpp`)

Follows the `c3_prefix_cache.hpp` pattern: header-only, no CUDA, standalone-g++-testable,
registered in `engine/src/cascade3/CMakeLists.txt` beside `c3_prefix_cache_test`.

```cpp
struct C3HostSnap {
    bool valid = false;
    std::vector<int> tokens;        // the snapshot boundary's token ids
    int kv_pos = 0;                 // == tokens.size() when saved
    uint64_t stamp = 0;             // LRU clock
    std::vector<uint8_t> kv, conv, ssm;  // host bytes; kv is kv_pos-scaled, conv/ssm fixed size
};
struct C3HostSnapCache { std::vector<C3HostSnap> entries; uint64_t clock = 0; size_t bytes = 0; };
```

- `c3_host_snap_kv_bytes(kv_pos)` = `KV_BYTES_PER_TOKEN × kv_pos`; snapshot total =
  that + `MAMBA2_STATE_BYTES_PER_SLOT`.
- `c3_host_snap_try_save(cache, tokens, kv_pos, budget_bytes, max_entries)` — refuses
  (returns false, saves nothing) when `tokens.size() != (size_t)kv_pos` (the drift guard), when
  `kv_pos == 0`, or when one snapshot exceeds the whole budget; inserts otherwise, evicting LRU
  entries while `entries.size() > max_entries` (4) or `bytes > budget`. Identical-token entry →
  refresh in place.
- `c3_host_snap_lookup(cache, prompt, reuse_len)` — the **longest** valid entry that the prompt
  strictly extends (full `memcmp` of the entry's tokens; same rule as `c3_ring_hit`, one entry
  at a time). Miss shapes: shorter prompt, divergence anywhere, equal length.
- Optionally a small prune-on-save helper; self-contained snapshots never *invalidate*, so
  eviction is LRU + budget only.

### 3. `GpuEngine` wiring — `c3_main.cpp`

New members: `C3HostSnapCache host_snaps_` (one **global** cache — see D1), per-slot
`std::vector<std::vector<int>> live_tokens_`, and the parsed env default
(`std::getenv("STRATA_C3_HOST_SNAP_MB")`, pattern of `c3_parse_cpu_experts_env`; default 2048,
0 = off; invalid/garbage → default).

In `step()`'s first-call branch (`generated.empty()`):

- **Live-token tracking:** on the prefill path set `live_tokens_[cur_slot_] = req.prompt`;
  on every later-call decode (greedy `decode_tok_` and sampled `sample_next_`, both feed
  `generated.back()`) append `generated.back()` after the step succeeds. Invariant:
  `live_tokens_[slot].size() == c3_gpu_bridge_kv_pos(eng_, slot)` whenever the slot is sound.
- **Lookup order (unchanged ring first):** `c3_ring_hit` → existing D2D restore. Else host
  lookup; on hit: `c3_gpu_bridge_restore_slot_kv_prefix` + `c3_gpu_bridge_restore_slot_states_host`
  H2D, `c3_gpu_bridge_set_kv_pos(reuse)`, `start = reuse`, log
  `[c3] prefix_cache: host_snap hit %zu/%zu (%.1f ms)` (timer around the two H2D calls). A
  failed restore (rc != 0) logs the CUDA error and falls through to the full-prefill path —
  the cache is an optimization, never a failure source.
- **Stash hook (miss branch, before `reset_slot_` and before `c3_ring_prune` recycles
  pairs):** when enabled and `kv_pos > 0`: (a) stash the slot's live state — Mamba-2 D2H from
  the live pool + KV `[0..kv_pos)` D2H from the planes, tokens = `live_tokens_[cur_slot_]`;
  (b) for each ring entry that the coming prune would drop (keep-rule: `valid && prompt
  strictly extends tokens` — computed before pruning), stash its boundary — pair Mamba-2 D2H +
  KV `[0..entry.kv_pos)` D2H (valid: every ring entry's tokens are a prefix of the live
  stream). Log `[c3] prefix_cache: host_snap saved %zu tokens (%.1f MiB)` per stash.
- The rest of the miss path (reset, prune, prefill, `save_slot_checkpoint_`) is untouched; a
  host-hit request prefills from `start = reuse` through the same chunked/sequential code and
  still saves its full prompt as a ring checkpoint.

## Key decisions

- **D1 — snapshots are self-contained → one global cache.** A snapshot carries its own KV
  bytes, so unlike the VRAM ring it is subject to no provenance rule: it stays sound forever
  and any slot can adopt it (`reset`-free wholesale restore: KV prefix, full Mamba-2 state,
  `kv_pos`). One global LRU (instead of per-slot caches) is less code and strictly more
  capable — it even survives the `requests_ % n_slots_` round-robin moving a conversation
  across slots.
- **D2 — two stash sources.** The live state covers the common case but depends on the next
  prompt re-tokenizing the previous reply identically (a divergence inside the reply region
  makes the live boundary unusable — a snapshot is only restorable at its exact boundary).
  Stashing the dropped ring checkpoints additionally preserves the *prompt* boundary, which is
  immune to that divergence. Flagged as Open Question 1.
- **D3 — pageable host buffers.** `std::vector<uint8_t>` staging; no pinned allocation (2 GiB
  of pinned memory locks physical RAM). Copy cost at 16K ≈ 22 ms, at 128K ≈ 125 ms
  (arithmetic from ~6.5 GB/s effective Gen3 x8) — dominated by any re-prefill it prevents.
- **D4 — slice copies, not plane dumps.** Only `[0..kv_pos)` of each plane moves; the restore
  writes exactly `[0..reuse)` and the caller sets `kv_pos = reuse`, so no stale KV is ever
  readable past the boundary (causal attention sees `[0..pos)`; the suffix prefill overwrites
  `≥ reuse` before attention reaches those positions).
- **D5 — zero VRAM.** All four helpers copy between the engine's existing pools/planes and
  caller host buffers; no `alloc_dev_`, no plan-check change. `vram_bytes`/`pinned_bytes` are
  byte-identical to before.
- **D6 — opt-out and caps.** `STRATA_C3_HOST_SNAP_MB` (default 2048, 0 = fully off: no stash,
  no lookup, no new log lines), hard cap of 4 entries (`kC3HostSnapMaxEntries`), LRU eviction
  on either cap, skip-save when a single snapshot exceeds the budget.
- **D7 — GPU engine only.** `CpuEngine` keeps today's behavior (Open Question 2).

## Numbers (for log review)

| Boundary size | KV bytes | Mamba-2 bytes | Snapshot total | PCIe copy (est.) |
|---|---|---|---|---|
| 16,384 tok | 100.7 MB (96 MiB) | 49.9 MB (47.6 MiB) | ~144 MiB | ~22 ms |
| 131,072 tok | 805.3 MB (768 MiB) | 49.9 MB (47.6 MiB) | ~816 MiB | ~125 ms |

Reference re-prefill cost: 38.3 s observed for 14,634 tokens (chudmax, RTX 5060 Ti 16 GB, Q4G32
pack). The observed scenario's next turn (14,928) with a host hit at the live boundary prefills
only ~294 tokens.

## Testing strategy

- **CPU unit test** (`c3_host_snap_cache_test.cpp`, no GPU, no model): bytes math (6,144
  B/token; 24 chunks; chunk order vs `c3_attn_kv_plane_base` with a symbolic capacity);
  longest-strict-prefix lookup (hit / divergence / equal-length / shorter); drift guard
  (`tokens.size() != kv_pos` refuses); LRU + budget eviction; skip-oversize; a simulated
  save/restore over a fake plane buffer asserting bytes past `reuse` are untouched.
- **Cleanroom:** `python tools/check_no_ggml.py --sources` → 0 problems.
- **Builds:** `python tools/check --only cmake-cpu` (new test registered) and
  `python tools/check --only cuda-compile` (Docker nvcc, 0 warnings) — then the whole
  `python tools/check` per CONTRIBUTING before merge.
- **GPU parity (one quick check, real hardware):** a small script spawning
  `strata-cascade3 --serve` with the local Q4G32 pack and piping `GEN` lines over stdio:
  reference run of `GEN A'` (uninterrupted) vs `GEN A → GEN B (side) → GEN A'`; assert GEN A'
  tokens bitwise-identical and the `host_snap hit` log present. Runs manually on the GPU box
  (chudmax); not part of `tools/check` (no GPU in CI). Location: `tools/fork/` (fork-owned
  Cascade-3 tooling, beside `cascade3_release.sh`).

## Learnings / notes for future agents

- The per-slot checkpoint machinery lives in `c3_prefix_cache.hpp` (pure logic + standalone
  test binary registered in `engine/src/cascade3/CMakeLists.txt`); both engines in
  `c3_main.cpp` share it via tags into per-slot "buffer pairs" (`ckpt_pools_`, device pairs on
  the GPU path). Copy that pattern instead of inventing a new test layout.
- The bridge (`c3_gpu_bridge.{hpp,cu}`) exists because `c3_gpu_engine.hpp`'s engine class only
  compiles under `__CUDACC__`; every new engine call needs one forwarder there with `void*`
  pointers and `cudaError_t`-as-int. Bridge comment documents "copies run on `stream` and the
  stream is synchronized before the call returns" — keep that contract.
- KV plane addressing is `c3_attn_kv_plane_base(slot, layer, kv, head, n_layers, n_kv_heads,
  capacity, head_dim)` (`attn/c3_attn_ref.hpp`, host-callable); BF16 storage, 6,144 B per token
  per slot across 6 layers.
- `GpuEngine::step()` receives `(req, generated, next_id)`; the serve session
  (`c3serve::C3ServeSession`, stdio `GEN` protocol) tracks `generated`; the engine sees the
  fed token as `generated.back()` on every non-first call — that is where live-token tracking
  appends.
- The engine reads env with `std::getenv` (see `c3_parse_cpu_experts_env` in
  `gpu/c3_gpu_engine.cu` for `STRATA_CPU_EXPERTS`); no env helper exists in `c3_main.cpp` yet.
- `n_slots = 1` is the Cascade-3 default (`C3GpuConfig::cascade3_default`), so **every** request
  lands on slot 0 — the reason the side request could clobber the main chat at all.
- Fork rules: PRs go to `kingdonb/Strata` only (never upstream `Niko1221/Strata`), title starts
  `[Engine]`, `.github/pull_request_template.md` filled verbatim and in order, and the whole
  `python tools/check` runs before merge (not just the changed folder's tests).
