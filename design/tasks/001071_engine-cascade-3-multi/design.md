# Design: Cascade-3 Multi-Checkpoint Prefix Cache Ring

## Context

`c3_prefix_cache.hpp` (PR #121, spec 001067) is the pure decision logic shared by `CpuEngine` and
`GpuEngine` in `c3_main.cpp`. A Mamba-2 slot's conv/SSM state is the recurrence's result after
every token fed, so a snapshot is only valid at exactly the boundary it was taken at — hence the
single checkpoint is reused only on a strict extension, and a miss drops it and prefills from 0.
That is correct but wastes work in agentic sessions, where the next prompt often shares a long
prefix with an older turn instead of extending the latest one (retries, branches, regenerated tool
calls, `truncate_history_thinking` reshaping earlier assistant turns). The header already contains
everything needed to generalize: `C3PrefixCheckpoint` (bookkeeping), `c3_prefix_lcp`, the
strict-prefix hit test, and the per-layer `c3_mamba2_layer_save/restore` memcpy helpers.

## Architecture

```
c3_prefix_cache.hpp (header-only, pure logic)
  C3PrefixCheckpoint {valid, tokens, kv_pos}          (unchanged)
  kC3PrefixRingCapacity = 4                           (new constant)
  C3PrefixRing {std::vector<C3PrefixCheckpoint> entries; uint64_t clock;}   (new)
  c3_ring_save(ring, tokens, kv_pos, tag, &evicted_tag)   -> entry index
  c3_ring_hit(ring, prompt, &reuse_len, &entry_index)     -> bool
  c3_ring_prune(ring, prompt, &evicted_tags)              -> entries removed
  c3_prefix_cache_hit / c3_prefix_lcp                     (unchanged, kept for callers/tests)

c3_prefix_cache_test.cpp   existing tests untouched + new ring tests (a)-(d)

c3_main.cpp
  CpuEngine: slot rings + per-slot host buffer-pair pool (lazy, <= capacity, free list)
  GpuEngine: slot rings + per-slot device buffer-pair pool (lazy cudaMalloc, free list);
             saves/restores via the existing c3_gpu_bridge_save_slot_states /
             restore_slot_states / set_kv_pos calls, unchanged
```

`tag` is an opaque `size_t` each entry carries; both engines store the buffer-pair index there, so
the ring stays pure bookkeeping and the test needs no floats. Buffers stay caller-owned exactly as
today (the plan check and `vram_bytes` stay untouched): each checkpoint is one
`MAMBA2_STATE_BYTES_PER_SLOT` snapshot (~47.6 MiB), lazily allocated only when a slot actually
saves, at most `kC3PrefixRingCapacity` per slot (~190 MiB worst case; `--slots` defaults to 1).
The destructor frees all pairs. Capacity is a compile-time constant — no CLI flag (deferred, see
requirements).

## The one correctness rule (ring invariant)

Restores always happen at an entry's exact boundary — a hit's `reuse_len` is always an entry's
whole `tokens.size()`, never an interior common prefix of it. The strict-extension rule is
therefore preserved for every entry individually. What changes is only how many boundaries are
retained.

The subtle hazard is KV provenance: an entry's snapshot pairs its Mamba-2 floats with the KV
planes `[0, kv_pos)`. A full prefill from reset rewrites those planes, so after a request with
prompt `P` an entry is sound only if its tokens are a strict prefix of `P` (same tokens, same
start state — same planes; the CPU path is bitwise). Enforcement:

- **On each new request (before prefill):** look up the ring hit first (against the pre-prune
  ring — a hit entry is a strict prefix of the new prompt and survives), then
  `c3_ring_prune(ring, prompt)`: entries that are NOT strict prefixes of the new prompt are
  removed (their buffer pairs recycle to the slot's free list). Pruning before the prefill is safe
  even if the prefill later fails (STOP/error): prefix entries' plane region is either untouched
  (hit path) or rewritten with the same tokens from reset (miss path).
- **After each completed prefill:** save the request's prompt (`c3_ring_save`) — dedupe: an entry
  with identical tokens is refreshed (LRU stamp) instead of duplicated; otherwise insert and evict
  LRU at capacity, reporting the evicted tag so the engine recycles its pair.

Worked example (branch): ring holds `[A]`, `[A,B]`; new prompt `[A,C]` — prune drops `[A,B]`,
hit = `[A]`, restore its snapshot, prefill `[C]`, save `[A,C]`. Going back to branch B later hits
`[A]` again instead of re-prefilling everything.

Epsilon note (GPU only): after a later full prefill rewrites a retained entry's prefix planes, a
subsequent hit pairs that entry's old-epoch Mamba snapshot with new-epoch planes. Chunked prefill
accumulates differently by chunk boundary, the same tolerance class the project already ships and
measures (`--prefill-parity`: hidden cos 0.9999+, SSM cos 0.9999993, argmax + 8/8 continuation
match). Accepted and documented; not a behavior change for the CPU path (bitwise).

## Engine wiring

- **Hit path (both engines, same shape as today):** `c3_ring_hit` → restore the matched entry's
  buffer pair over the slot's pools (bridge `restore_slot_states` on GPU / layer memcpys on CPU)
  → `set_kv_pos(reuse)` / `cur_pos_ = reuse` → prefill only `[reuse, N)` → save the full prompt.
- **Miss path:** unchanged behavior (full reset + prefill from 0), except the ring keeps its
  prefix entries; the miss log reports the best LCP across the ring. Save at the end as today.
- **Save path:** take a buffer pair (free list, else grow the pool ≤ capacity), write the floats,
  then `c3_ring_save(..., tag=pair_index, &evicted)`; recycle an evicted tag. A failed GPU save
  fails the request exactly as today (no partial entry is inserted).
- **Logging:** keep the existing stderr line shapes; only the miss line's `<lcp>` value becomes
  the best LCP across the ring's live entries (0 when the ring is empty). Nothing else in the
  log/protocol output changes.

## Test plan (all inside the existing `c3_prefix_cache_test` binary — no new ctest entry, 10/10 stays)

- (a) ring with checkpoints of lengths 1, 2, 3; prompts extending each — hit picks the longest;
  a prompt extending none misses.
- (b) `truncate_history_thinking`-shaped sequence: save `[sys, u1, a1(think)]`, next prompt
  `[sys, u1, a1', u2]` misses and prunes, save it; a regenerated-sibling prompt `[sys, u1, a1', u2']`
  then hits the retained `[sys, u1, a1']`-prefix checkpoint... concretely: save `[A]`, save `[A,B]`,
  prompt `[A,B']` misses and saves, prompt `[A,B',X]` hits `[A,B']`; and prompt `[A,C]` still hits
  the older `[A]`.
- (c) capacity 4: save five distinct prompts → oldest evicted (evicted tag reported), newest four
  hittable; re-saving a live prompt refreshes it instead of evicting/duplicating.
- (d) invariant: hit never returns an interior boundary (entries `[1,2]` and `[1,2,3]`, prompt
  `[1,2,3,4]` → reuse exactly 3); equal-length and shorter prompts miss; pruned entries miss;
  `c3_prefix_cache_hit` semantics unchanged (existing checks untouched).

## Validation

```
cmake -S engine/src/cascade3 -B build-c3 && cmake --build build-c3 -j && ctest --test-dir build-c3 --output-on-failure   # 10/10
```

The sandbox has no CUDA toolkit: `-DSTRATA_CASCADE3_CUDA=ON` compile and any real-GPU serve run
are reported as unconfirmed static analysis (CONTRIBUTING rules). `python tools/check` (whole
check, per AGENTS.md) runs the same CPU tests plus host/docs checks; engine CUDA presets
(cuda-compile, hip-compile) are only exercisable where the toolkits exist.

## Notes for future agents (learnings)

- The single-checkpoint hit/miss lines (`[c3] prefix_cache: hit %zu/%zu tokens`,
  `miss lcp=%zu/%zu tokens`) were introduced by spec 001067 / PR #121; log scrapers may exist, so
  only the miss line's LCP value semantics change (best-across-ring), never the line shapes.
- `slot_ckpts_` was sized `n_slots` in both engine constructors; `--slots` defaults to 1 and a GEN
  takes the next slot round-robin, so rings are per slot exactly like the old checkpoint.
- The bridge's `restore_slot_states` never rewinds anything by itself — the caller sets kv_pos
  (`set_kv_pos` GPU / `cur_pos_` CPU) after the restore; keep that shape.
- The header's `C3PrefixCheckpoint` must stay an aggregate of plain fields (existing tests set
  fields by name); add the ring as new types beside it rather than reshaping it.

## Implementation notes (recorded during implementation)

- The shipped header API grew one function past the design: `c3_ring_evict_lru`. The engines'
  pools take a pair BEFORE the ring insert; without pre-eviction the pool would transiently grow
  one pair past the ring capacity (eviction happens after the floats are written). Evicting in
  `take_ckpt_pair_` keeps the pool at exactly `kC3PrefixRingCapacity` pairs per slot.
- The engines' save order: take pair → write floats → `c3_ring_save(..., tag, &evicted)` →
  recycle `evicted`. A GPU save failure returns its pair to the free list; the CPU save cannot
  fail (host vectors). The miss-log LCP is computed with a small loop over `ring.entries` using
  the unchanged `c3_prefix_lcp` (no new header API needed for it).
- Prune runs on BOTH paths (hit and miss), after the hit/restore and before the prefill — the
  hit lookup must see the full ring, and the prefill is what breaks non-prefix entries' KV
  provenance, so prune goes between the two. A hit's pair is read out of
  `ring.entries[entry_idx].tag` before prune (tags are pair indexes, not ring indexes, so the
  erase in prune cannot invalidate it).
- Test-authoring gotcha: in a multi-entry ring, a prompt equal in length to the LONGEST entry
  can still legitimately hit a shorter entry (it is a strict prefix of the prompt). The only
  true equal-length miss is a prompt matching an entry with nothing shorter below it.
- Sandbox validation gotchas (docs/ENVIRONMENT.md): no `pip`/`ensurepip` on the system
  interpreter and no `cmake` on PATH — bootstrap with `python3 -m venv --without-pip .venv` +
  `get-pip.py` from bootstrap.pypa.io, then `.venv/bin/pip install cmake` (4.5.1 worked against
  this CMakeLists' `cmake_minimum_required(VERSION 3.24)`); build dir `build-c3` was created and
  is untracked (verify it is not committed before pushing).
