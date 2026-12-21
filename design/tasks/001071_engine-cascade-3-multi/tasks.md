# Implementation Tasks: Cascade-3 Multi-Checkpoint Prefix Cache Ring

## Shared decision logic (`engine/src/cascade3/c3_prefix_cache.hpp`)

- [x] Add `inline constexpr size_t kC3PrefixRingCapacity = 4` and `struct C3PrefixRing
  { std::vector<C3PrefixCheckpoint> entries; uint64_t clock = 0; }` beside the existing types.
- [x] Add `c3_ring_save(ring, tokens, kv_pos, tag, &evicted_tag) -> entry index`: refresh the LRU
  stamp when an entry with identical tokens exists (dedupe), otherwise insert and LRU-evict at
  capacity, reporting the evicted entry's tag (`SIZE_MAX` when none).
- [x] Add `c3_ring_hit(ring, prompt, &reuse_len, &entry_index) -> bool`: the longest valid
  checkpoint that is a strict prefix of the prompt (exact-boundary reuse only).
- [x] Add `c3_ring_prune(ring, prompt, &evicted_tags) -> count`: remove entries whose tokens are
  not strict prefixes of the prompt, reporting their tags in save order.
- [x] Add `c3_ring_evict_lru(ring, &evicted_tag) -> bool` (the engines' pools reuse it to stay at
  capacity instead of growing one pair past it) and keep `c3_prefix_cache_hit`, `c3_prefix_lcp`,
  `C3PrefixCheckpoint`, and the `c3_mamba2_layer_save/restore` helpers unchanged.

## Unit tests (`engine/src/cascade3/c3_prefix_cache_test.cpp`, existing binary only)

- [x] (a) Longest strict prefix: ring with checkpoints of different lengths; hit returns the
  longest matching one; a prompt extending none is a miss.
- [x] (b) Retry/branch after a tail edit (`truncate_history_thinking`-shaped): older checkpoints
  survive a miss-and-prune and get hit by sibling prompts (worked example from design.md).
- [x] (c) LRU eviction at capacity 4 (evicted tag reported, oldest goes first) and dedupe
  (re-saving a live prompt refreshes instead of duplicating).
- [x] (d) Invariant: hit reuse length is always an exact saved boundary, never an interior common
  prefix; shorter/equal-length prompts and pruned entries stay misses.
- [x] Existing tests pass byte-for-byte unchanged (no new ctest entry; total stays 10/10).

## CPU engine (`engine/src/cascade3/c3_main.cpp`, `CpuEngine`)

- [x] Replace `slot_ckpts_` (one per slot) with one `C3PrefixRing` per slot plus a per-slot host
  buffer-pair pool (`ckpt_conv_`/`ckpt_ssm_` style, lazily grown to ≤ capacity, free list fed by
  evictions/prunes).
- [x] Wire `step_impl`: ring hit → restore from the matched pair (`c3_mamba2_layer_restore`
  loop, `cur_pos_ = reuse`) → prefill the suffix; prune non-prefix entries before the prefill;
  save the completed prompt after it (with eviction recycling).
- [x] Keep the stderr hit/miss lines; the miss line's `lcp=` becomes the best LCP across the
  ring's live entries. stdout stays byte-identical.

## GPU engine (`engine/src/cascade3/c3_main.cpp`, `GpuEngine`)

- [x] Same ring wiring with per-slot device buffer pairs (lazy `cudaMalloc` ≤ capacity, recycle
  evicted/pruned pairs); save/restore through the existing
  `c3_gpu_bridge_save_slot_states`/`restore_slot_states` + `set_kv_pos` calls, unchanged.
- [x] A failed GPU save fails the request as today (its pair returns to the free list); the
  destructor frees every allocated pair.

## Validation

- [x] `cmake -S engine/src/cascade3 -B build-c3 && cmake --build build-c3 -j && ctest
  --test-dir build-c3 --output-on-failure` → 10/10 (cmake 4.5.1 bootstrapped into `.venv` per
  docs/ENVIRONMENT.md — the sandbox has no pip/cmake; GNU 15.2.0, CPU-only configure).
- [x] CUDA-compile paths (`-DSTRATA_CASCADE3_CUDA=ON`, the engine CUDA presets) and any real-GPU
  serve run were NOT exercised in the sandbox (no CUDA toolkit; verified `nvcc` absent) — the GPU
  serve-path edits are unconfirmed static analysis per CONTRIBUTING rules; the CPU-only binary
  and all ten CPU tests build and pass.
