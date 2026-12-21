# Implementation Tasks: Cascade-3 Multi-Turn Prompt Prefix Cache

## Shared decision logic

- [~] Create `engine/src/cascade3/c3_prefix_cache.hpp` (header-only, beside `c3_config.hpp`):
  `C3PrefixCheckpoint {bool valid; std::vector<int> tokens; int kv_pos;}`, `c3_prefix_lcp(a, b)`,
  `c3_prefix_cache_hit(ckpt, prompt, &reuse_len)` implementing the exact-prefix rule
  (`valid && prompt.size() > tokens.size() && lcp == tokens.size()`), and
  `c3_mamba2_pool_save/_restore` memcpy helpers over `C3Mamba2States` (one slot's 23 ×
  (18,432 + 524,288) floats).

## CPU engine

- [ ] `CpuEngine` (in `engine/src/cascade3/c3_main.cpp`): add per-slot checkpoint state
  (`std::vector<C3PrefixCheckpoint>` + lazily-sized `ckpt_conv_`/`ckpt_ssm_` float pools,
  ~47.6 MiB host RAM per slot on first save).
- [ ] Rework `CpuEngine::step_impl`'s new-request branch: hit → `ensure_kv` → mamba pool restore →
  `cur_pos_ = reuse_len` → prefill only `req.prompt[reuse_len..N)` → `sample`; miss → invalidate
  checkpoint **before** reset + full prefill (existing reset path unchanged).
- [ ] Save a fresh checkpoint after every completed prefill (tokens = `req.prompt`, `kv_pos = N`,
  mamba pool snapshot), including `prefill=1` requests.
- [ ] Make `CpuEngine::ensure_kv` grow with content preservation (per `(slot, layer, K/V, head)`
  plane copy of the overlapping token range; zero the tail) and update the stale "realloc wipes
  the pool" comment.
- [ ] Log one stderr line per new request: `[c3] prefix_cache: hit <reuse>/<N> tokens` or
  `[c3] prefix_cache: miss lcp=<lcp>/<N> tokens`; keep all stdout protocol output byte-identical.

## GPU engine

- [ ] `gpu/c3_gpu_engine.{hpp,cu}`: add `save_slot_states(slot, dst_conv, dst_ssm, stream)`,
  `restore_slot_states(slot, src_conv, src_ssm, stream)` (async D2D copies +
  `cudaStreamSynchronize`), and `set_kv_pos(slot, pos)` (host-side `kv_pos_[slot] = pos`).
- [ ] `c3_gpu_bridge.{hpp,cu}`: add the three forwarders
  (`c3_gpu_bridge_save_slot_states`, `c3_gpu_bridge_restore_slot_states`,
  `c3_gpu_bridge_set_kv_pos`), matching the facade pattern.
- [ ] `GpuEngine` (in `c3_main.cpp`): per-slot `C3PrefixCheckpoint` bookkeeping + lazily
  `cudaMalloc`ed device checkpoint buffers (caller-owned; engine `vram_bytes`/plan check
  untouched); hit → restore + `set_kv_pos` + suffix prefill; miss → invalidate + `reset_slot_` +
  full prefill; save after prefill; same stderr logging. Leave `reset_perf_stats`, the greedy-only
  guard, `warmup()`, and the continuation branch unchanged.

## Tests

- [ ] Create `engine/src/cascade3/c3_prefix_cache_test.cpp` and register it in
  `engine/src/cascade3/CMakeLists.txt` + ctest:
  - decision-logic checks (lcp; hit on exact strict extension; miss on shorter match, divergence,
    equal-size repeat, invalid checkpoint);
  - goal-3 equivalence: real-`C3Mamba2Dims` layer with splitmix synthetic weights (pattern of
    `c3_mamba2_ref_test.cpp`), fresh `P+S` vs checkpoint-save/restore + `S` — bitwise-equal final
    conv/SSM states, plus snapshot-is-a-copy check (source slot keeps stepping after save) and a
    divergent-suffix negative control;
  - attention prefix-reuse equivalence via real `c3_attn_ref` + `C3KVCache`: `P+S` in one pass vs
    `P` then `S` from `kv_pos = |P|` — identical outputs and KV planes bitwise.

## Validation

- [ ] Standalone build + ctest: `cmake -S engine/src/cascade3 -B build-cascade3 &&
  cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure` — all
  existing tests and the new test green.
- [ ] If a CUDA toolkit is present: configure/build with `STRATA_CASCADE3_CUDA=ON` (sm_80) to
  compile-verify the bridge/engine additions; report what was compiled vs run on hardware.
- [ ] Run the repo-wide check relevant to this tree (`python tools/check --only py-tools` is not
  affected; at minimum confirm no other test folders reference the touched files) and confirm
  `python tools/check_no_ggml.py --sources` stays clean.
