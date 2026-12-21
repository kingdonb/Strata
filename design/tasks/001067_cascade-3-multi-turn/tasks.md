# Implementation Tasks: Cascade-3 Multi-Turn Prompt Prefix Cache

## CPU engine

- [x] `CpuEngine` (in `engine/src/cascade3/c3_main.cpp`): add per-slot checkpoint state
  (`std::vector<C3PrefixCheckpoint>` + lazily-sized `ckpt_conv_`/`ckpt_ssm_` float pools,
  ~47.6 MiB host RAM per slot on first save).
- [x] Rework `CpuEngine::step_impl`'s new-request branch: hit → `ensure_kv` → mamba pool restore →
  `cur_pos_ = reuse_len` → prefill only `req.prompt[reuse_len..N)` → `sample`; miss → invalidate
  checkpoint **before** reset + full prefill (existing reset path unchanged).
- [x] Save a fresh checkpoint after every completed prefill (tokens = `req.prompt`, `kv_pos = N`,
  mamba pool snapshot), including `prefill=1` requests.
- [x] Make `CpuEngine::ensure_kv` grow with content preservation (per `(slot, layer, K/V, head)`
  plane copy of the overlapping token range; zero the tail) and update the stale "realloc wipes
  the pool" comment.
- [x] Log one stderr line per new request: `[c3] prefix_cache: hit <reuse>/<N> tokens` or
  `[c3] prefix_cache: miss lcp=<lcp>/<N> tokens`; keep all stdout protocol output byte-identical.

## GPU engine

- [x] `gpu/c3_gpu_engine.{hpp,cu}`: add `save_slot_states(slot, dst_conv, dst_ssm, stream)`,
  `restore_slot_states(slot, src_conv, src_ssm, stream)` (async D2D copies +
  `cudaStreamSynchronize`), and `set_kv_pos(slot, pos)` (host-side `kv_pos_[slot] = pos`).
- [x] `c3_gpu_bridge.{hpp,cu}`: add the three forwarders
  (`c3_gpu_bridge_save_slot_states`, `c3_gpu_bridge_restore_slot_states`,
  `c3_gpu_bridge_set_kv_pos`), matching the facade pattern.
- [x] `GpuEngine` (in `c3_main.cpp`): per-slot `C3PrefixCheckpoint` bookkeeping + lazily
  `cudaMalloc`ed device checkpoint buffers (caller-owned; engine `vram_bytes`/plan check
  untouched); hit → restore + `set_kv_pos` + suffix prefill; miss → invalidate + `reset_slot_` +
  full prefill; save after prefill; same stderr logging. Leave `reset_perf_stats`, the greedy-only
  guard, `warmup()`, and the continuation branch unchanged.

## Tests

- [x] Create `engine/src/cascade3/c3_prefix_cache_test.cpp` and register it in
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

- [x] Standalone build + test run (no cmake in the sandbox; every test in this tree documents a
  direct g++ one-liner, so those were used): `c3_prefix_cache_test` (new, 23 checks / 0 failures),
  `c3_config_test`, `c3_e2e_test`, `c3_mamba2_ref_test`, `c3_attn_ref_test`, `c3_moe_ref_test`,
  `c3_weights_spec_test`, `c3_memory_plan_test`, `c3_serve_proto_test`, `c3_gpu_lru_test` — all
  pass. `c3_main.cpp` syntax-clean under `-Wall -Wextra` (CPU path).
- [ ] If a CUDA toolkit is present: configure/build with `STRATA_CASCADE3_CUDA=ON` (sm_80) to
  compile-verify the bridge/engine additions; report what was compiled vs run on hardware.
  **No toolkit in this sandbox (no nvcc / cuda_runtime.h) — the GPU-side additions (new
  `C3GpuEngine` methods, bridge forwarders, `GpuEngine` checkpoint code) compile-verify only in
  CI's cuda-compile step; the CPU-only build covers everything else.**
- [x] `python tools/check_no_ggml.py --sources`: 74 files carry provenance wording, 0 problems.

## Implementation notes (learned while implementing)

- The sandbox has no cmake and no CUDA toolkit; the tree's own g++ one-liners (documented in each
  test's header) were used instead, which the CMake targets mirror exactly.
- Member initialization order matters: `slot_ckpts_` is declared in the state section (after
  `mamba_`/`experts_`), so the ctor's init list initializes it last (`-Wreorder` caught the first
  attempt in both engines' style).
- The empty-prompt guard moved ahead of the reset/round-robin in both engines (fail fast); the
  observable behavior is identical (ERR empty_prompt, never a DONE).
- GPU checkpoint buffers are caller-owned `cudaMalloc` pairs (like the trunk mirrors), so
  `C3GpuEngine::vram_bytes_allocated` and the plan check stay untouched; freed in `~GpuEngine`
  after the bridge/trunk teardown.
- The negative-control in the equivalence test (a different suffix on the restored state must
  diverge) doubles as a drift detector: if a future edit makes restore lossy, that check fails
  first.
