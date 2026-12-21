# Implementation Tasks: Cascade-3 Host-RAM Conversation Snapshot Cache (KV + Mamba-2 Swap, 0 VRAM)

## Pure logic + test (no GPU needed)

- [x] Add `engine/src/cascade3/c3_host_snap_cache.hpp`: `C3HostSnap`/`C3HostSnapCache`,
      `c3_host_snap_kv_bytes` (`KV_BYTES_PER_TOKEN × kv_pos`), `c3_host_snap_try_save`
      (drift guard `tokens.size() == kv_pos`, `kv_pos > 0`, budget + 4-entry caps, LRU
      eviction, skip-oversize, identical-token refresh) and `c3_host_snap_lookup` (longest
      strict-prefix match; misses on shorter/equal/divergent prompts); document the 24-chunk
      KV host layout (plane order from `c3_attn_kv_plane_base`, `kv_pos × 256` B per chunk).
- [x] Add `engine/src/cascade3/c3_host_snap_cache_test.cpp` (standalone g++ style like
      `c3_prefix_cache_test.cpp`) covering: bytes math (6,144 B/token, 24 chunks, chunk order
      vs `c3_attn_kv_plane_base`), lookup hit/miss shapes, drift guard, LRU + budget eviction,
      oversize skip, and a simulated save/restore over a fake plane buffer asserting no byte
      past `reuse` changes.  163 checks, 0 failures standalone.
- [x] Register the test in `engine/src/cascade3/CMakeLists.txt` (executable + `add_test`,
      beside `c3_prefix_cache_test`).

## Bridge + engine helpers (CUDA)

- [ ] `gpu/c3_gpu_engine.hpp/.cu`: add `save_slot_states_host`, `restore_slot_states_host`
      (D2H/H2D of the slot's whole Mamba-2 conv+SSM, sync on return) and
      `save_slot_kv_prefix`, `restore_slot_kv_prefix` (24 per-plane `cudaMemcpyAsync` of the
      written slice `kv_pos × 256` B at `c3_attn_kv_plane_base(...)`, host-kind, sync on
      return; layout = plane-enumeration-order chunks).
- [ ] `c3_gpu_bridge.hpp/.cu`: add the four `void*` forwarders
      (`c3_gpu_bridge_save_slot_states_host`, `c3_gpu_bridge_restore_slot_states_host`,
      `c3_gpu_bridge_save_slot_kv_prefix`, `c3_gpu_bridge_restore_slot_kv_prefix`) with the
      bridge's documented sync contract; no new device allocation anywhere (VRAM unchanged).

## GpuEngine wiring (`c3_main.cpp`)

- [ ] Parse `STRATA_C3_HOST_SNAP_MB` (default 2048, 0 = off, invalid → default) and log the
      host-snapshot state once at GPU-serve startup (on: budget/cap; off: note).
- [ ] Track the per-slot live token stream: set `live_tokens_[slot] = req.prompt` on the
      prefill path; append `generated.back()` after each successful later-call decode
      (greedy and sampled); keep the invariant
      `live_tokens_[slot].size() == c3_gpu_bridge_kv_pos(eng_, slot)`.
- [ ] Add the host lookup on ring miss (ring hit path unchanged): restore KV `[0..reuse)` H2D
      + Mamba-2 H2D, `set_kv_pos(reuse)`, `start = reuse`, log
      `[c3] prefix_cache: host_snap hit %zu/%zu (%.1f ms)`; on restore failure log the CUDA
      error and fall through to full prefill.
- [ ] Add the stash hook in the miss branch before `reset_slot_` and before `c3_ring_prune`
      recycles pairs: stash the live state (pool Mamba-2 D2H + planes KV `[0..kv_pos)` D2H)
      and each ring entry the prune would drop (pair Mamba-2 D2H + its KV slice); log
      `[c3] prefix_cache: host_snap saved %zu tokens (%.1f MiB)`; skip silently when disabled,
      `kv_pos == 0`, or the drift guard trips.

## Validation

- [ ] Run the new CPU test standalone (`g++ -O2 -std=c++20 -Wall -Wextra`) and via
      `python tools/check --only cmake-cpu`.
- [ ] `python tools/check_no_ggml.py --sources` → 0 problems.
- [ ] `python tools/check --only cuda-compile` (Docker nvcc) → 0 warnings; then the whole
      `python tools/check` before merge.
- [ ] Add `tools/fork/cascade3_host_snap_parity.py`: spawn `strata-cascade3 --serve` with the
      local Q4G32 pack, pipe `GEN` lines (`A` long → `B` side → `A'` extended, greedy, fixed
      seed; plus an uninterrupted `A'` reference), assert `A'` tokens bitwise-identical and the
      `host_snap hit` log present with the expected `reuse/total`; run once on chudmax and
      record the measured restore ms + prefill times.
- [ ] Confirm AC3: `c3_gpu_bridge_vram_bytes`/`c3_gpu_bridge_pinned_bytes` unchanged before vs
      after the change (no new device or pinned allocation).

## Docs + PR

- [ ] Document the feature and `STRATA_C3_HOST_SNAP_MB` in `docs/CASCADE3.md` (plain words,
      short sentences, measured numbers with their hardware).
- [ ] Open the PR against `kingdonb/Strata` **only** (never upstream `Niko1221/Strata`), title
      starting `[Engine]`, `.github/pull_request_template.md` filled verbatim and in order
      (`n/a — <reason>` for non-applicable sections); name anything not run on hardware and
      keep the PR Draft if the GPU parity check has not run yet.
