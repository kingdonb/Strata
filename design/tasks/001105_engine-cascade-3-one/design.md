# Design: Cascade-3 Interior Prefix Checkpoint for Retried and Re-asked Prompts

## Current shape (verified in code)

- The per-slot ring (`engine/src/cascade3/c3_prefix_cache.hpp`) holds up to
  `kC3PrefixRingCapacity = 4` entries: `{ck{valid, tokens, kv_pos}, tag, stamp}`. `tag` is the
  caller's buffer-pair index for the entry's Mamba-2 conv/SSM floats (~47.6 MiB per pair,
  `plan::MAMBA2_STATE_BYTES_PER_SLOT = 49'930'240`). `c3_ring_hit` returns the LONGEST valid entry
  that is a strict prefix of the prompt; `c3_ring_prune` keeps entries that are strict prefixes of
  the new prompt; `c3_ring_save` refreshes an identical-tokens entry in place or inserts (evicting
  LRU at capacity). All three stay unchanged.
- `GpuEngine::step` (`c3_main.cpp` ~L2586-2762): hit → restore pair, `set_kv_pos(reuse)`,
  `resume_report_(reuse)`, prefill the suffix; miss → `stash_host_snaps_`, reset, full prefill.
  The chunked road loops `take = min(kC3ServePrefillChunk=512, cap, n_prompt - i)` through
  `prefill_chunk_`, then `save_slot_checkpoint_(req.prompt)` — the only checkpoint, at the end.
- The Metal serve already does the interior-checkpoint shape we copy (READ-ONLY reference,
  `metal/c3_metal_engine.cpp` L1095-1109): clip each chunk with
  `to_grid = kC3MetalCheckpointGrid - i % kC3MetalCheckpointGrid` (`kC3MetalCheckpointGrid = 1024`,
  `metal/c3_metal_engine.hpp` ~L312), and save at grid points the ring can still hold. Metal saves
  up to `capacity - 1` interior checkpoints; this feature instead keeps ONE interior entry per
  slot. Metal is not edited and its ring saves stay non-interior (they go through the unchanged
  `c3_ring_save`).

## Change 1 — the ring gains an interior entry kind (`c3_prefix_cache.hpp`)

- `C3PrefixRingEntry` gains `bool interior = false;`. Plain `c3_ring_save` never sets it, so every
  existing call site (CPU serve, GPU serve, Metal) behaves exactly as today and compiles unchanged.
- New inline `c3_ring_save_interior(ring, tokens, kv_pos, tag, &evicted_tag) -> size_t`
  (entry index, or `kC3PrefixRingNoTag` when skipped):
  1. An entry with `interior == true` exists → replace it in place (tokens, kv_pos, stamp = next
     clock, tag). If the caller's tag differs from the entry's old tag, report the old tag through
     `evicted_tag` (mirrors the identical-tokens path). Nothing else is touched.
  2. No interior entry and room below capacity → insert a new interior entry, evicting nothing.
  3. No interior entry and the ring is at capacity → **skip**: report nothing, return
     `kC3PrefixRingNoTag`. This is the "never evicts a non-interior entry" rule (open question 1 in
     requirements.md).
- A conversation final's tokens can never equal an interior entry's tokens (the interior grid point
  is strictly below the prompt end), so the two save kinds cannot collide. `c3_ring_hit` and
  `c3_ring_prune` need no change: the interior entry is a first-class ring citizen — the hit's
  longest-strict-prefix scan already finds it, and the prune's same rule already keeps or drops it.

## Change 2 — the CUDA serve chunk loop (`c3_main.cpp`, GpuEngine only)

- New constant beside `kC3ServePrefillChunk` (~L2256): `inline constexpr size_t kC3CheckpointGrid =
  1024;` with a comment noting it mirrors Metal's grid (which we may not include or edit).
- In the chunked road only, before the loop:
  `last_grid = n_prompt > kC3CheckpointGrid ? ((n_prompt - 1) / kC3CheckpointGrid) * kC3CheckpointGrid : 0`
  — the largest grid multiple strictly below the prompt end; 0 when there is none.
- In the loop, clip the chunk exactly as Metal does: `take = min(take, kC3CheckpointGrid - i %
  kC3CheckpointGrid)`. With `kC3ServePrefillChunk = 512`, clipping splits nothing when the road
  starts 512-aligned (every grid multiple is a chunk boundary already); it produces ONE short
  chunk when a hit's start boundary is not 512-aligned (the first chunk clips to the next grid
  multiple, then 512-chunks resume). The last chunk still ends exactly at `n_prompt`, so the
  sampled tail (001081) is untouched.
- After `i += take`: `if (i == last_grid)` → `save_interior_checkpoint_(req.prompt[0, i), err)`.
  The clipping guarantees chunk boundaries land exactly on every grid point the prefill crosses
  from any start, so the equality check is reliable; when `start >= last_grid` the loop never
  equals it and nothing is saved (correct: no grid crossing).
- New private helper `GpuEngine::save_interior_checkpoint_(tokens, err)`:
  1. If the slot's ring has an interior entry, reuse its `tag` pair (the save overwrites it; the
     old interior state is dead either way — on the hit road the restore already copied it into
     the live slot and completed before the prefill ran). Else if the ring is full, return true
     (skip — no pair taken, nothing saved). Else `take_ckpt_pair_(pair, err)` (free list or one
     new ~47.6 MiB pair; the pool ceiling is unchanged at ring capacity).
  2. `c3_gpu_bridge_save_slot_states(eng_, slot, conv, ssm, stream_)` — on failure: if we reused
     the interior entry's pair, drop that ring entry and recycle the pair (no stale entry may
     survive a failed overwrite); propagate the error (open question 2).
  3. `c3_ring_save_interior(slot_rings_[slot], tokens, c3_gpu_bridge_kv_pos(eng_, slot), pair,
     &evicted)`; recycle a reported `evicted` pair; if the save was skipped and a fresh pair was
     taken, return it to `free_pairs`.
- The CPU serve (`CpuEngine::step_impl`) and the sequential road are unchanged — no interior saves
  there; noted in the PR's "not run / not done" list.

## Why a mid-prefill save sees finished state (the PR's "what you found" item)

- `C3GpuEngine::save_slot_states` (`gpu/c3_gpu_engine.cu` L2736-2752) enqueues two D2D
  `cudaMemcpyAsync` copies on the serve stream **and then `cudaStreamSynchronize(stream)`** before
  returning. Stream ordering therefore guarantees every chunk enqueued so far has completed: the
  captured conv/SSM is exactly the state after tokens `[0, g)`. No extra caller-side sync.
- `kv_pos` is a host-side scalar (`kv_pos_`), advanced by `prefill_chunk` to `pos + C` at the end
  of each call (`c3_gpu_engine.cu` L4307); `c3_gpu_bridge_kv_pos` reads it with no device
  readback. At the boundary it returns `g` — consistent with the synced state.
- Per-save cost: one stream drain plus ~47.6 MiB D2D, ONCE per prefill (save-only-last), against
  chunks that take seconds. The before/after benchmark quantifies it.

## Why the hits and parity fall out unchanged

- Retry of P (n tokens): the ring holds `{interior(last_grid), P_full}`. `c3_ring_hit` skips the
  equal-length `P_full` (`prompt.size() <= ck.tokens.size()` guard) and hits the interior entry —
  exactly the measured retry miss, now a hit at `last_grid`, reading `n - last_grid < 1024` tokens.
- Edited tail / re-ask: shares `[0, d)` with P where `d > last_grid` for a last-20 replacement
  whenever `n mod 1024 >= 20` — the GPU-validation prompt must be chosen so (e.g. n = 4,608 or the
  measured ~19,016). Divergence before the grid point prunes the interior entry like any entry.
- Greedy parity of request 2 vs request 1: on the hit road the planes are not reset, so the suffix
  prefill reads the same KV bytes request 1 wrote; the chunk boundaries from the 1024-aligned hit
  boundary are identical to request 1's boundaries over the same range (512-chunks), so per-token
  math and GEMM shapes match — bit-exact output expected. The sha256 check verifies; a mismatch
  stops the work and is reported.
- RESUME/DONE (PR #167): the interior hit rides the existing ring-hit branch, which already calls
  `resume_report_(reuse)` → `C3ServeSession::report_reused` → `RESUME <n>` line + DONE's appended
  `0 0 <n>` → `server.py`'s `cached_tokens`. No serve or Python change; the existing
  `terminal/serve/test_cascade3_resume.py` covers the plumbing and joins fork-check's pytest line.

## Validation recipe (sandbox RTX 4000 SFF Ada, per project guidelines)

- CPU: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake
  --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure`;
  `python3 tools/check_no_ggml.py --sources`. Skip `tools/check --only py-tests` (10-13 min,
  hang-prone here); run the targeted resume test: `.venv/bin/python -m pytest
  terminal/serve/test_cascade3_resume.py -q`.
- CUDA compile (host has no nvcc): `docker run --rm -v /home/retro/work/Strata:/w -w /w
  nvidia/cuda:13.0.2-devel-ubuntu24.04 ...` with `-DCMAKE_CUDA_ARCHITECTURES=89` (local parity) and
  `120` (Blackwell release shape, compile-only). `--gpus all` fails under rootless Docker: copy the
  binary plus `lib{cudart,cublas,cublasLt}.so.13*` and `libstdc++.so.6*` into `.scratch/cudalibs/`
  and run on the host with `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout <n> ...`.
- GPU run: the real pack `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` (19.51 GiB, HF)
  into `.scratch/`; `strata-cascade3 --serve --pack <file> --backend cuda` driven by GEN lines.
  Check `nvidia-smi` first (shared GPU; wait, never kill); `timeout` every request; keep the model
  loaded only while measuring. Baseline binary for the perf comparison is built from the rebase
  point's `main` BEFORE edits and stashed in `.scratch/`.
- Keep all scratch under `.scratch/`; nothing from it is committed.

## Learnings for future agents

- **The venv's cmake is a Python shim** with an absolute shebang — dead inside docker. Use the
  real ELF: `.venv/lib/python3.13/site-packages/cmake/data/bin/cmake` (symlink it RELATIVE,
  two levels up: `ln -sf ../../.venv/... .scratch/bin/cmake`, or host-absolute links do not
  resolve in-container). `.venv/bin` must be on PATH for ninja on the host too.
- **The engine's vocab is 131,072** (`INFO ... vocab=131072`), NOT the GPU kernel's kC3GpuVocab
  (262,144): synthetic GEN ids must stay under cfg_.vocab_size or every request errors
  `token_out_of_range` after the miss log prints.
- **Batched stdin races the stop reader**: run_session_with_stop_reader's reader thread drains a
  pre-written stdin instantly, and the trailing QUIT cancels the FIRST request mid-prefill
  (`DONE 0 ... stopped`). Drive the serve one GEN per DONE (see .scratch/gpu_drive.py).
- **The cpu-miss pool is not bit-equal to the card path** (pre-existing): with the default env a
  repeated identical prompt's greedy output varies run-to-run (measured on the baseline too).
  `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0` makes the engine fully deterministic —
  set both for any parity measurement, and say so in the PR.
- The interior save/restore is exact where it matters: the SAME prompt through the hit road (new
  binary) and the full-prefill road (base binary) produced identical 64-token outputs in every
  run (sha256 over the id list).
- Baseline CUDA binaries: build the base commit in a throwaway worktree
  (`git worktree add .scratch/base-<sha> <sha>`) with the same docker recipe — ccache makes the
  second build nearly free (only the changed TUs recompile).
- Ada prefill at 4.6k tokens, pool off: ~1100 tok/s warm (~4.5 s), ~830 tok/s first-touch cold
  (~5.5 s); the retried prompt reads in ~580 ms (hit at the grid point) vs ~4520 ms full re-read.

## Implementation Notes (final shape)

- Ring: `bool interior` on C3PrefixRingEntry; `c3_ring_save_interior` (replace-in-place / insert /
  skip-when-full, never evicts a non-interior entry) and `c3_ring_drop_interior` (failed-save
  salvage) added; `c3_ring_save`/`hit`/`prune` byte-identical to before — Metal and the CPU serve
  compile and behave unchanged.
- GpuEngine: `kC3CheckpointGrid = 1024`; the chunked road clips `take` to the next grid point and
  calls `save_interior_checkpoint_` once at `i == last_grid` (the largest 1024-multiple strictly
  below n_prompt). The helper is best-effort per review: full ring, failed pair alloc, or failed
  save logs ONE stderr line and the prefill goes on; a failed save that reused the interior pair
  drops the entry (no stale checkpoint survives).
- The resume hook needed no change: an interior hit rides the existing c3_ring_hit branch, which
  already calls resume_report_(reuse) -> RESUME line -> DONE's appended `0 0 <n>` -> server.py's
  cached_tokens. Verified live: `RESUME 4096` + `DONE 64 4608 580.02 1610.03 length 0 0 4096`.
- Mid-prefill save facts for the PR (verified in code): c3_gpu_bridge_save_slot_states returns
  with the stream synchronized (gpu/c3_gpu_engine.cu L2736-2752), so the captured conv/SSM is
  exactly prompt[0, g)'s state; kv_pos is the host scalar prefill_chunk advances per call
  (L4307) - no extra sync, no readback.
