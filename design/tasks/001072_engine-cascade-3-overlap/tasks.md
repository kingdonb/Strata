# Implementation Tasks: Overlap Decode MoE Miss H2D With Hits and Shared Expert

## Engine — `engine/src/cascade3/gpu/c3_gpu_engine.cu` only

- [ ] In `decode_step()`'s `BlockKind::MOE` branch, after the ids readback + sync: compute the
      6 gids, classify hit/miss via `lru_.slot_of()` (pre-step residency, ids are distinct),
      pin hit gids, acquire misses in k order (pinning each acquired slot, keeping the
      existing `acq.slot < 0` guard), unpin everything pinned this pass, and bump
      `perf_.expert_hits` / `expert_misses` / `h2d_bytes` exactly as today.
- [ ] Overlap path (`lru_.capacity() >= E::kTopK`): kick the first ≤2 miss copies onto
      `h2d_stream_` recording `ev_copy_done_[m & 1]`; run every hit's existing per-k body
      (both dtypes, original `d_moe_obuf_ + k * d_model` rows) and then the shared expert on
      the main stream; then the miss loop — `cudaStreamWaitEvent(stream, ev_copy_done_[m & 1])`,
      the per-k body for that k, and when `m + 2 < M` kick miss m+2's copy + re-record
      `ev_copy_done_[m & 1]` on `h2d_stream_` (record enqueued after this iteration's wait);
      combine unchanged.
- [ ] Legacy regime preserved: `lru_.capacity() < E::kTopK` keeps today's sequential
      inline-copy loop byte-for-byte (pool = 0 still fails the step as today).
- [ ] Update the file's top comment block: the `'E'` bullet (~L17-27) and the "every memcpy
      names the caller's stream" sentence (~L31-34) now describe the two-stream decode flow
      (miss copies on `h2d_stream_`, upfront pinned acquisition, capacity < 6 legacy path).

## Validation

- [ ] Standalone cascade3 CPU build + ctest: `cmake -S engine/src/cascade3 -B build-cascade3
      && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3
      --output-on-failure` — `c3_gpu_lru_test`, `c3_config_test`, `c3_e2e_test`,
      `c3_gpu_sampling_test` all green (no `.hpp` change, so the LRU test passes untouched).
- [ ] CUDA compile when a toolkit is available (none in this sandbox today): local card is an
      RTX 4000 Ada → `-DCMAKE_CUDA_ARCHITECTURES=89`, or the release path
      `tools/fork/cascade3_release.sh` (podman `nvidia/cuda:13.0.2-devel-ubuntu24.04`, archs
      `75;80;86;89;120`). If not possible, mark compile/benchmark **unconfirmed** in the PR
      and keep it Draft per CONTRIBUTING.
- [ ] On a card, if runnable: greedy decode byte-identical before/after on a fixed prompt;
      `--prefill-parity` comparisons unchanged; A/B tokens/s (pre-change vs post-change
      binary) on a miss-heavy workload (small `--vram-experts-mb`) and on a warm pool —
      report both rates with hardware + PCIe link named (sandbox card is Gen4-class; the
      Gen3 x8 claim stays unconfirmed unless measured there).
- [ ] Before the merge run: `python tools/check` (whole check, not a subset) and
      `python tools/check_no_ggml.py --sources`.
- [ ] PR to `kingdonb/Strata` only (never upstream `Niko1221/Strata`), title starting
      `[Engine]`, `.github/pull_request_template.md` filled verbatim and in order; list
      anything not built/run as draft caveats.
