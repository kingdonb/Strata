# Implementation Tasks: Overlap Decode MoE Miss H2D With Hits and Shared Expert

## Engine — `engine/src/cascade3/gpu/c3_gpu_engine.cu` only

- [x] In `decode_step()`'s `BlockKind::MOE` branch, after the ids readback + sync: compute the
      6 gids, classify hit/miss via `lru_.slot_of()` (pre-step residency, ids are distinct),
      pin hit gids, acquire misses in k order (pinning each acquired slot, keeping the
      existing `acq.slot < 0` guard), unpin everything pinned this pass, and bump
      `perf_.expert_hits` / `expert_misses` / `h2d_bytes` exactly as today.
- [x] Overlap path (`lru_.capacity() >= E::kTopK`): kick the first ≤2 miss copies onto
      `h2d_stream_` recording `ev_copy_done_[m & 1]`; run every hit's existing per-k body
      (both dtypes, original `d_moe_obuf_ + k * d_model` rows) and then the shared expert on
      the main stream; then the miss loop — `cudaStreamWaitEvent(stream, ev_copy_done_[m & 1])`,
      the per-k body for that k, and when `m + 2 < M` kick miss m+2's copy + re-record
      `ev_copy_done_[m & 1]` on `h2d_stream_` (record enqueued after this iteration's wait);
      combine unchanged.
- [x] Legacy regime preserved: `lru_.capacity() < E::kTopK` keeps today's sequential
      inline-copy loop byte-for-byte (pool = 0 still fails the step as today).
- [x] Update the file's top comment block: the `'E'` bullet (~L17-27), the "every memcpy
      names the caller's stream" sentence (~L31-34) and the "all on the caller's stream"
      header line now describe the two-stream decode flow (miss copies on `h2d_stream_`,
      upfront pinned acquisition, capacity < 6 legacy path).

## Validation

- [x] Standalone cascade3 CPU build + ctest: `cmake -S engine/src/cascade3 -B build-cascade3
      && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3
      --output-on-failure` — **10/10 tests passed** (incl. `c3_gpu_lru_test`, `c3_config_test`,
      `c3_e2e_test`, `c3_gpu_sampling_test`), run inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`
      (no cmake/ninja on the host).
- [x] CUDA compile: done in the podman-style docker image `nvidia/cuda:13.0.2-devel-ubuntu24.04`
      with `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` (local card is an RTX
      4000 Ada = sm_89; the release script's full arch list `75;80;86;89;120` stays for the
      release build). Clean; no new warnings from the changed file.
- [x] On-card validation (RTX 4000 SFF Ada, sm_89, 20 GB, driver 590.48.01, PCIe Gen4-class
      link; the 19.51 GiB `cascade3-q4g32-bf16trunk.c3q` pack):
      - `--prefill-parity 16`: base and post binaries print **byte-identical** stdout and
        stderr (argmax match, hidden/conv/ssm cos identical, 8/8 greedy continuation match).
        The binary's own conv gate fails **identically on the pristine baseline** (conv cos
        0.99808 < 0.999) — a pre-existing sm_89 artifact, untouched by this change.
      - Miss-heavy A/B (`--vram-experts-mb 200`, 35-slot pool, hit_rate 0.1%, one GEN 256,
        3 base/post rounds): base **10.93 / 10.93 / 10.90 tok/s** → post **12.64 / 12.57 /
        12.57 tok/s** (**+15.3%** mean; decode_ms 23366 → 20251, 11.6 ms saved/step;
        prompt_ms ~1010-1043 ms on both = prefill unchanged); counters identical in every
        run (hits=37, misses=37253, h2d_mib_per_tok=390.21); greedy 256/256 tokens
        identical. (First single pair measured 10.45 → 11.85, same direction.)
      - Warm A/B (default pool 2592/2944, hit_rate 94.4%): 35.03 vs 35.01 tok/s (no
        regression); counters identical (35204/2086/21.85); greedy sequences identical.
      - Small-pool A/B (`--vram-experts-mb 16`, 2 slots < kTopK → legacy path): 10.40 vs
        10.63 tok/s (noise); counters identical (2/19624/274.25); sequences identical.
      - `--vram-experts-mb 0`: both binaries reject at startup (exit 2) identically.
      - Greedy sequences diffed across binaries for every run: byte-identical.
- [x] Cleanliness: `python tools/check_no_ggml.py --sources` (0 problems);
      `python tools/check_no_mmq.py` clean on both the post and the baseline binary.
      `python tools/check --only docs`: the release-manifest sub-check fails **identically
      on pristine origin/main** (pre-existing, sandbox/network-dependent; the other 6 docs
      sub-checks pass). pytest-dependent steps (snapshot, py-tests, py-serve, py-tools) not
      run locally — no pip on the sandbox interpreter; CI runs the whole check.
- [x] PR to `kingdonb/Strata` only (never upstream `Niko1221/Strata`), title starting
      `[Engine]`, `.github/pull_request_template.md` filled verbatim and in order.
