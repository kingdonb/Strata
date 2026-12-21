# Requirements: Cascade-3 On-GPU Sampled Decode (4-Byte D2H)

## Background

On the reference machine (chudmax, RTX 5060 Ti 16 GB + i5-10400) greedy decode of
Cascade-3 runs at ~43-47 tok/s (23 ms/tok), but sampled decode — the Web UI / Hermes
default `temperature=0.6, top_p=0.95` — drops to ~24.7 tok/s (40.5 ms/tok). Root cause
(measured): `GpuEngine::sample_next_` (`engine/src/cascade3/c3_main.cpp` L2226-2249)
copies the whole 512 KiB logits row (131,072 floats) D2H every token and then runs a
full-vocab `std::sort` over 131,072 indices on one CPU thread (~15 ms/tok).

The agreed fix moves temperature / top-k / top-p sampling onto the card: three tiny CUDA
kernels in the existing GPU engine, a 4-byte D2H per token, and an exact host fallback
for pathological distributions. No external libraries (no CUB/Thrust), ~8-16 KiB extra
VRAM scratch.

## User Stories

- **US1 — Fast sampled generation.** As a Strata user serving Cascade-3 through the Web
  UI / Hermes with the default sampling settings, I want sampled decode to run near
  greedy speed, so that temperature sampling no longer costs ~45% of my tokens/s.
- **US2 — Reproducible requests.** As an API user, I want the same `seed` to replay the
  same token sequence as before, so existing sampled workflows keep their determinism.
- **US3 — Exact fallback.** As an engine maintainer, I want pathological distributions
  (more candidates than the GPU scratch holds, or nucleus mass the candidate cutoff
  cannot see) to fall back to the 100%-exact host sampler with the same draw, so the
  GPU path is never approximately wrong where it matters.
- **US4 — Greedy untouched.** As an engine maintainer, I want `temperature <= 0` to keep
  the existing on-card argmax kernels and readback byte-identical, so greedy output and
  the existing parity posture do not move at all.
- **US5 — Cheap and clean.** As an engine maintainer, I want no new dependencies, ~8-16
  KiB extra VRAM, no extra pinned bytes, and a cleanroom-clean change, so the release
  build and the fork's checks stay green.

## Acceptance Criteria

- **AC1 (mechanism):** A sampled decode step performs exactly one 4-byte D2H
  (reusing the existing `d_argmax_out_` / `h_stage_ + E::kTopK` readback slot); the
  512 KiB logits D2H happens only on the fallback path; no per-token `std::sort` runs on
  the host in the normal sampled path.
- **AC2 (greedy):** The greedy path (`temperature <= 0`) is byte-identical to today:
  same kernels, same readback, `c3_e2e_test` still passes unchanged.
- **AC3 (RNG contract):** The host draws `u = c3_gpu_draw01(rng_)` exactly once per
  sampled step (same splitmix64 progression as today); the GPU sampler receives
  `(temperature, top_p, top_k, (float)u)`; on fallback the host sampler reuses the SAME
  `u` without a second draw. The host sampler is refactored into a wrapper + a
  `u`-taking core with behavior identical to today.
- **AC4 (kernels):** The three kernels implement the agreed design: global max; exact
  global exp-sum + candidate collection (cutoff `(logits - zmax)/T > -14`, cap 1024
  candidates, overflow flagged cleanly); one-block bitonic sort (descending prob, ties
  to the lower token id) + top-k/top-p apply + draw. Overflow (`count > 1024`) and the
  tail-mass guard write sentinel `-1` and the caller falls back to the exact host
  sampler with the same `u`.
- **AC5 (CPU tests):** `cmake -S engine/src/cascade3 -B … && ctest` passes 10/10 on a
  CPU-only machine, including the expanded `c3_gpu_sampling_test.cpp` (wrapper/core
  equivalence, one-draw-per-step RNG progression, greedy draws none).
- **AC6 (cleanroom):** `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- **AC7 (CUDA compile + one GPU parity run):** The tree compiles in
  `nvidia/cuda:13.0.2-devel-ubuntu24.04` with `-DSTRATA_CASCADE3_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120`, and ONE parity run in that container verifies: on
  synthetic peaked logits the GPU-sampled token equals `c3_gpu_sample_token`'s token
  across a (temperature, top_p, top_k, seed) matrix; on flat-overflow logits the GPU
  returns `-1` and the host fallback returns exactly the host sampler's token. No
  multi-round benchmark loops on Helix.
- **AC8 (delivery):** Branch pushed and a PR proposed titled
  `[Engine] Cascade-3: on-GPU top-k/top-p/temperature sampling`, against the fork
  (kingdonb/Strata) only — never upstream Niko1221/Strata.

## Non-Goals

- No change to greedy decode, the chunked prefill, the expert cache, or the serve
  protocol (request knobs are unchanged).
- No multi-round performance benchmarking on Helix; the speed claim is validated by one
  before/after measurement on the reference card by the user.
- No new sampling knobs (`min_p`, penalties, …) and no device-side RNG: the RNG stays
  the host splitmix64 stream.

## Open Questions

1. **No-cutoff tail guard.** The agreed correctness guard fires only when
   `top_p < 1.0`. For the pure full-vocab path (`top_k <= 0, top_p >= 1.0, temperature
   > 0`) the GPU renormalizes the draw over the collected candidates while the CPU
   walks the full CDF, so a draw landing in the sub-cutoff tail can differ — negligible
   for peaked distributions (~1e-5 of mass) but up to ~10% for a near-flat distribution
   with ≤1024 candidates. Design.md proposes one extra guard condition
   (`top_p >= 1.0 && top_k <= 0 && candidate mass < 1.0 - 1e-3` → sentinel `-1`), which
   costs nothing when the candidate mass ≈ 1. Confirm this extension, or accept the
   tiny divergence on the no-cutoff path?
2. **GPU availability for the parity run.** AC7 needs an NVIDIA GPU reachable from
   Docker in this environment. If none is reachable here, the PR goes up as Draft (or
   with a note) listing compile-only + CPU tests as done and the parity run as not yet
   run on hardware — acceptable?
