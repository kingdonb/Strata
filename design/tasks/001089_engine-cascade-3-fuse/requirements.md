# Requirements: Fuse Sampled Prefill Tail into prefill_chunk and Report cascade-3 Family in /health

## Background

Two defects observed directly in live chudmax `strata-cascade3` 0.1.89.1 logs (fork commit `b9a3d00ab`):

1. **Wasted trailing decode step.** `GpuEngine::step()` (`engine/src/cascade3/c3_main.cpp:2219`) sets
   `batch_end = sampled ? (n_prompt - 1) : n_prompt`, so a sampled request's final prompt token is
   split off and prefilled by a separate single-token `decode_step()` (via `sample_next_()`), which
   takes **60-79 ms** on chudmax. The 001081 on-GPU sampler (commit `1b3f51606`) already answers a
   sampled step from the lm_head row with a 4-byte readback — and `prefill_chunk()` already computes
   that exact row for the last chunk token when `need_logits=true`. The final prompt token can ride
   inside the last chunk, with the on-GPU sampler run on its lm_head output directly.
2. **Missing family in /health.** `GET /health` on a Cascade-3 serve returns
   `"model": "cascade3-q4g32", "family": null`. The `set_family(...)` chain in
   `terminal/serve/server.py:11642` has no Cascade-3 branch. The canonical family string is
   `"cascade-3"` (`terminal/strata_control/cascade3_family.py`, `FAMILY`).

Repository: **kingdonb/Strata** fork only (never upstream `Niko1221/Strata`). PR title starts with `[Engine]`.
Work starts AFTER the 001081 on-GPU sampling merges are in.

## User Stories

- **US1 — No trailing step for sampled prompts.** As a Cascade-3 user on a GPU, a sampled request
  (temperature > 0) whose prompt prefills in more than one chunk prefills **100% in batched chunks**:
  the last prompt token is part of the final `prefill_chunk()` call and the on-GPU sampler answers
  the first token from its lm_head row. No separate single-token `decode_step()` runs for it.
- **US2 — Correct family in /health.** As an API client or dashboard, `GET /health` on a server
  running the Cascade-3 engine reports `"family": "cascade-3"` instead of `null`.
- **US3 — Replay determinism survives.** As an operator replaying a request from its seed, the fused
  tail spends exactly one splitmix64 draw per generated token, and when the card's candidate set
  cannot answer (the `-1` sentinel) the host samples exactly with the **same** draw `u` — no second
  draw, no behavior change versus the old road.
- **US4 — Greedy untouched.** As a greedy (temperature <= 0) user, nothing changes: the last chunk's
  argmax tail answers the first token exactly as today.
- **US5 — Other roads untouched.** The sequential road (<= 1 prompt token to prefill after a cache
  hit), the CPU engine, the `--prefill-parity` tool, and continued-generation steps (`sample_next_`
  on `generated.back()`) behave exactly as before.

## Acceptance Criteria

- **AC1** In `GpuEngine::step()`, a sampled request takes the chunked road over all `n_prompt` tokens;
  the final chunk's tail runs the 001081 on-GPU sample kernels on the last token's lm_head row and
  `sample_next_()` is not called on the chunked road. Code inspection plus compile.
- **AC2** When the GPU sampler answers (token >= 0), the fused tail's token equals the old path's
  token for the same seed and draw stream (same kernels, same u — structural equivalence, verified by
  code inspection and the existing `c3_gpu_sample_cuda_test` covering `c3_gpu_run_sample_kernels`).
- **AC3** When the `-1` sentinel fires, the full logits row is staged into the pinned host buffer and
  `step()` samples exactly on the host with the same `u` via `c3_gpu_sample_token_u` (the
  `sample_next_()` fallback shape, one draw per step).
- **AC4** `GET /health` on a `strata-cascade3` serve (`a.engine == "strata"`) reports
  `"family": "cascade-3"`. Covered by a unit test in `terminal/serve/test_cascade3_kind.py`.
- **AC5** Validation all green:
  - CPU ctest: `.venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` — same test set as
    main, all pass (13/13 as measured on `b9a3d00ab` — the tree grew past the request text's 10;
    no C++ test added or removed).
  - `.venv/bin/python -m pytest terminal/serve/test_cascade3_kind.py -q` passes.
  - `python3 tools/check_no_ggml.py --sources` reports 0 problems.
  - Docker CUDA compile (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89`,
    `-Wall -Wextra`) with **0 warnings**.
- **AC6** Greedy requests and the sequential road are code-identical to today (only the chunked
  sampled road changes).
- **AC7** No docs make an unmeasured perf claim; measured numbers (the 60-79 ms step disappearing)
  land later on chudmax, not in this PR.

## Open Questions

- Should this PR also extend `--prefill-parity` to exercise/compare the sampled tail (nice-to-have),
  or keep parity tooling untouched per the stated scope? Default: untouched.
- Should the fused tail also be wired when `prefill_chunk_cap_ <= 1` (an engine without chunking
  scratch)? Default: no — that road keeps `sample_next_()`, which is already a single fused
  decode-step on GPU.
