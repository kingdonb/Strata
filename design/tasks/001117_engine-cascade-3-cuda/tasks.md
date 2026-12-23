# Implementation Tasks: Cascade-3 CUDA KV Tier Growth OOM — Expert-Pool Release and Clear Failure

## Prep

- [~] Note the rebase-point commit (`git rev-parse main`), create the evidence file
      `.scratch/evidence-001117.md`, and keep appending to it as each item lands (turns are
      short). Rebase point: `d790adec9` (origin/main, PR #174 merged).
- [x] Read `git fetch https://github.com/Niko1221/Strata.git --tags main` then the three
      upstream precedents (`92c0ac50f`, `22d2c44fc`, `3d8ea1927`) and the fork's
      `engine/src/nemochonk/nc_elastic.hpp` — confirm the design.md reading (and its
      copied/not-copied table), do not merge. (Read in the planning phase; the
      copied/not-copied table is in design.md.)
- [x] Re-read the growth pipeline: `ensure_kv_capacity_` (`gpu/c3_gpu_engine.cu` L2842–2970),
      `compute_resident_slots` (`c3_main.cpp` L4114), `prefill_chunk_` error composition
      (`c3_main.cpp` L4595), `stash_host_snaps_` / prefix-cache restore (the 3 s retry path).
      Plus the instrumented re-run taught the actual failure paths (sticky error, no stash on
      failed requests).

## Step 1 — reproduce (baseline binary, before any fix) — DONE 2026-12-23, see
## `.scratch/evidence-001117.md` for every number

- [x] Build the baseline `strata-cascade3` from `main` in Docker
      (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89`); binary +
      `lib{cudart,cublas,cublasLt}.so.13*` + `libstdc++.so.6*` in `.scratch/cudalibs/`.
      Gotcha: `.venv/bin/*` are host-bound venv symlinks — the container needs its own
      `apt-get install cmake ninja-build`. `vram_hog` built the same way.
- [x] Pack: 20,948,321,024 bytes, sha256 verified
      `7078e81d…d6b09`.
- [x] Prompts tiled: `.scratch/prose-02-44k.ids` (44,184 ids) and
      `.scratch/prose-02-72k.ids` (66,013 ids, for the 64K→128K rung).
- [x] Occupancy check + `vram_hog 2048` (the recipe: any room-limited holder gives the same
      ~494 MiB post-startup free; the plan's accounting minus ~139 MiB of graph/cuBLASLt/
      context memory the constants do not model). `--vram-experts-mb` confirmed useless for
      this (shrink-only knob raises free VRAM).
- [x] Run A (1 slot, 44K): **COMPLETES** — the 32K→64K ask (384 MiB) fits the measured free
      (453 MiB). The growth dance nets zero VRAM (pool shrink = KV growth), so free is flat
      across rungs. The 1-slot field shape does not fail on the 20 GB Ada.
- [x] **Run B (2 slots, 44K): THE FIELD'S FAILURE.** Prefill to `pp: 32768/44184`, then
      `[c3] kv tier 32768 -> 65536: the step asks 768.00 MiB, card free 493.75` →
      **ERR gpu prefill_chunk: out of memory at token 32,768**. The failing allocation:
      `ensure_kv_capacity_` step 1's new-tier KV buffers — one cudaMalloc of 768 MiB
      (BF16, 2 slots x 65,536 tokens x 6,144 B/token), 493.75 MiB free at the attempt
      (short by 274.25 MiB), pool 1,986 slots live.
- [x] The 3 s retry: **ERR again in under 1 s** — mechanism found (different from the
      design's hypothesis): the STICKY CUDA last-error from the failed cudaMalloc; the
      retry's first error check consumes it and dies with no new gate line and no PP lines.
      (The snapshot-replay road exists too — run A's `RESUME 44032` in 1.09 s — but a FAILED
      request's partial state is not stashed, so the field's retry was the sticky error.)
      New fix requirement: consume the sticky error on the failure path.
- [x] Post-failure checks on the baseline: engine alive, short request DONE, decode at the
      post-growth cold pool measured 7.2 tok/s (hit 72.7%, 21.3 MiB/token re-streamed).
- [x] Deviation from the plan (documented): the holder-escalation road is unnecessary — the
      room-limited floor (494 MiB) is holder-independent, so the failure is forced by
      `--slots 2` (the ask doubles to 768 MiB > 493.75) with a HEALTHY pool, which is exactly
      the field's shape (step-1 OOM with the pool live, release-retry fixes it). The
      floor-window holder (~18 GiB, pool ≈ 0) remains the road for C6's genuine
      post-release failure (step 3).
- [x] **HARD GATE: the failing allocation (name, bytes, token count, free bytes, recipe,
      retry mechanism) posted to the task thread before the fix work — this turn's closing
      message.**

## Step 2 — the fix

- [~] `plan/c3_memory_plan.hpp`: add `kv_tier_bytes`, `plan_kv_growth`
      (`{to_tier, new_kv_bytes, deficit_bytes, slots_to_release, fits_after_release}`) and
      `largest_holdable_tokens` — pure, std-only, header-only like the rest of the plan.
- [ ] `plan/c3_memory_plan_test.cpp`: pin the arithmetic — the 16 GB field scenario (free
      14,900 MiB after trunk, BF16, 1 slot: deficit 0 at 16K→32K, the 32K→64K numbers,
      largest holdable = 131,072), a constrained scenario with `fits_after_release == false`,
      the quantized-dtype rates, and the ladder walk clamped to the ceiling.
- [ ] `gpu/c3_gpu_engine.{hpp,cu}`: in `ensure_kv_capacity_`, on `cudaErrorMemoryAllocation`
      from the new-tier alloc: release the pool (LRU relabel to empty + `free_dev_`, exactly
      step 3's mechanics), measure and log free/deficit/slots-released, retry the alloc once;
      on success continue (step 3's pool free skips via a local `pool_freed_early`), on second
      failure unwind partial buffers, rebuild the pool at the old byte size (step 4's
      decrement loop targeting the old size, 0-slot endgame logged), reset the LRU, set
      `growth_note_`, return the OOM. Happy path byte-identical to today. **On every failure
      exit (both attempts): `cudaGetLastError()` once to consume the sticky last-error** —
      without it the next request fails instantly (run B's mechanism).
- [ ] `c3_gpu_bridge.{hpp,cu}`: `c3_gpu_bridge_last_note()`; `c3_main.cpp` `prefill_chunk_`
      composes the clear error line: cudaGetErrorString + the note (token count reached, tier
      step, needs/free MiB, released slots, the `--ctx` / free-VRAM advice). Same note flows
      for `restore_slot_kv_prefix`'s growth failure.
- [ ] Rung log line gains the release note on the fallback path only (no chatty per-rung
      logging on the happy path).

## Step 3 — failure-shape hardening (verified on the constrained setup)

- [ ] Force a genuine second failure (holder sized so a rung still cannot fit, if reachable):
      the request fails with the new clear line (token count reached + flag to change), the
      slot is reusable, and the next request works.
- [ ] Confirm on the fixed build that the 3 s snap-cache retry now SUCCEEDS through the
      release path (restore → growth releases the pool → completes), or fails with the clear
      line when truly impossible.

## Step 4 — the startup print

- [ ] `c3_main.cpp`: after `compute_resident_slots`, compute
      `largest_holdable_tokens(free_b, states, kGpuScratchBytes, kGpuVramReserveBytes, rate,
      slots, ctx)` and log the one `[c3] gpu:` line when it is below `--ctx` (exact wording in
      design.md); no line when the plan holds the whole `--ctx`. Verify on the constrained
      repro (line appears) and on the unconstrained Ada (no line, or the honest bound).

## Validation (each result appended to `.scratch/evidence-001117.md`)

- [ ] Standalone CPU build + ctest green: `.venv/bin/cmake -S engine/src/cascade3 -B
      .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j &&
      .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` (record the count,
      e.g. `ctest 15/15`). Skip `tools/check --only py-tests` and full `tools/check`.
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] Docker CUDA compile green for sm_89 and sm_120 (`-Wall -Wextra`, no new warnings);
      refresh `.scratch/cudalibs/` from the fixed build.
- [ ] `--path-parity --parity-tokens-file tools/cascade3_prompts/prose-02-short.ids`: output
      unchanged against the baseline `main` binary (diff the two runs).
- [ ] The one-shot GPU run: the 44,000-token prompt completes on the constrained setup;
      record prefill ms and decode tok/s before the 32K→64K rung and after it (the pool is
      cold post-growth — report the slowdown explicitly); then the second long request after a
      forced failure works (the Done-when line).
- [ ] Changed-line count under 600 (`git diff --stat main...HEAD`); if the fix grew past it,
      stop with steps 1, 3, 4 green and say so in the task.

## PR

- [ ] Rebase onto the latest `main` (the v0.2.40 sync ticket does not touch
      `engine/src/cascade3`; name the rebase commit in the PR), run the Fork check steps
      locally (fork check workflow), and fill `.github/pull_request_template.md` verbatim and
      in order.
- [ ] PR title `[Engine] …`; body lists what was run and what was not (exact command, machine,
      count per check), with "Not run": RTX 5060 Ti, Metal, sm_120 on hardware.
- [ ] PR body carries the upstream mapping from design.md verbatim ("Copied from upstream vs
      did not fit"): which NemoChonk elastic-KV choices were copied (pool-as-shock-absorber
      release, measured free bytes at the attempt, non-fatal per-request OOM) and which did
      not fit (VMM granules, slot-KV shrink, sizing-only headroom, per-region accounting) —
      one line each on why.
- [ ] Propose the pull request (the only way it opens), then `mark_task_complete`.
