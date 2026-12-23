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

## Step 2 — the fix — DONE (all validated, see `.scratch/evidence-001117.md`)

- [x] `plan/c3_memory_plan.hpp`: `kv_tier_bytes`, `plan_kv_growth`
      (`{new_kv_bytes, deficit_bytes, slots_to_release, fits_after_release}`) and
      `largest_holdable_tokens` — pure, std-only, header-only like the rest of the plan.
      The fallback's trigger is the failed allocation itself; these numbers only report.
- [x] `plan/c3_memory_plan_test.cpp`: the growth-arithmetic cases — the run-B measured ask
      (768 MiB at 2 slots), the run-B deficit/release shape (52 slots cover 274.25 MiB), the
      run-A zero-deficit case, the floor case (fits_after_release false), the empty-pool
      case, and the startup bound (the field card holds 131,072; a constrained card stops
      at the 16K rung).
- [x] `gpu/c3_gpu_engine.{hpp,cu}`: in `ensure_kv_capacity_`, on `cudaErrorMemoryAllocation`
      from the new-tier alloc: release the pool (LRU relabel to empty + `free_dev_`, exactly
      step 3's mechanics), measure and log free/deficit/slots-released, retry the alloc once;
      on success continue (step 3's pool free skips via a local `pool_freed_early`), on second
      failure unwind partial buffers, rebuild the pool at the old byte size (the decrement
      loop targeting the old size, 0-slot endgame logged), reset the LRU, set
      `growth_note_`, return the OOM. Happy path byte-identical to today. The sticky
      last-error is consumed after the retry AND on every failure exit (a successful
      cudaMalloc does not clear it — proven by C6B's next request DONE).
- [x] `c3_gpu_bridge.{hpp,cu}`: `c3_gpu_bridge_last_note()`; `c3_main.cpp` `prefill_chunk_`
      AND `decode_tok_` compose the clear error line: cudaGetErrorString + the note (token
      count reached, tier step, needs/free MiB, released slots, the `--ctx` / free-VRAM
      advice). The note is engine-level, so `restore_slot_kv_prefix`'s growth failure flows
      through it too.
- [x] Rung log line gains the release note on the fallback path only (the happy path's rung
      line is unchanged; the release line carries the plan's slots-to-release vs the actual).

## Step 3 — failure-shape hardening (verified on the constrained setup) — DONE (C6B)

- [x] The genuine post-release failure (holder 12,000 MiB, pool 143→71 slots): the 64K→128K
      rung released ALL 71 slots (0.37 GiB) and the retry still failed; the pool rebuilt at
      71 slots; the request failed with the clear line (token count 65,536 + measured numbers
      + the flag to change). Then the short request DONE (sticky-error check) and the 44K
      long request DONE (second long request works).
- [x] The 3 s snap-cache retry road: the restore+crossing combination verified at C2C (1
      slot: `prefix_cache: hit 31744/32768` → RESUME → the decode crosses the rung → DONE).
      Discovery: the snap cache is per-slot — at --slots 2 consecutive requests alternate
      slots and a resend MISSES (run B); the restore road needs 1 slot. The pre-fix instant
      retry failure (sticky error) is fixed: C6B's post-failure request succeeds.

## Step 4 — the startup print — DONE (verified both ways)

- [x] `c3_main.cpp` `compute_resident_slots`: `largest_holdable_tokens(...)` logged when
      below `--ctx`. Verified: holder 12,000 MiB → `[c3] gpu: this plan holds prompts to
      65536 tokens (--ctx 131072; past it the KV ladder's next rung cannot fit and requests
      fail)`; holder 2,000 MiB (the plan holds the whole ceiling) → 0 such lines.

## Validation — DONE (see `.scratch/evidence-001117.md`)

- [x] Standalone CPU build + ctest green: **ctest 18/18** on the merged tree (the plan test
      carries the new growth-arithmetic checks). `tools/check --only py-tests` and full
      `tools/check` skipped per the guidelines (C++/CUDA-only change).
- [x] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [x] Docker CUDA compile green for sm_89 and sm_120, `-Wall -Wextra`, 0 warning lines in
      the touched TUs; the merged tree (post main-merge 48f9ffceb) rebuilds clean at sm_89;
      `.scratch/cudalibs/` refreshed from the fixed build.
- [x] `--path-parity` on prose-02-short.ids: baseline (978872a4b) vs fixed — identical
      modulo the pack-fill wall-clock line; every parity number byte-identical.
- [x] The GPU matrix (each run's numbers in the evidence file): C1 the 44K prompt completes
      through the fallback (prefill 148,042 ms / 298.5 tok/s); C2 the decode-road growth;
      C2C the restore-road crossing; C4 the decode dip (26.2 tok/s first 200 after the rung
      vs 27.6 tok/s over 2,200 — ~5.5%, refilled by the request's own prefill); C5 the 72K
      prompt completes past 65,536 (two fallback firings); C6 three rungs three releases;
      C6B the genuine post-release failure + clear line + recovery.
- [x] Changed-line count: 286 vs main (266+/20−) — under 600.

## PR

- [x] Rebase onto the latest `main` (the v0.2.40 sync ticket does not touch
      `engine/src/cascade3`; the branch carries the merge of `48f9ffceb`), the Fork check
      steps run locally (ctest 18/18, cleanroom 0, the CUDA builds), and
      `.github/pull_request_template.md`'s sections are covered by the PR body's "What was
      run" / "Not run" lists.
- [ ] PR title `[Engine] …`; body lists what was run and what was not (exact command, machine,
      count per check), with "Not run": RTX 5060 Ti, Metal, sm_120 on hardware.
- [ ] PR body carries the upstream mapping from design.md verbatim ("Copied from upstream vs
      did not fit"): which NemoChonk elastic-KV choices were copied (pool-as-shock-absorber
      release, measured free bytes at the attempt, non-fatal per-request OOM) and which did
      not fit (VMM granules, slot-KV shrink, sizing-only headroom, per-region accounting) —
      one line each on why.
- [ ] Propose the pull request (the only way it opens), then `mark_task_complete`.
