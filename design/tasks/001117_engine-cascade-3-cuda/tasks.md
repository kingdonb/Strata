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
- [ ] Re-read the growth pipeline: `ensure_kv_capacity_` (`gpu/c3_gpu_engine.cu` L2842–2970),
      `compute_resident_slots` (`c3_main.cpp` L4114), `prefill_chunk_` error composition
      (`c3_main.cpp` L4595), `stash_host_snaps_` / prefix-cache restore (the 3 s retry path).

## Step 1 — reproduce (baseline binary, before any fix)

- [~] Build the baseline `strata-cascade3` from `main` in Docker
      (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall
      -Wextra`); copy binary + `lib{cudart,cublas,cublasLt}.so.13*` + `libstdc++.so.6*` into
      `.scratch/cudalibs/`. Build the same way a ~20-line `vram_hog` binary (MB argument,
      cudaMalloc, sleep).
- [ ] Pack check: `cascade3-q4g32-bf16trunk.c3q` under `.scratch/` (20,948,321,024 bytes,
      sha256 `7078e81d…d6b09`); fetch from HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`
      if absent.
- [ ] Tile `tools/cascade3_prompts/prose-02.ids` to ≥ 44,000 ids →
      `.scratch/prose-02-44k.ids` (one-off, not committed); sanity-check the id count and
      range.
- [ ] `nvidia-smi` occupancy check (shared GPU: wait 5 min × up to 6 if busy; never kill
      another process). Start `vram_hog 2048`, then the baseline engine
      `--serve --pack <pack> --backend cuda --ctx 131072 --slots 1` (host-run via
      `LD_LIBRARY_PATH=.scratch/cudalibs`, `timeout`-wrapped); record the `[c3] PLAN` line,
      post-startup free bytes (`nvidia-smi`), and confirm the pool is room-limited (<
      2,944 slots) like the field card. Note: `--vram-experts-mb` cannot reproduce (shrink-only
      knob raises free VRAM) — say so in the evidence.
- [ ] Send the 44,000-token prompt (one GEN, greedy, few output tokens). Capture: rung log
      lines, `pp:` progress, failing token count, the failing allocation's name + bytes +
      measured free bytes at the attempt, `nvidia-smi` at the failure. The baseline needs
      growth-attempt instrumentation (log `cudaMemGetInfo` free bytes at each
      `ensure_kv_capacity_` rung) to report this — add it to the baseline build only.
- [ ] Reproduce the 3 s retry: resend the same prompt and show the retry fails in seconds via
      the host-snap/prefix-cache restore (error line's token count + timestamps), not a fresh
      90 s prefill.
- [ ] Post-failure checks on the baseline: the engine process stays up, the slot is reusable,
      a short (19.7K) request works. Record why the immediate retry failed (mechanism, not
      guesswork).
- [ ] If the failure does not appear at the field's slack, raise the holder in 1 GiB steps
      until post-startup free < ~400 MiB; record the exact holder and free bytes. If it still
      will not fail, record the measurements and report (Open Question 3) before touching the
      fix.
- [ ] **HARD GATE (owner directive):** the moment the failing allocation is captured, STOP
      fix work and post the finding to the task thread in a short turn: the failing
      allocation's name and bytes, the token count where it fails, the measured free bytes at
      the attempt, and the exact VRAM-constraint recipe. Only then start Step 2.

## Step 2 — the fix

- [ ] `plan/c3_memory_plan.hpp`: add `kv_tier_bytes`, `plan_kv_growth`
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
      `growth_note_`, return the OOM. Happy path byte-identical to today.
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
