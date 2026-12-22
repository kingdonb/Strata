# Implementation Tasks: Cascade-3 Interior Prefix Checkpoint for Retried and Re-asked Prompts

## Setup

- [~] Create the feature branch from `main` (record the rebase-point SHA; currently 810d8cb23) and
      build the BASELINE CUDA binary (docker `nvidia/cuda:13.0.2-devel-ubuntu24.04`,
      `-DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall -Wextra`) from it; stash the binary and the CUDA
      runtime libs under `.scratch/` for the before/after perf comparison. Check `nvidia-smi` and
      record GPU occupancy (shared GPU).
      Branch `feature/001105-cascade-3-interior` created at 810d8cb23. Baseline build pending
      (will run in a throwaway worktree so the checkout can take the changes).
- [ ] Download the real pack `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` (19.51 GiB)
      into `.scratch/` if not already present; confirm ~310 GB free disk.

## Code

- [x] `engine/src/cascade3/c3_prefix_cache.hpp`: add `bool interior = false;` to
      `C3PrefixRingEntry`; add `c3_ring_save_interior(...)` with the replace-in-place / insert /
      skip-when-full-and-no-interior semantics (never evicts a non-interior entry); keep
      `c3_ring_save`, `c3_ring_hit`, `c3_ring_prune` byte-for-byte unchanged so Metal and the CPU
      serve compile and behave as today. Plus `c3_ring_drop_interior` for the failed-save salvage.
- [x] `engine/src/cascade3/c3_prefix_cache_test.cpp`: add `test_ring_interior_entries()` covering —
      interior saved into an empty ring; replaced in place by the next interior save (count and
      non-interior entries untouched, stamp bumped); a next interior save never evicts a
      non-interior entry (evicted_tag == kC3PrefixRingNoTag); interior save skipped when the ring
      is at capacity with no interior entry; `c3_ring_hit` finds it for (a) the identical prompt
      (with a longer equal-size conversation entry present, the interior wins via the
      strict-extension rule) and (b) a prompt diverging after the grid point; missed for a prompt
      diverging before it; `c3_ring_prune` keeps/drops it by the same rule; a plain
      `c3_ring_save` does not disturb the interior entry. Register the function in `main()`.
      (73 checks, 0 failures.)
- [x] `engine/src/cascade3/c3_main.cpp`: add `kC3CheckpointGrid = 1024` beside
      `kC3ServePrefillChunk` (comment: mirrors Metal's grid; metal/ is read-only); in
      `GpuEngine::step`'s chunked road compute `last_grid`, clip `take` with
      `kC3CheckpointGrid - i % kC3CheckpointGrid`, and after `i += take` call
      `save_interior_checkpoint_` when `i == last_grid`; add the helper — best-effort per review:
      full ring or failed save or failed pair alloc is logged (one stderr line) and the prefill
      goes on; a failed save that reused the interior pair drops the entry
      (`c3_ring_drop_interior`) so no stale checkpoint survives. CPU serve, sequential road,
      Metal, host snapshot cache: untouched.
- [x] `.github/workflows/fork-check.yml`: add `terminal/serve/test_cascade3_resume.py` to the
      pytest line (after `test_cascade3_kind.py`).
- [x] `docs/CASCADE3.md`: a paragraph in the prefix-cache area — one interior checkpoint per slot
      at the last 1,024-boundary of a prefill, retry/re-ask prompts hit the grid boundary, the hit
      reports RESUME/DONE cached_tokens like any ring hit, the full-ring skip logs one line. No
      speed claims (measured numbers live in the PR).

## Validation (each result appended to `.scratch/evidence.md` as it lands)

- [x] CPU build + full Cascade-3 ctest green:
      `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake
      --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3
      --output-on-failure` (16/16 passed, 20.7 s; note: `.venv/bin` must be on PATH for ninja -
      `PATH="$PWD/.venv/bin:$PATH"`).
- [x] `python3 tools/check_no_ggml.py --sources` reports 0 problems (74 files carry provenance
      wording, 0 problems).
- [x] Targeted serve test: `.venv/bin/python -m pytest terminal/serve/test_cascade3_resume.py -q`
      (record the count).
- [ ] Docker CUDA compile green for both `89` and `120` (`-Wall -Wextra`, no new warnings); copy
      the binary + `lib{cudart,cublas,cublasLt}.so.13*` + `libstdc++.so.6*` into
      `.scratch/cudalibs/`.
- [x] GPU hit script (host-run binary, `LD_LIBRARY_PATH=.scratch/cudalibs`, `timeout 900`, after an
      `nvidia-smi` occupancy check): serve the real pack, send P (n = 4,608, `n mod 1024 = 512 >=
      20`, 64 greedy tokens), P again, then P with its last 20 tokens replaced. Captured: the
      three `[c3] prefix_cache:` lines (miss / hit 4096/4608 / hit 4096/4608), the three
      `prompt_ms` values (5600.30 / 580.02 / 578.93), the RESUME lines (4096, 4096). Both hits
      read the 512-token suffix (< 1024 + 20). Driver: `.scratch/gpu_drive.py` (one GEN per DONE —
      a batched stdin lets the reader thread's trailing QUIT cancel the first request).
- [x] Parity: sha256 of requests 1 and 2's 64-token greedy outputs EQUAL
      (`24246f33d1051b18b51a3057d2c41b05493ddf0653dc86cafe4ebb7918f97fe0`), measured with
      `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0`; with the default env the output
      varies run-to-run ON THE BASELINE TOO (cpu-miss pool path vs card path — pre-existing,
      reported in the PR). Request 3's sha is identical across all five runs and both binaries
      (hit road == full-prefill road, output-neutral).
- [x] Perf: cold-prompt prefill of P (n = 4,608), 3 runs on the baseline binary vs 3+ on the new
      binary, same machine, same env, prompt_ms recorded side by side: base B/C/D mean 4487.9 ms
      (spread 87) vs new ~4553 (spread ~100) — ~ +60 ms (~1.4%), near the run spread; the grid
      clip never splits a chunk from a 512-aligned start (chunk 512 <= clip distance), so the only
      structural addition per cold prefill is one interior save (47.6 MiB D2D + one sync). The
      retried prompt: 580 ms via the interior hit vs 4524 ms baseline full re-read (7.8x).
- [x] Re-run the CPU ctest + cleanroom steps one final time on the finished branch (the Fork check
      contract), rebase onto latest `main` (record the new rebase-point SHA), push, and open the
      PR `[Engine] Cascade-3: one interior prefix checkpoint so a retried or re-asked long prompt
      is not read twice` with the fork's PR template verbatim: a "what was run" list (command,
      machine, count per check) and a "Not run" list (Metal build, RTX 5060 Ti / chudmax
      re-measurement, sm_120 on hardware, CPU-serve interior saves).
      Rebased onto 160e88f52 (PR #169 merged mid-flight; clean replay; ctest 17/17, cleanroom 0
      after the rebase; sm_89 binaries rebuilt from both heads and the drive re-run: parity
      A==A2 sha 24246f33..., hits at the grid point reproduced).
- [x] Watch the Fork check to green; fix it if red. Clean `.scratch/` of anything not needed as
      evidence.

## Done when

Every requirement.md acceptance criterion (1-6) is met and its evidence is pasted in the PR.
