# Implementation Tasks: Cascade-3 CUDA: End on a Fatal GPU Error, No Half State

Work on a branch off main `8c5f01d65`; rebase onto `main` before opening the PR and say
which commit. Keep the whole change under ~600 lines. Results to `.scratch/` as you go;
turns are short — tick items as they land.

## F1 — Fatal road
- [x] Add `engine/src/cascade3/c3_fatal_gpu.hpp`: `c3_gpu_fatal_text()` (dsv41's keyword
      list verbatim), `[[noreturn]] c3_die_gpu_fatal()` (stderr line, stdout
      `ERR fatal GPU error: <reason>`, `std::_Exit(3)`), and the `C3_INJECT_FATAL` /
      `C3_INJECT_FATAL_ONCE` file-scope injection helpers (dsv41's shape)
- [x] Wire the fatal check into every GpuEngine failure site in `c3_main.cpp`
      (ring-hit restore, `restore_host_snap_`, `decode_tok_`, `prefill_chunk_`,
      `sample_next_`, `reset_slot_`, `save_slot_checkpoint_`, `take_ckpt_pair_`,
      `save_interior_checkpoint_`, `fill_live_snap_`, `fill_pair_snap_`) — before the
      ordinary error return, OOM text must classify non-fatal
- [x] Fire the injection at the top of `GpuEngine::step` (weights-unloaded engines reach it)
- [x] CPU test `c3_fatal_gpu_test.cpp`: the decision table (fatal list matches; OOM and
      ordinary texts do not) + the die helper under fork (both lines, exit 3) + the
      spawned-binary road test (`--serve` without weights, `C3_INJECT_FATAL=1`, GEN →
      the line and exit 3; without the env → plain `ERR`, alive; the ONCE variant across
      a restart); register it in `engine/src/cascade3/CMakeLists.txt` like the others
      — note: the road part reports SKIP for a CPU-only binary (the standalone configure
      defaults `STRATA_CASCADE3_CUDA` off); it runs on the CUDA build

## F2 — CPU-miss worker join
- [x] Add the armed scope guard in `run_expert_section_` (arm after `start_async` when
      `n_cpu > 0`; destructor waits when armed; the normal path disarms after the
      existing wait); leave the prefill road and the `fail_m` return alone

> Split decision (reviewer's size rule): F1+F2 with their tests is already ~600 lines,
> so this ships as **PR 1 = F1 + F2** and **PR 2 = F3–F6**. The on-card guard test and
> the CUDA compile/on-card checks below belong to PR 1.

## F3 — Dirty-slot stash refusal
- [x] Extract the live-stash eligibility rule into `c3_host_snap_cache.hpp`
      (kv_pos, live_size, dirty, budget) and extend `c3_host_snap_cache_test.cpp`
      — the anti-swap test: dirty=true must refuse even with agreeing lengths
- [x] Add the per-slot dirty flag to GpuEngine: any failed step call sets it TRUE
      (decode/prefill/sample/the ring-hit restore); cleared by a successful `reset_slot_`,
      a successful ring-hit restore, a successful host-snap restore, and a completed
      prefill call; the live-stash branch refuses a dirty slot with one log line

## F4 — Failed restore leaves the reset state
- [x] Engine-level all-or-nothing restore (`C3GpuEngine::restore_host_snap_slot` + the
      bridge `c3_gpu_bridge_restore_host_snap_slot`): on any failure the Mamba-2 pools are
      re-zeroed; if the re-zero itself fails the status is >0 and the caller FAILS the
      request and marks the slot dirty (the reviewer's correction 4)
- [x] Add the `test_fail_restore_kv_copy()` hook in the style of `test_fail_prefix_copy()`
- [x] The caller's status shape: 0 = restored (clean), 1 = reset-state road (log + full
      prefill follows), 2 = fail the request; `restore_host_snap_` returns the status

## F5 — NaN reported, not answered
- [x] Add the `non_finite` field to `C3GpuArgmaxPartial`; the partial kernel ORs
      `!isfinite` into it; both final kernels reduce and write the flag
- [x] Widen the per-step pinned-stage readback (token + flag, 4 → 8 bytes) on the greedy,
      sampled and prefill-tail roads, including the graphs road's captured copy node;
      parity is untouched on finite rows (the sampler test's 237 checks, the greedy
      argmax's token is the finite row's argmax)
- [x] Host checks the flag once per step where the token comes back (`decode_tok_`,
      `sample_next_`, `prefill_chunk_`) and answers `non_finite_logits` + marks the slot
      dirty (the reviewer's correction 6); the staged-row fallback road gets the free
      host-side `isfinite` scan; tail 0 clears the flag; no new synchronize anywhere

## F6 — Checkpoint-pair OOM does not fail a finished prompt
- [x] Write down the contract finding (what depended on the final save staying fatal) in
      the code comment at `save_interior_checkpoint_` and in the decision's comment:
      a skipped save only costs a slower next turn (the ring is an optimization, the live
      state stays the truth); with F1 in place real GPU failures on the save end the
      engine anyway, and the save copy's non-OOM failure keeps failing the request - only
      the pair-allocation OOM changes road
- [x] In `take_ckpt_pair_`: report the fresh-alloc OOM via `*was_oom`; in
      `save_slot_checkpoint_`: the shared decision reuses the ring's LRU pair (evict +
      one retry) or skips with one log line; the request is answered; the interior save
      never evicts (its road keeps the skip + log)
- [x] Extract the decision as the pure `c3_ckpt_pair_failure_decision` in
      `c3_prefix_cache.hpp`, tested on the CPU for both callers
      (`c3_prefix_cache_test`)

## Checks (in this order)
- [x] `python3 tools/check_no_ggml.py --sources` — 0 problems (also re-run after F3-F6)
- [x] CPU CMake + CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` (skip `tools/check --only py-tests` per project rule 3) — 21/21 passed, re-run green after F3-F6; 22/22 re-run green after the final rebase (an upstream sync added one test)
- [x] Docker CUDA compile inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-Wall -Wextra`: sm_89 and sm_120 — both clean after F3-F6 and again on the final rebased code (75/75 targets each)
- [x] On-card runs of the new `.cu` test + the OOM test + the sampling tests on the sandbox RTX 4000 SFF Ada (`nvidia-smi` first: 1.88/20 GiB used; nothing killed; model loaded only while measuring) — PR 1: join-guard 79/79, fatal road 41/41; PR 2 re-run: join-guard 93/93 (F4 cases in), sample 237/237 (F5 cases in), the 5 other on-card tests green, fatal road 41/41 again; all re-run green after the final rebase (the rebase took the maintainer's comment-placement fix 1d23c3a03, one conflict resolved)
- [x] Delete the build folders and the CUDA libraries under `.scratch/`; say so in the PR

## Pull request
- [ ] Rebase onto `main`, fill `.github/pull_request_template.md` verbatim and in order
- [ ] Title `[Engine] Cascade-3 CUDA: end on a fatal GPU error so the server restarts it; no half state after a failed request`
- [ ] Body: what was run (exact command, machine, count per check) + the "Not run" list
      (the real 30B pack on `chudmax`: equal tokens before/after, decode and prefill
      speed before/after, three runs each; Metal build; the 3+ slot OOM case) + which
      step could cost speed (F5's one extra write and 4 readback bytes per step) + the
      F3/F6 wiring-coverage note + the contract finding from F6
