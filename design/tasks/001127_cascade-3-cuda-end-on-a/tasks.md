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
- [ ] Extract the live-stash eligibility rule into `c3_host_snap_cache.hpp`
      (kv_pos, live_size, dirty, budget) and extend `c3_host_snap_cache_test.cpp`
- [ ] Add the per-slot dirty flag to GpuEngine: set false on any failed bridge call in a
      step; cleared by a successful `reset_slot_`; the live-stash branch refuses a dirty
      slot with one log line

## F4 — Failed restore leaves the reset state
- [ ] In the .cu engine's restore path: on any failure after the Mamba-2 write, re-zero
      the slot's Mamba-2 pools (engine-level all-or-nothing; update `restore_host_snap_`'s
      comment; caller-side reset only if the user answered open question 1 with the
      ticket's wording)
- [ ] Add the `test_fail_restore_kv_copy()` hook in the style of `test_fail_prefix_copy()`

## F5 — NaN reported, not answered
- [ ] Add the `non_finite` field to `C3GpuArgmaxPartial`; the partial kernel ORs
      `!isfinite` into it; both final kernels reduce and write the flag
- [ ] Widen the per-step pinned-stage readback (token + flag, 4 → 8 bytes) on the greedy,
      sampled and prefill-tail roads, including the graphs road's captured copy node;
      verify parity is untouched on finite rows
- [ ] Host checks the flag once per step where the token comes back and answers
      `non_finite_logits`; the staged-row fallback road gets the free host-side
      `isfinite` scan; drop any road that needs a new synchronize and say so in the PR

## F6 — Checkpoint-pair OOM does not fail a finished prompt
- [ ] Write down the contract finding (what depended on the final save staying fatal) in
      the PR and in the code comment at `save_interior_checkpoint_`
- [ ] In `take_ckpt_pair_`: on a fresh-alloc OOM, evict the ring's LRU entry and reuse
      its pair; when the ring has no entry, return a skip outcome; keep the full-pool
      evict path and the sticky-error consumption unchanged
- [ ] In `save_slot_checkpoint_`: treat the skip outcome as one log line and success —
      the request is answered; every other error keeps its road (fatal → F1 first)

## On-card tests (gpu/ standalone CMake, the OOM-test shape)
- [x] New `.cu` test: small synthetic engine (real dims, `M*E`, BF16, attached synthetic
      weights) covering F2 (planted failure between `start_async` and `wait`, 10x
      back-to-back stress), F4 (planted KV-copy failure → pools re-zeroed), F5 (poisoned
      weights → `non_finite_logits` on greedy and sampled; finite rows unchanged);
      register in `engine/src/cascade3/gpu/CMakeLists.txt`
      — F4/F5 cases belong to PR 2; PR 1 ships the F2 cases
      (`c3_gpu_join_guard_cuda_test`: 79 checks, 0 failures on the card)

## Checks (in this order)
- [x] `python3 tools/check_no_ggml.py --sources` — 0 problems
- [x] CPU CMake + CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` (skip `tools/check --only py-tests` per project rule 3) — 21/21 passed
- [~] Docker CUDA compile inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-Wall -Wextra`: sm_89 and sm_120 — sm_89 clean; sm_120 next
- [x] On-card runs of the new `.cu` test + the OOM test + the sampling tests on the sandbox RTX 4000 SFF Ada (`nvidia-smi` first: 1.88/20 GiB used; nothing killed; model loaded only while measuring) — join-guard 79/79, fatal road 41/41, the 6 existing on-card tests all green
- [ ] Delete the build folders and the CUDA libraries under `.scratch/`; say so in the PR

## Pull request
- [ ] Rebase onto `main`, fill `.github/pull_request_template.md` verbatim and in order
- [ ] Title `[Engine] Cascade-3 CUDA: end on a fatal GPU error so the server restarts it; no half state after a failed request`
- [ ] Body: what was run (exact command, machine, count per check) + the "Not run" list
      (the real 30B pack on `chudmax`: equal tokens before/after, decode and prefill
      speed before/after, three runs each; Metal build; the 3+ slot OOM case) + which
      step could cost speed (F5's one extra write and 4 readback bytes per step) + the
      F3/F6 wiring-coverage note + the contract finding from F6
