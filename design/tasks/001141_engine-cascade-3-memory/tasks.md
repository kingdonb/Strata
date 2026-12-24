# Implementation Tasks: Cascade-3 honors --vram-reserve-mib and starts without it on older engines

Work in `/home/retro/work/Strata` on a branch from the newest `main`. Commit subjects use
`feat(cascade3): ...`, `fix(serve): ...` or `test(cascade3): ...`; check the hook's exit code
(`| tail` hides a refusal). Push after every commit. Keep every scratch artifact under
`.scratch/`. Budget: under 250 changed lines with tests; if one step grows past ~60 lines,
split it. Every new test is run red against the unmodified tree first and the run is recorded
in the PR draft.

- [x] Record the red runs: check out `main`, run the three test steps below against the
      unmodified tree (plan-binary comparisons, die-stderr cases, kind tests), paste the
      outputs into the PR draft's Validation section.  Recorded in `.scratch/red_record.md`:
      all four engine cases exit 2 ("unknown argument"); the kind assert fails (the flag
      passes through today); baseline CTest 22/22.
- [x] Step 1 — `feat(cascade3): take --vram-reserve-mib` (97c0fdcc0): `Args.vram_reserve_mib`
      (-1 default), parse branch with the three rejections, `usage()` block, the
      comment-block sentence, `plan_line()` feeds `in.vram_reserve_bytes`,
      `kC3EngineVersion` → `0.1.93.3`, the `docs/FORK.md` version line, and the three parsing
      cases in `c3_die_stderr_test.cpp`.  CTest 22/22 green; the 512-identity and the deltas
      eyeballed green before commit.
- [x] Step 2 — `feat(cascade3): the pool and the plan keep the named reserve` (2eaae3d5d):
      the reserve threaded through `load`/`load_pack` → `compute_resident_slots` (both
      `slots_for` calls, `largest_holdable_tokens`), the too-big refusal (only when the
      option was given) before the `--vram-experts-mb` cap, and `c3_plan_reserve_test.cpp` +
      CMake entry.  CTest 23/23 green.  Note: at the plan line (scratch 240 MiB included)
      the 0-vs-512 delta is 96 experts, not the scratch-less 95 (the slack); 287 fewer at
      2048 matches the review's hand check.
- [x] Step 3 — `fix(serve): an older strata-cascade3 starts without the saved reserve`
      (98ab66425): `cascade3_kind.exe_version()` (the hy4 probe shape: `<exe> --version`,
      lib_dirs + quiet_crash_env, 10 s, cached per file (path, mtime, size), one hardening
      over hy4 — the exe is made absolute first, so a relative hand config cannot miss),
      `knows_vram_reserve()` against "0.1.93.3" via `_version_key`, the drop-and-note in
      `engine_args()` asked only when the option is present, and five kind tests faking
      `subprocess.run` (keeps for 0.1.93.3; drops for 0.1.93.1 / empty / timeout / another
      name, note once; no probe without the option; a value that merely holds the text
      stays).  pytest 24 passed + 78 subtests; the real built binary answers 0.1.93.3 and
      keeps the pair.
- [~] Step 4 — `feat(cascade3): the metal road says the reserve does nothing, docs`
- [ ] Step 4 — `feat(cascade3): the metal road says the reserve does nothing, docs`: the Metal
      one-line condition + message, and the `docs/CASCADE3.md` section (option, default,
      plan/pool agreement, too-big sentence, Metal line, Terminal note, 0.1.93.3 gate note).
      Commit; push.
- [ ] `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] Docker CUDA compile of `strata-cascade3` with `-Wall -Wextra`
      (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `CMAKE_CUDA_ARCHITECTURES=89`, then a second
      configure with `120` to verify the Blackwell release shape).
- [ ] Full CPU CTest run of the engine tree (`.scratch/build-c3`), and record the counts.
- [ ] Count the diff (`git diff main...HEAD --stat`): under 250 changed lines; if over, stop,
      push what is green, and say what moves to the next ticket.
- [ ] Fill `pr-draft.md` in this folder (`.github/pull_request_template.md` verbatim and in
      order; "Not run" lists Metal build, the real 16 GB card numbers, the growth-road change)
      and rebase onto `main` (say which commit) before handing it to the coordinator.

Not in this ticket (say so in the PR): any change to `ensure_kv_capacity_`/`rebuild_pool`
(the owner answered: none — the unwind runs before the rebuild), `runconfig.py`, any other
family, any benchmark sweep.
