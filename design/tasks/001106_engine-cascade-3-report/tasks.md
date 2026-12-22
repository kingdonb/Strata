# Implementation Tasks: Cascade-3 Reports Prefix-Cache Hits to the API

Branch: `feature/001106-engine-cascade-3-report` (rebase onto `main` before the PR; say which commit).
PR title: `[Engine] Cascade-3: report prefix-cache hits to the API (RESUME n)`.
Plan of record: requirements.md's option A1 (DONE appends ` 0 0 <reused>` on a hit only). If the user picks
another option, re-read requirements.md's Open Questions before starting.

- [x] 1. Session (engine/src/cascade3/serve/c3_serve_proto.hpp): add `report_reused(size_t)` (+ `resume_said_`,
      `reused_`), reset both at the top of `run_gen`, and make `emit_done` append ` 0 0 <reused>` only when a
      report happened. `C3StepFn`'s signature stays untouched.
- [x] 2. Proto test (engine/src/cascade3/serve/c3_serve_proto_test.cpp): new `t_resume_report`, wired into
      `main` — a fake step reporting 100 prints `RESUME 100` before the first `T` line; the hit DONE's first
      five fields are byte-for-byte the old shape with ` 0 0 100` appended; a 0-report step prints no RESUME
      and the old 6-field DONE byte-for-byte (existing `check_done` untouched); a second GEN resets the state.
- [x] 3. Engines (engine/src/cascade3/c3_main.cpp): `set_resume_hook` beside `set_prefill_hooks` on
      `CpuEngine` and `GpuEngine` (default empty); call it at the CPU ring hit (after
      `restore_slot_checkpoint_`, ~L1422), the GPU ring hit (after `c3_gpu_bridge_set_kv_pos`, ~L2607) and the
      GPU host_snap hit (after a successful `restore_host_snap_`, ~L2636, reporting `snap_reuse`). A miss
      reports nothing.
- [x] 4. Serve wiring (engine/src/cascade3/c3_main.cpp): `run_serve_gpu` and `run_serve_cpu` wire
      `engine.set_resume_hook([&session](size_t n) { session.report_reused(n); });` after
      `set_prefill_hooks`. `run_serve_metal` is not wired and not changed.
- [x] 5. Docs (docs/CASCADE3.md, "Serving it" section): document the `RESUME <n>` line and the hit DONE's
      appended fields, in the docs' plain-words style.
- [x] 6. Cleanroom + builds: `python3 tools/check_no_ggml.py --sources` reports 0 problems; standalone
      `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build
      .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` all green;
      Docker CUDA compile inside `nvidia/cuda:13.0.2-devel-ubuntu24.04` with `-DCMAKE_CUDA_ARCHITECTURES=89`
      (and a second pass with `sm_120`) plus `-Wall -Wextra`, no new warnings. Skip `tools/check --only
      py-tests` and the full `tools/check` (section 3 of the project rules).
- [x] 7. Python test (terminal/serve/test_cascade3_resume.py, beside test_cascade3_kind.py): the bare
      `StrataEngine.__new__` + canned lines pattern through a real `Service` + HTTP `/v1/chat/completions` —
      the hit case asserts `cached_tokens = 100`, `cache_n = 100`, `prompt_n = prompt_tokens - 100`; the miss
      case asserts `cached_tokens = 0`. Run it plus `terminal/serve/test_cascade3_kind.py` with
      `.venv/bin/python -m pytest <both files> -q` (targeted only).
- [~] 8. One-shot GPU smoke on the sandbox Ada (the RTX 4000 SFF Ada is shared: check `nvidia-smi` first; if
      another process holds memory, wait 5 minutes and look again, up to 6 times; never kill a process you did
      not start; keep the model loaded only while measuring; wrap every command in `timeout`): load the real
      pack (`strata-cascade3 ... --serve` or `strata launch --family cascade-3`), send two turns of one
      conversation through the HTTP API, and capture the second answer's `usage` + `timings` blocks and the
      engine's `[c3] prefix_cache: hit n/...` line. `cache_n` must equal the hit line's first number. Paste
      the captured blocks into the PR.
- [ ] 9. Clean up: delete `.scratch/resume-research/` and any build/scratch artifacts before committing; check
      `git status` is clean of scratch files.
- [ ] 10. Rebase onto `main` (record the commit), propose the PR with the fill-in-the-template body listing
      what was run (exact command, machine, count — e.g. `ctest 10/10`, `pytest 3 passed`, cleanroom 0
      problems, Docker sm_89/sm_120 compiled) and a "Not run" list (Metal build; the real pack on chudmax;
      sm_120 on hardware; the full Python suite), then verify the fork check goes green.

Notes for whoever implements: turns are short (~25 tool calls) — run step 1-2 as one unit (edit + build +
test), tick as you go, and end every turn with one line naming the next step. The Python test of step 7 must
not depend on `.scratch` (delete step 9's probe first).
