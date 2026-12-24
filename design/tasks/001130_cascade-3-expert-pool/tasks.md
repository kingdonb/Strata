# Implementation Tasks: Cascade-3 Route Replay Tool (Part 1)

Commit and push after every finished step; end each turn with one line naming
the next step.

- [ ] Branch from fork `main` (`89d7f2462` or later); confirm the code regions
      named in design.md are where the spec says (`c3_gpu_engine.cu`
      `prefill_chunk` admission/counting, `bench_eviction.py` `encode`/`run`,
      `cascade3_block_compare.read_dump`, the fork-check pytest list)
- [ ] Write `tools/cascade3_route_replay.py`: both readers (dump via
      `read_dump`, upstream records with the layer-drop pass rule and
      one-line truncated/out-of-range refusals), the `engine` policy, `best`,
      `bench_eviction.run` reuse for `lru`/`lfu-decay`, `--warm-bos`, the
      three stats, per-slot policy tables, `--json FILE`, exit codes 0/1/2
- [ ] Embed the coordinator's calibration command block in `--help` verbatim
      from design.md (both CPU switches off, the `GEN 1` serve line, the
      0.1% gap rule, the `--vram-experts-mb 13874` / `--slots 2592` repeat)
- [ ] Write `tools/test_cascade3_route_replay.py` (unittest + subprocess,
      local `write_dump` helper, `random.Random(42)` real-size trace): every
      pinned case from design.md's test table, including both-format
      equivalence and the two cut-off refusals
- [ ] Add `tools/test_cascade3_route_replay.py \` to the fork-check pytest
      list after `tools/test_cascade3_block_compare.py \`
- [ ] Run `python3 -m pytest tools/test_cascade3_route_replay.py -q` and
      record the count; run `python3 tools/check_no_ggml.py --sources`
      (expect 0 problems); `git status` must show no file under `engine/`
      and no `terminal/data/settings-register.json` change
- [ ] Measure the real-size trace's wall time (fixed seed) and record it for
      the PR; it must be under 60 s
- [ ] Finalize `pr-body-draft.md` (this folder) with the real test counts,
      the measured time, and the "Not run" list (real traces, calibration
      against the engine, any card); the coordinator opens the PR
- [ ] Rebase onto the current fork `main`, push the branch, and report the
      branch name plus what was and was not run
