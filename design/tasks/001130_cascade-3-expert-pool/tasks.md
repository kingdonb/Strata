# Implementation Tasks: Cascade-3 Route Replay Tool (Part 1)

Commit and push after every finished step; end each turn with one line naming
the next step. Reviewer points (approval 2026-12-24) are folded in and marked
(R#).

- [x] Branch from fork `main` (`89d7f2462`); code regions confirmed where the
      spec says (`prefill_chunk` admission/counting, `bench_eviction.py`
      `encode`/`run`/`Lru.prefill` (pairs are (layer, expert) tuples),
      `cascade3_block_compare.read_dump`, the fork-check pytest list)
- [~] Write `tools/cascade3_route_replay.py`: both readers (dump via
      `read_dump`, upstream records with the layer-drop pass rule and
      one-line truncated/out-of-range refusals), the `engine` policy, `best`
      (ties: skip the new expert, `>=` (R4)), `bench_eviction.run` reuse for
      `lru`/`lfu-decay` with `prefill_pairs=list(reversed(warm))` (R1),
      `--warm-bos` (refuse when slots < warm experts (R2)), block count from
      dump header / max layer + 1 / `--blocks N`, refuse layers >= 23 and
      experts >= 128 (R3), the three stats, per-slot policy tables,
      `--json FILE`, `--slots` required with no default (R7), exit 0/1/2
- [ ] Embed the coordinator's calibration command block in `--help` verbatim
      with the reviewer's fix (R5): `resident_experts=` and `[c3] perf`
      grepped in prose.err, `DONE` grepped in prose.out (the engine prints
      protocol lines on stdout); both CPU switches off, the `GEN 1` serve
      line, the 0.1% gap rule, the `--vram-experts-mb 13874` / `--slots
      2592` repeat
- [ ] Write `tools/test_cascade3_route_replay.py` (unittest + subprocess,
      local `write_dump` helper, `random.Random(42)` real-size trace): every
      pinned case from design.md's test table, both-format equivalence
      compared on results/overlap/top_n/pass list (R6, not whole JSON), the
      lru `--warm-bos` == hand-loop equivalence check (R1), `best`@3-slots
      pinned 5/5/0 (R4), the two cut-off refusals, `--slots` missing → exit
      2 (R7)
- [ ] Add `tools/test_cascade3_route_replay.py \` to the fork-check pytest
      list after `tools/test_cascade3_block_compare.py \`
- [ ] Run `python3 -m pytest tools/test_cascade3_route_replay.py -q` and
      record the count; run `python3 tools/check_no_ggml.py --sources`
      (expect 0 problems); `git status` must show no file under `engine/`
      and no `terminal/data/settings-register.json` change
- [ ] Measure the real-size trace's wall time (fixed seed) and record it for
      the PR; it must be under 60 s
- [ ] Fold the reviewer's corrections into design.md/requirements.md and
      finalize `pr-body-draft.md` (this folder) with the real test counts,
      the measured time, and the "Not run" list (real traces, calibration
      against the engine, any card); the coordinator opens the PR
- [ ] Merge `origin/main` into the branch, push
      `feature/001130-cascade-3-route-replay`, and report the branch name
      plus what was and was not run
