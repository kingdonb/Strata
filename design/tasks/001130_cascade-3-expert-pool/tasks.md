# Implementation Tasks: Cascade-3 Route Replay Tool (Part 1)

All items done. Reviewer points (approval 2026-12-24) marked (R#).

- [x] Branch from fork `main` (`89d7f2462`); code regions confirmed where the
      spec says (`prefill_chunk` admission/counting, `bench_eviction.py`
      `encode`/`run`/`Lru.prefill` (pairs are (layer, expert) tuples),
      `cascade3_block_compare.read_dump`, the fork-check pytest list)
- [x] Write `tools/cascade3_route_replay.py`: both readers (dump via
      `read_dump`, upstream records with the layer-drop pass rule and
      one-line truncated/out-of-range refusals), the `engine` policy, `best`
      (ties: skip the new expert, `>=` (R4)), `bench_eviction.run` reuse for
      `lru`/`lfu-decay` with `prefill_pairs=list(reversed(warm))` (R1),
      `--warm-bos` (refuses slots < warm experts, one line, exit 1 (R2)),
      block count from dump header / max layer + 1 / `--blocks N`, refuses
      layers >= 23 and experts >= 128 (R3), the three stats, per-slot policy
      tables, `--json FILE`, `--slots` required with no default (R7), exit
      0/1/2
- [x] Embed the coordinator's calibration command block in `--help` verbatim
      with the reviewer's fix (R5): `resident_experts=` and `[c3] perf`
      grepped in prose.err, `DONE` grepped in prose.out; both CPU switches
      off, the `GEN 1` serve line, the 0.1% gap rule, the
      `--vram-experts-mb 13874` / `--slots 2592` repeat
- [x] Write `tools/test_cascade3_route_replay.py` (unittest + subprocess,
      local `write_dump`/`write_records` helpers, `random.Random(42)`
      real-size trace): every pinned case from design.md's test table,
      both-format equivalence on results/overlap/top_n/pass segmentation
      (R6), the lru `--warm-bos` == hand-loop equivalence check (R1),
      `best`@3-slots pinned 5/5/0 (R4), the refusal cases, `--slots`
      missing → exit 2 (R7)
- [x] Add `tools/test_cascade3_route_replay.py \` to the fork-check pytest
      list after `tools/test_cascade3_block_compare.py \`
- [x] `python3 -m pytest tools/test_cascade3_route_replay.py -q` → **9
      passed** (2.42 s); `python3 tools/check_no_ggml.py --sources` → 0
      problem(s); `git status` shows only the three intended files (no
      `engine/`, no `terminal/data/settings-register.json`); neighbor
      `tools/test_cascade3_block_compare.py` still 13 passed
- [x] Measured the real-size trace's wall time: **0.29 s** (bound 60 s)
- [x] Folded the reviewer's corrections into design.md/requirements.md and
      finalized `pr-body-draft.md` with the real counts, the measured time
      and the "Not run" list; the coordinator opens the PR
- [x] Merged `origin/main` (already an ancestor), pushed
      `feature/001130-cascade-3-route-replay` (head commit `8eba595de`,
      3 files, 794 insertions), branch is mergeable

Notes for the next agent (Part 2 or fixes):

- Keep every sim in ONE code space: `BestSim` first mixed BE-encoded int
  codes (play) with `(block, expert)` tuples (warm) and crashed on heap ties.
  The BE-encoded list is only for `bench_eviction.run`.
- A parity dump is `[blocks][tokens][topk]` — a fixture written token-major
  reads as a different valid trace with no error.
- Upstream `Lru.prefill(pairs)` reads its list as a ranking (head = MRU):
  pass `list(reversed(chronological_seats))`; the hand-loop equivalence test
  pins 2/12/11 on the engine-rule trace at 5 slots.
- The engine prints DONE on stdout, resident_experts=/[c3] perf on stderr.
