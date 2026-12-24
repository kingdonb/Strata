# Implementation Tasks: Measure Serve Test Suite Hangs on Main After the v0.2.41 Sync

## Setup

- [~] Confirm repo state: `cd /home/retro/work/Strata && git log --oneline -1` shows `6286538a8` on `main`; record `python3 --version` (3.13.7), pytest version and machine (12 cores, 62 GB RAM) in `.scratch/serve_hang/notes.md`.
- [ ] Create feature branch `feature/001123-measure-serve-test-suite` from `main`; create `.scratch/serve_hang/` with `progress.tsv` (header `file<TAB>seconds<TAB>exit<TAB>last_line`), `all.txt`, `remaining.txt`.

## Serve sweep (292 files, alphabetical, reviewer's batch rule)

- [x] Sweep in sequential foreground batches from `terminal/`: per batch, a `for` loop over `remaining.txt`, one pytest at a time `timeout 300 ../.venv/bin/python -m pytest -q -p no:cacheprovider -x serve/<file>`, TSV row appended after each, batch breaks before the next file once ~150 s elapsed (batch ≲4 min). Never background, never xdist. Repeat until `remaining.txt` is empty.
  - DONE: 292/292 files, 9 batches, sweep sum **1500 s**. 285 passed, 6 failed fast, 1 timeout. Slow-but-passing: test_stream_ownership.py 190 s, test_server.py 150 s.
- [ ] After each ~3 batches (and at sweep end): push helix-specs progress; resume rule after any interruption = files already in the TSV are skipped.

## Named report (reviewer note 3)

- [x] Report `serve/test_web_tool_rows.py` and `serve/test_frontend.py` by name with their whole-file times from the sweep, plus a timed run of `serve/test_frontend.py -k PerRoundThinkingIsCarriedOntoTheRedesign`.
  - test_web_tool_rows.py: 7 passed, 0.21 s. test_frontend.py: 53 passed + 157 subtests, 0.61 s. -k run: 1 passed, 52 deselected, 0.15 s, exit 0. All green for the other engineer's Fork-check addition.

## Stats (the PR's first answer)

- [x] Sum the per-file seconds; state plainly whether the total is above 1,500 s (the longest the earlier run waited). Count pass / fail / hang; list files ≥60 s and their times.
  - **Sum = 1500 s — the suite is exactly as long as the earlier run's whole wait; the v0.2.40-era "hang" is the suite's length, not a hang.** Sweep: 285 pass / 6 fail / 1 hang. ≥60 s: test_vision_workdir.py 300 s (timeout), test_stream_ownership.py 190 s, test_server.py 150 s.

## Hang analysis (files with exit 124)

- [x] Rerun each timed-out file with `timeout 400 ../.venv/bin/python -X faulthandler -m pytest -q -p no:cacheprovider -x -o faulthandler_timeout=120 serve/<file>`, output to `.scratch/serve_hang/<file>.stack.txt`.
- [x] For each dump: name the test and the line it is stuck on (socket accept/read, thread join, subprocess wait, lock); record in `.scratch/serve_hang/causes.md`.
  - test_a_picture_is_read_after_the_folder_of_a_running_reader_returns stuck at `server.py:4281` (`with self.lock:` in restart) ← `server.py:4497` (encode's restart-under-encode) — the test's stand-in uses a plain `threading.Lock()` (`test_vision_workdir.py:100`) where the real Vision uses `RLock`: self-deadlock.
- [x] Classify (a): none — no hang waits on a missing sandbox resource.
- [x] Classify (b): **the one hang is (b)** — identical stack on upstream worktree `b931c3063` (`restart` at upstream server.py:4240 ← `encode` at 4456 ← same test line 111); test file byte-identical between trees; path introduced by upstream `15f0bde36`.
- [x] Classify (c): no fork-only hangs.
- [x] (c) fix: n/a — no (c) hangs.

## Failing-file analysis (reviewer note 5)

- [x] For every file that failed (exit not 0 and not 124): record pytest's last line in `.scratch/serve_hang/failures.md`; run only the failing files on upstream `b931c3063` the same way; mark each "also fails upstream" / "fork-only".
  - (b) also-fails-upstream, identical: test_dsv41_1214.py (`strata_tokenizer` missing), test_expert_heat.py (experts-tab regex), test_monitor.py (innerHTML in monitor JS), test_vision_elastic_http.py (12× `400 != 503`).
  - (c) fork-only: test_web_follow.py (passes upstream), test_web_thinking_rounds.py (fork-added file, absent upstream). Root cause: the fork's v0.2.41 merge dropped `followText` (kept inlined in `fillRoundThinking`) and did not carry these two pins onto the new contract.
- [x] Do not fix failures unless the cause is a fork change of a few lines; name which those are and stop.
  - The two (c) fixes applied (test-only, few lines each): test_web_thinking_rounds.py `test_the_page_uses_it` (3 pins → the new fillRoundThinking/keep-by-shell contract); test_web_follow.py `box()` harness re-pointed to `fillRoundThinking` + 2 call-site pins. Both green after fix (6 passed / 5 passed). The four (b) failures left untouched, named in failures.md.

## Fork's own tests (in scope, run last, 900 s cap)

- [x] Sweep `terminal/tests/terminal/test_fork_*.py` (4 files: private_run_configs, train_policy, wolf_e2e, wolf_release) with `timeout 900`, same TSV; analyze hangs/failures like the serve files.
  - All 4 pass: private_run_configs 0.15 s (6), train_policy 62.65 s (98+70 subtests), wolf_e2e 41.51 s (29+1 skip), wolf_release 74.91 s (129+299 subtests). No hangs, no failures.

## Reviewer's three changes (2026-12-24)

- [x] Correct the headline: `test_vision_workdir.py` is file 263 of 292; files before it sum to 1,168 s, its cap was 300 s, files after it 32 s — real work ≈1,200 s (about 20 minutes) AND one upstream test blocks the run for good (the 1,500 s wait was most likely stuck in it; the 290 s wait was only a long suite). 283 files pass under 60 s (285 pass at all on the sweep; server 150 s and stream_ownership 190 s are the other two). Fix applied to the PR text and docs/FORK.md.
- [x] Fix the deadlock in our tree: `terminal/serve/test_vision_workdir.py` `vision()` takes `threading.RLock()` (one line + comment). Ours: 5 passed, 0.19 s. Upstream `b931c3063` with the same one line in the scratch worktree: 5 passed, 0.51 s. Not pushed or posted anywhere upstream — the owner offers it there.
- [x] One full `pytest serve` run the way tools/check does it (one run, log file, polled, 1,800 s cap) → the real answer to the ticket: **it finishes.** 1,183.18 s (19:43), rc=1: 3,676 passed, 17 failed, 44 skipped, 37,310 subtests. The 17 are the 6 files the sweep named: 4 upstream-red + the 2 web files the page fix carries (web_follow 2, thinking_rounds 1, monitor 1, expert_heat 1, dsv41_1214 1, elastic_http 12 subtests). Without this PR's one line the run would never have finished (that test never returns).
- [x] Drop the two web-pin edits: `git checkout origin/main -- test_web_follow.py test_web_thinking_rounds.py`; both fail again exactly as the sweep table shows (2 failed / 1 failed) — the page fix being merged carries its own versions. Named in the PR as "two fork tests that the page fix carries".
- [x] One-line reasons for the four (b) files (reading only, no fix):
  - `test_dsv41_1214.py` — the test does `import strata_tokenizer` (line 160); the module lives at `terminal/tools/strata_tokenizer.py` and nothing on the serve run's path exposes it, so the import fails on both trees identically.
  - `test_expert_heat.py` — the v0.2.41 page has no `tab-btn-experts` at all (the experts tab became a Monitor card: `monitor-experts`, `open-experts`); the test still pins the old tab markup — stale on upstream's own tree.
  - `test_monitor.py` — the redesigned `monitor.js` contains `innerHTML` once (a constant request-row template, monitor.js:89); the test's blunt safety rule `assertNotIn("innerHTML", script)` fails on both trees.
  - `test_vision_elastic_http.py` — 12× `400 != 503`: the test's 1-byte image (`eA==`) is rejected by the image validation (`Vision.normalize` → "the image could not be read" → 400 invalid_request_error, server.py:10159-10164) BEFORE the encoder is started (probe: 0 reader children spawned), so the start-failure (503) the test pins is unreachable with an unreadable payload — identical on both trees.

## Deliverables

- [x] Write docs/FORK.md: short section under "CI in the fork" — date, commit `6286538a8`, Python 3.13.7, machine, total time, how many files pass in under 60 s each, names of the ones that do not. Do not edit `.github/workflows/fork-check.yml`.
  - Done (docs/FORK.md after the "Measured:" Fork-check paragraph). Not touched: fork-check.yml. The merge of origin/main kept the other engineer's FORK.md paragraphs (PR #185 added the two named web tests to the Fork check — both green here).
- [x] Remove the `.scratch/upstream-v0241` worktree; keep `.scratch/serve_hang/` (gitignored) as evidence.
- [x] Validation before pushing code: `check_no_ggml.py --sources` = 0 problems (74 files carry provenance wording); the Fork check's own pytest file list = 317 passed, 1 skipped, 381 subtests in 181 s; Cascade-3 CPU CMake+CTest = build OK, 18/18 in 20.7 s. No full `tools/check` (guidelines §3).
- [x] Merge `origin/main` into the feature branch (merged 12921ec5f..f0a607099 with a FORK.md conflict resolved keeping both sides), push `feature/001123-measure-serve-test-suite`, propose the PR titled `[Other] …` with: the sum-vs-1500 s answer first, the full table in a collapsed `<details>` block, per-hang test + stack line + classification, named web_tool_rows/frontend report, failing-file list with upstream comparison, run/not-run lists with exact commands, machine, counts; if nothing hangs, say so plainly with the total wall time.
  - Note: one hang exists (upstream's, proven (b)); two fork-only failures fixed with tests.
