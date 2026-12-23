# Implementation Tasks: Measure Serve Test Suite Hangs on Main After the v0.2.41 Sync

## Setup

- [~] Confirm repo state: `cd /home/retro/work/Strata && git log --oneline -1` shows `6286538a8` on `main`; record `python3 --version` (3.13.7), pytest version and machine (12 cores, 62 GB RAM) in `.scratch/serve_hang/notes.md`.
- [ ] Create feature branch `feature/001123-measure-serve-test-suite` from `main`; create `.scratch/serve_hang/` with `progress.tsv` (header `file<TAB>seconds<TAB>exit<TAB>last_line`), `all.txt`, `remaining.txt`.

## Serve sweep (292 files, alphabetical, reviewer's batch rule)

- [~] Sweep in sequential foreground batches from `terminal/`: per batch, a `for` loop over `remaining.txt`, one pytest at a time `timeout 300 ../.venv/bin/python -m pytest -q -p no:cacheprovider -x serve/<file>`, TSV row appended after each, batch breaks before the next file once ~150 s elapsed (batch ≲4 min). Never background, never xdist. Repeat until `remaining.txt` is empty.
  - Progress: 193/292 done (batches 1–4, ~11 min sweep wall). 189 pass, 4 fail-fast (test_dsv41_1214.py, test_expert_heat.py, test_monitor.py +1 pending recheck), 0 hangs so far.
- [ ] After each ~3 batches (and at sweep end): push helix-specs progress; resume rule after any interruption = files already in the TSV are skipped.

## Named report (reviewer note 3)

- [ ] Report `serve/test_web_tool_rows.py` and `serve/test_frontend.py` by name with their whole-file times from the sweep, plus a timed run of `serve/test_frontend.py -k PerRoundThinkingIsCarriedOntoTheRedesign`.

## Stats (the PR's first answer)

- [ ] Sum the per-file seconds; state plainly whether the total is above 1,500 s (the longest the earlier run waited). Count pass / fail / hang; list files ≥60 s and their times.

## Hang analysis (files with exit 124)

- [ ] Rerun each timed-out file with `timeout 400 ../.venv/bin/python -X faulthandler -m pytest -q -p no:cacheprovider -x -o faulthandler_timeout=120 serve/<file>`, output to `.scratch/serve_hang/<file>.stack.txt`.
- [ ] For each dump: name the test and the line it is stuck on (socket accept/read, thread join, subprocess wait, lock); record in `.scratch/serve_hang/causes.md`.
- [ ] Classify (a): quote the stack line and name the missing sandbox resource; only when the wait is on something this box does not have.
- [ ] Classify (b): `git fetch origin --tags`; if the `v0.2.41` tag is absent use `b931c3063` (`80d52c66f^2`). `git worktree add .scratch/upstream-v0241 b931c3063`, run only the hanging file there from its `terminal/` dir with the same command shape. Same hang ⇒ upstream's; record and move on.
- [ ] Classify (c): only after (b) is disproven — `git diff b931c3063 6286538a8 -- <file> <module-under-test>` and `git log --oneline b931c3063..6286538a8 -- <paths>` to name the fork change; spend one short look for the same class of fix in upstream engines (`git log --oneline -i --grep=<word> -- engine/src`) and note it.
- [ ] If any (c): implement the smallest fix + a regression test that would have caught it (hermetic: no network, no real GPU). No skipping tests.

## Failing-file analysis (reviewer note 5)

- [ ] For every file that failed (exit not 0 and not 124): record pytest's last line in `.scratch/serve_hang/failures.md`; run only the failing files on upstream `b931c3063` the same way; mark each "also fails upstream" / "fork-only".
- [ ] Do not fix failures unless the cause is a fork change of a few lines; name which those are and stop.

## Fork's own tests (in scope, run last, 900 s cap)

- [ ] Sweep `terminal/tests/terminal/test_fork_*.py` (4 files: private_run_configs, train_policy, wolf_e2e, wolf_release) with `timeout 900`, same TSV; analyze hangs/failures like the serve files.

## Deliverables

- [ ] Write docs/FORK.md: short section under "CI in the fork" — date, commit `6286538a8`, Python 3.13.7, machine, total time, how many files pass in under 60 s each, names of the ones that do not. Do not edit `.github/workflows/fork-check.yml`.
- [ ] Remove the `.scratch/upstream-v0241` worktree; keep `.scratch/serve_hang/` (gitignored) as evidence.
- [ ] Validation before pushing code: `python tools/check_no_ggml.py --sources` (expect 0 problems); if any repo code changed, also the Fork check's own pytest file list and the Cascade-3 CPU CMake+CTest. No full `tools/check` (guidelines §3).
- [ ] Merge `origin/main` into the feature branch (merge, not rebase, once pushed), push `feature/001123-measure-serve-test-suite`, and propose the PR titled `[Other] …` with: the sum-vs-1500 s answer first, the full table in a collapsed `<details>` block, per-hang test + stack line + classification, named web_tool_rows/frontend report, failing-file list with upstream comparison, run/not-run lists with exact commands, machine, counts; if nothing hangs, say so plainly with the total wall time.
