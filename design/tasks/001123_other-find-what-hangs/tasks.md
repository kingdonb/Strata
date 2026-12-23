# Implementation Tasks: Measure Serve Test Suite Hangs on Main After the v0.2.41 Sync

## Setup

- [ ] Confirm repo state: `cd /home/retro/work/Strata && git log --oneline -1` shows `6286538a8` on `main`; record `python3 --version` (3.13.7), pytest version and machine (12 cores, 62 GB RAM) in `.scratch/serve_hang/notes.md`.
- [ ] Create `.scratch/serve_hang/` and the empty progress file `.scratch/serve_hang/progress.tsv` with header `file<TAB>seconds<TAB>exit<TAB>last_line`.

## Serve sweep (292 files, alphabetical, one at a time, foreground)

- [ ] For each file from `ls terminal/serve/test_*.py`: run from `terminal/` `timeout 300 ../.venv/bin/python -m pytest -q -p no:cacheprovider -x serve/<file>`, append one TSV row (file, seconds, exit code, pytest's last line) after the run. Do not stop at failures; a fast failure is a row, not work.
- [ ] Resume rule: after any interruption, rerun `ls terminal/serve/test_*.py` and skip files already present in the TSV.
- [ ] Batch rule (only if strict one-call-per-file pacing turns out too slow): sequential foreground `for` loop, one pytest at a time, TSV appended per file, batch ends within ~5 min wall. Never xdist, never background.

## Hang analysis (files with exit 124)

- [ ] Rerun each timed-out file with `timeout 400 ../.venv/bin/python -X faulthandler -m pytest -q -p no:cacheprovider -x -o faulthandler_timeout=120 serve/<file>`, saving output to `.scratch/serve_hang/<file>.stack.txt`.
- [ ] For each dump: name the test and the line it is stuck on (socket accept/read, thread join, subprocess wait, lock); add a TSV note row or a summary file entry.
- [ ] Classify (a): quote the stack line and name the missing sandbox resource; only when the wait is on something this box does not have.
- [ ] Classify (b): `git fetch origin --tags`; if the `v0.2.41` tag is absent use `b931c3063` (`80d52c66f^2`). `git worktree add .scratch/upstream-v0241 b931c3063`, run only the hanging file there from its `terminal/` dir with the same command shape. Same hang ⇒ upstream's; record and move on.
- [ ] Classify (c): only after (b) is disproven — `git diff b931c3063 6286538a8 -- <file> <module-under-test>` and `git log --oneline b931c3063..6286538a8 -- <paths>` to name the fork change; spend one short look for the same class of fix in upstream engines (`git log --oneline -i --grep=<word> -- engine/src`) and note it.
- [ ] If any (c): implement the smallest fix + a regression test that would have caught it (hermetic: no network, no real GPU). No skipping tests.

## Fork's own tests (if time allows)

- [ ] Run the same sweep for `ls terminal/tests/terminal/test_fork_*.py` (4 files: private_run_configs, train_policy, wolf_e2e, wolf_release); record rows in the same TSV. State plainly if skipped.

## Deliverables

- [ ] Write docs/FORK.md: short section under "CI in the fork" — measured date, commit `6286538a8`, Python 3.13.7, sandbox description; the under-60 s fast set (count + compact list, exceptions named) as a candidate list for the Fork check. Do not edit `.github/workflows/fork-check.yml`.
- [ ] Remove the `.scratch/upstream-v0241` worktree; keep `.scratch/serve_hang/` (gitignored) for the PR evidence.
- [ ] Rebase onto `main`, open the PR titled `[Other] …` with: the full table (all 292 rows, collapsed `<details>` in the body, or a committed `docs/` table file if the body is unwieldy), per-hang test + stack line + classification, the (c) fix + test if any, run/not-run lists with exact commands, machine, counts; if nothing hangs, say so plainly with the total wall time.
- [ ] Before pushing: `python tools/check_no_ggml.py --sources` (expect 0 problems); if any repo code changed, also run the Fork check's own pytest file list and the Cascade-3 CPU CMake+CTest. Do not run full `tools/check` (guidelines §3).
