# Requirements: Measure Serve Test Suite Hangs on Main After the v0.2.41 Sync

## Background

On the upstream v0.2.40 merge, `python tools/check --only py-serve` never finished in this sandbox: no result after 290 s, none again after 1,500 s. The cause was never found; work moved on to v0.2.41 before anyone looked. The fork's own CI ("Fork check") runs only a handful of serve test files, so a real hang in server code would reach a release unseen. Main is now `6286538a8` (upstream v0.2.41 merged, PR #183) and the next release is cut from it.

Grounded facts from the planning probe (commit `6286538a8`, Python 3.13.7, repo venv pytest 9.1.1, 12 cores / 62 GB RAM):

- `terminal/serve/` holds **292 test files** (~3,680 `def test_` matches plus unittest classes and subtests).
- `tools/check` gives py-serve its own 1800 s timeout and a `--shard I/N` option "for a machine that allows only short jobs" — the suite being merely long is a live possibility, not just a hang.
- Measured in this sandbox: `serve/test_server.py` (largest file, 545 passed / 1 skipped / 788 subtests) takes **150.66 s**; `serve/test_parser_stub.py` 0.26 s; `serve/test_web_history.py` 1.1 s. The 300 s per-file cap from the ticket is sound.
- `terminal/conftest.py` makes every test hermetic: non-loopback connects/getaddrinfo fail fast (fail, not hang), `nvidia-smi` is stubbed off PATH unless `STRATA_TEST_REAL_NVIDIA_SMI=1`, and all config/state dirs point at a temp home. Serve tests are CPU-only here; the sandbox GPU is not involved.
- The mirror has no `v0.2.41` tag. Upstream v0.2.41 tip is reachable as `80d52c66f^2` = `b931c3063`; v0.2.40 as `b107b4cdd^2` = `715c2c3b1`.

This is a **measure-first** ticket: the deliverable is a table and a cause; a code fix only if the cause is the fork's own code (classification (c) below). If nothing hangs, that is a valid result — report it plainly with the total time.

## User Stories

1. As the fork owner, I want every serve test file timed individually with its exit code, so I can tell a genuine hang apart from a suite that is simply long.
2. As the fork owner, I want each hanging test named with the exact stack line it is stuck on (socket accept/read, thread join, subprocess wait, lock), so the cause is evidence, not guesswork.
3. As the fork owner, I want each hang classified as (a) sandbox lacks something, (b) hangs on upstream v0.2.41 too, or (c) hangs only on the fork, with evidence, so responsibility is clear.
4. As the fork owner, I want the smallest possible fix plus a regression test when — and only when — a hang is fork-caused.
5. As the fork owner, I want a measured candidate list of serve test files that pass in this sandbox in under 60 s each, so the person who owns `fork-check.yml` can widen it from evidence (list only; that file is being edited by another engineer and must not be touched).
6. As a future reader of docs/FORK.md, I want the results recorded next to "CI in the fork" with machine, commit and Python version, so the measurement is reproducible and dated.

## Acceptance Criteria

All in one PR from `main` (branch may be docs-only if no code change is needed). Title starts with `[Other]`.

- [ ] A progress file `.scratch/serve_hang/progress.tsv` (columns: file, seconds, exit code, pytest's last line) has one row per pytest run, appended as each run finishes, so a restart loses nothing.
- [ ] Every file in `ls terminal/serve/test_*.py` (292 of them) ran once, one at a time, in the foreground, as `timeout 300 .venv/bin/python -m pytest -q -p no:cacheprovider -x serve/<file>` from `terminal/`. No file was skipped because an earlier one failed.
- [ ] Every file that hit the timeout (exit 124) was rerun with `timeout 400 .venv/bin/python -X faulthandler -m pytest -q -p no:cacheprovider -x -o faulthandler_timeout=120 serve/<file>` and the stack dump was kept under `.scratch/serve_hang/`.
- [ ] For every hang: the test name, the stack line it is stuck on, and the classification — (a) what the sandbox lacks, or (b) "also hangs on upstream v0.2.41" proven by running that test in a second worktree at `b931c3063`, or (c) "fork-only", proven by a diff against `b931c3063` for the code under test.
- [ ] If any hang is (c): a fix, the smallest that removes the cause, plus a test that would have caught it. No test is "fixed" by skipping it.
- [ ] The PR holds the full table — every serve test file, time, result — with the Python version (3.13.7), commit `6286538a8`, machine description and date.
- [ ] docs/FORK.md gains a short section under "CI in the fork": which serve test files pass in this sandbox in under 60 s each (the candidate list for the Fork check), explicitly not a change to `fork-check.yml`.
- [ ] The PR body lists every check that was run (exact command, machine, count, e.g. `pytest 292 files, N hung`) and a "Not run" list (e.g. Metal build, other sandboxes, upstream runners).
- [ ] If nothing hangs on `6286538a8`: the PR says so plainly and gives the total wall time of the sweep.
- [ ] Not done: no edits to `.github/workflows/fork-check.yml`; no xdist or background runs; no engine changes; no repo files outside docs/ plus (if (c)) the fixed test file(s).

## Out of Scope

- Fixing tests that fail quickly (a fast failure is a table row, not this ticket's work).
- Changing `tools/check` timeouts or sharding; changing upstream test content.
- Any engine work (`engine/src/`, including `engine/src/cascade3/`).
- Windows/macOS runner verification of the table.

## Open Questions

- The ticket says "ONE command at a time". Read strictly, that is one pytest invocation per terminal call (~292 calls, roughly 12–15 turns at the ~25-call turn limit; fine). Read loosely, short sequential foreground batches (a shell `for` loop, one pytest at a time, TSV appended per file, batch ≤ ~5 min wall) cut the call count with identical semantics. Default plan is the strict reading; is batching acceptable?
- If the under-60 s fast set turns out to be most of the directory (likely, from the calibration), should the docs/FORK.md section list every fast file (long comma list) or list the count plus the exceptions (slow/hanging files)? Default plan: count + full fast list, compact.
- If a (c) fix is needed, it lands in the same PR as the table and docs per the ticket's "Done when"; confirm one PR is wanted even if the fix is meaningful on its own.
