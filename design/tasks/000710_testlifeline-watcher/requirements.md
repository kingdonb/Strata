# Requirements: Fix Lifeline Watcher Token Race in Server Suite

## Problem

CI on `main` is red: the "Minimal serving runtime" workflow's step 6 ("Run full server suite without
terminal packages", `python -m unittest discover -s serve -p 'test_*.py'` in the requirements-only venv)
fails on exactly one test (run 40210736015/job/121221201459, Linux):

```
FAIL: test_the_portable_watcher_ends_the_child_when_the_server_is_killed
  (serve/test_lifeline.py:106 — Lifeline)
AssertionError: the child outlived a killed server (watcher)
```

Step 6 had never run in CI until PR #24 (the pre-#24 smoke died at its summary regex, so the step was
skipped). Its first run surfaced this latent failure. It is not a PR #24 regression — the root cause is in
shared code (see design.md): the watcher's identity token includes the `ps` state letter, which flips
R↔S, so the watcher misreads a live child as a reused PID and exits without killing it.

## User story

- As a Strata maintainer, I want the full server suite green in the minimal-runtime workflow, so that
  step 6 is a trustworthy gate I can rely on to catch real serve/ regressions.
- As a macOS user, I want the portable watcher to actually end my engine when the server dies hard, so
  that no orphaned process keeps my GPU/model memory busy after a crash.

## Scope

Fix the identity token used by the portable watcher path in `serve/lifeline.py` (both the token the
parent computes in `_start_token` and the one the watcher recomputes in its `start_of` helper). The
state letter must not be part of the identity; the start time alone identifies a process instance.

## Acceptance criteria

1. In a requirements-only venv (per the workflow: `python -m venv` + `pip install -r requirements.txt`),
   `python -m unittest discover -s serve -p 'test_*.py'` passes: 930 tests, 0 failures; the other 929
   tests are unaffected.
2. `test_the_portable_watcher_ends_the_child_when_the_server_is_killed` passes at least 3 consecutive
   runs (it failed 3/3 deterministic before the fix on Linux).
3. The "Minimal serving runtime" workflow is green on both `push` and `pull_request` events for the PR.
4. The lifeline contract is not weakened: the assertion still requires that a hard-killed server leaves
   no living child; step 6 stays in the workflow unchanged; no test is skipped or loosened.
5. The watcher's PID-reuse invariant is preserved: it never signals a process whose start time does not
   match the token; when the start time cannot be read, it still does nothing (fail-open, as today).
6. The diff touches only `serve/lifeline.py` (plus, if the reviewer wants, a doc line). Linux
   (`PR_SET_PDEATHSIG`) and Windows (job object) launch paths are byte-identical to before; `metal/` is
   untouched.

## Constraints

- The full server suite stays in step 6 — it just earned its keep by catching this.
- Fix real or fix robust — do not weaken the assertion (the lifeline contract: a killed server must not
  leave an orphaned child).
- No `metal/` coupling. The only intentional production-behavior change is the watcher token itself,
  which is the repair (macOS uses the watcher in production; today the same race can make it silently
  not kill an orphaned engine).

## Out of scope

- `strata_control/procs.py`'s no-psutil fallback (`ps -o lstart=,stat=`) carries the same state-letter
  pattern, but it is unreachable in the venv (psutil is pinned in requirements.txt) and on Linux (the
  /proc branch runs first). Same bug class, separate concern — candidate for an upstream report, not
  this fix.
- Upstreaming the fix to `Niko1221/Strata` — owner decision (see Open Questions).

## Open Questions

1. Should this fix also be reported/PR'd upstream (`Niko1221/Strata`)? The code there is byte-identical
   (sha256-verified) and upstream's own CI shows the same commit passing on `main` and failing on
   `v0.2.6` — the race exists upstream too. Recommend yes; awaiting owner call.
