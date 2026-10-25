# Design: Fix Lifeline Watcher Token Race in Server Suite

## Root cause (measured, not inferred)

The failing test forces the portable watcher (`STRATA_LIFELINE=watcher`): a fresh interpreter ("server")
starts a `python -c "import time; time.sleep(600)"` child through `lifeline.popen`, the test SIGKILLs the
server, and the watcher must end the child.

`lifeline._watch` passes the watcher an identity token computed at spawn time by `lifeline._start_token`:

```python
ps -o lstart=,stat= -p <pid>     ->  "s:" + out
```

The token therefore contains the **process state letter**, which is not a stable identity component.
Observed on this Linux box (debug harness, snapshot before the kill):

- token embedded in the watcher's `argv[2]`: `s:Sun Oct 25 16:36:02 2026 R` — the freshly exec'd child
  is still **R** (running) when the parent's `ps` runs;
- the same child after the server was SIGKILLed and the watcher saw EOF:
  `Sun Oct 25 16:36:02 2026 S` — the child has settled into `time.sleep` (**S**).

The watcher's guard `if token and start_of(pid) == token` then evaluates false, the watcher concludes
the PID was reused, and exits **without signaling anything** — fail-open, leaving the orphan. The test's
`wait_gone` (15 s, `/proc`-based via `strata_control.procs.start_token`, which correctly ignores state)
times out and the assertion fails. Deterministic on Linux because a just-spawned child is almost always
`R` at token time and almost always `S` by check time.

Corroborating evidence:

- Fork `serve/lifeline.py` and `serve/test_lifeline.py` are byte-identical to upstream `main`
  (sha256 `dcd8218d…` and `4a542ee8…` match). Not a fork or PR #18/#21/#24 regression.
- Upstream CI ran the same commit `4b9e05a2` twice: `main` push run #298 **passed**, `v0.2.6` branch run
  #299 **failed** — the race exists upstream and flips on timing. (Upstream #299's log content could not
  be read without auth; only its conclusion is public.)

## The fix

Drop the state column from the token on both sides in `serve/lifeline.py` — identity is the start time,
which is fixed at process creation and different for any later reuse of the PID:

- `_start_token(pid)`:
  `ps -o lstart= -p <pid>` → `return "" if not out else "s:" + out` (the `endswith("Z")` branch
  disappears — there is no stat column left to inspect).
- The `_WATCHER` template's `start_of(p)`: the same one-line change.

Preserved invariants:

- A reused PID always has a different `lstart` → the watcher still never signals a reused PID.
- A reaped/dead PID → `ps` prints nothing → token mismatch → the watcher exits without signaling.
- `ps` unavailable/failed → token `""` → the watcher still does nothing (unchanged fail-open; documented
  limitation, not touched by this fix).

Behavioral change (accepted, harmless): if the child died on its own and sits as an unreaped **zombie**
when the parent is hard-killed, the watcher now SIGTERMs the zombie (a no-op — a zombie holds its PID,
so there is no reuse risk), polls its 10 s escalation loop, SIGKILLs (no-op) and exits. Before, the `Z`
state made it exit immediately. The extra wait is bounded at 10 s, invisible (own session, DEVNULL), and
tests are unaffected either way because the suite's `alive()` reads `/proc` and treats `Z` as gone.

## Alternatives rejected

- **Read `/proc/<pid>/stat` in the watcher on Linux**: splits the token logic per OS for no gain — `ps`
  exists on CI runners and macOS; the portable path should stay one code path.
- **Retry the token comparison on mismatch**: the state letter can legitimately differ at any two
  instants; retries just make the race less likely, not gone.
- **Fail closed when the token is empty** (kill unconditionally): would signal a reused PID whenever
  `ps` is unavailable — violates the module's core invariant.
- **Weaken/skip the test**: forbidden by the task constraints, and it would un-guard a real macOS
  production guarantee.

## Impact map

- Linux production: mechanism is `pdeathsig`; `_start_token` is never called on that path → byte-identical.
- Windows production: mechanism is `job` → byte-identical.
- macOS production: mechanism is `watcher` → the fixed path. Today the same R↔S race can make the
  watcher silently not kill an orphaned engine after a crash; after the fix it kills reliably.
- Tests: the forced-watcher path in `serve/test_lifeline.py` — currently red, becomes green.
- Callers of `lifeline.popen` (`serve/server.py`, `serve/images.py`, `serve/mcp.py`) see no signature or
  semantic change; `release()`, `end_children()`, `install_stop_handlers()` untouched.

## Validation plan

1. Reproduce first (already done at planning time): system-Python run of `python3 -m unittest
   serve.test_lifeline -v` fails 3/3 on the watcher test; with the fix applied to a scratch copy of
   `serve/`, all 6 tests of the module pass 3/3 and the module time drops 18.5 s → 3.5 s (the 15 s
   timeout is no longer burned).
2. In the requirements-only venv per the workflow (`python -m venv "$RUNNER_TEMP/strata-runtime-venv"`,
   `pip install -r requirements.txt`): full suite `python -m unittest discover -s serve -p 'test_*.py'`
   → 930 tests, 0 failures.
3. CI: PR green on `push` and `pull_request` events of `terminal-minimal-server.yml`.

## Learnings for future agents

- Fork-vs-upstream: `serve/lifeline.py` and `serve/test_lifeline.py` were byte-identical to upstream
  `main` at the time of this task (verified by sha256 over raw.githubusercontent.com), so "is it a fork
  regression?" is answerable in seconds by hashing the fetched upstream file — do that before diffing.
- `strata_control.procs.start_token` reads `/proc/<pid>/stat` on Linux (state-free token `l:<starttime>`,
  zombie-aware) — that is the correct pattern; `lifeline`'s `ps -o lstart=,stat=` was the outlier. Any
  new "same process?" check must key on the start time only, never on the scheduler state letter.
- This repo's suite-on-a-fresh-venv (`terminal-minimal-server.yml` step 6) had never executed before PR
  #24; a "green" history there proves nothing about older latent failures. When a step is newly enabled,
  expect it to surface pre-existing breakage and check upstream CI before assuming a fork cause.
- Fork convention (docs/FORK.md, owner decision 2026-10-25): small bugfixes ride inline with their story;
  each concern gets its own commit; PR titles must start with an area tag — serve/ changes use
  `[Engine]` (matches upstream practice).

## Implementation notes (added during implementation)

- Commit conventions, as enforced here: both `helix-specs` and `Strata` reject non-conventional subjects
  via the commit-msg hook (`fix(serve): …` accepted on the feature branch, commit `455c3276`); the
  `[Engine]` area prefix belongs on the **PR title** (CONTRIBUTING.md's title-area check), not the commit
  subject — tasks.md was corrected accordingly.
- Sandbox gotcha: `python3 -m venv` failed initially (`ensurepip` unavailable); fixed with
  `sudo -n apt-get install -y python3.13-venv` (passwordless sudo works here). The venv lives at
  `/tmp/strata-runtime-venv` (outside the repo); PyPI is reachable and `pip install -r requirements.txt`
  succeeds with the pinned versions.
- Measured validation on the feature branch (Python 3.13 local vs CI 3.11 — the code under test is
  stdlib-only): red baseline watcher test FAIL (module 18.4 s) → after fix 6/6 OK ×3 (module 3.4 s);
  full suite in the venv `Ran 930 tests in 302.123s / OK (skipped=14)` — test count matches the red
  baseline exactly.
- Diff scope verified with `git diff origin/main...HEAD --stat`: `serve/lifeline.py` only, +4/−4, both
  token sites; `git merge-base --is-ancestor origin/main HEAD` confirms the branch is mergeable.
- Remaining when implementation ended: task 8's CI-green confirmation lands when the proposed PR runs
  (approval pending at proposal `prp_01m5szbnsdwctdfj46qe7zkrr6`); task 9 (upstream report to
  `Niko1221/Strata`) stays the operator call per requirements.md Open Question 1 — reviewer echoed
  RECOMMENDED YES but scoped it out of this diff.
- Outcome: PR #25 approved and merged as `73f652a2` into `main` (local `main` fast-forwarded to
  `b0eb8d21`, which carries it plus the unrelated PR #26 docs/scripts merge). CI fully closed: main's
  pre-fix run #23 (`0a3027a6`) failure → branch push run #40213357802 success → PR pull_request run
  green (user-confirmed) → **post-merge main run #40218636100 success** — "Minimal serving runtime" is
  green on main again with the identical tree (`2588b0a1`) that passed on both PR events. The upstream
  item resolved to skip (no owner approval within this task; evidence kept for a future decision).
