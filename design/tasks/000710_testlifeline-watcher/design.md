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
