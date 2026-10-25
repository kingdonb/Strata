# Requirements: Fix Minimal-Runtime CI Matrix Broken by Bundled-Python Sync

## Background

CI on kingdonb/Strata `main` is red: the two terminal matrix suites ("Minimal serving
runtime", "Portable monitor client") fail on every run since the upstream v0.2.2 sync
(commit `66bc8890` et al.), independent of any in-flight PR — PR #18 already hit the
failures on 2026-10-23, PR #21 (merged 2026-10-25, main is now `cdd007d9`) shows the same.

Investigation (2026-10-25, both failures reproduced locally on Linux) found **two distinct,
deterministic causes**, one per suite:

1. **Portable monitor client (4 jobs, all fail at "Check source CLI without optional packages").**
   `tools/minimal_cli_smoke.py` runs `python -S strata.py serve --profile <missing> --offline
   --output jsonl` and expects the CLI's own typed early failure: exit 5, **empty stderr**, one
   JSONL record `{"event": "failed", "exit_code": 5, "error": {"message": "cannot read run config…"}}`.
   The `_preflight` added to `strata.py` by `66bc8890` checks `SERVER_PACKAGES` with
   `importlib.util.find_spec` — but under `python -S` site-packages is not on `sys.path`, so the
   check reports every package missing even when installed, writes plain-text advice to stderr and
   exits 5 before the CLI runs. The smoke gets the wrong output shape and raises.
2. **Minimal serving runtime (1 job, fails at "Check fake-engine serving without terminal packages").**
   The smoke runs `python -m unittest tests.terminal.test_runtime` in a requirements-only venv.
   The suite **passes** (39 tests, `OK (skipped=3)` — the 3 skips are Windows-only guard tests
   that always skip on POSIX) — but main's summary regex `…OK\s*$` only accepts a bare `OK`, so
   the smoke reports `passed: false` (exit 6) and step 6 never runs. Upstream Niko1221/Strata main
   (and this fork's own PR #18 tip `417e9291`) carry a skip-aware regex; the fork's main lost those
   lines in the PR #17 merge (2026-10-24). Restoring the upstream lines makes the captured summary
   parse: 39 ran − 3 skipped = 36 executed ≥ MIN_TESTS 32 → passes.

On a PR, push and pull_request events each produce 5 check runs (1 + 4 jobs) → the "10 failing
matrix checks" in the ticket. On `main` after merge, only the push event runs → 5 checks.

## User Stories

- As a **fork maintainer**, when CI runs on `main` or on a PR touching terminal paths, the
  "Minimal serving runtime" and "Portable monitor client" checks pass, so CI can gate merges again.
- As a **developer** running the terminal from a source checkout, `python strata.py serve …`
  on a normal (site-full) interpreter behaves exactly as today, including the typed exit-5
  preflight when server packages are missing.
- As a **power user / test harness** running `python -S strata.py serve …`, the CLI fails
  cleanly through its own typed error path (one JSONL record, exit 5, no stderr noise) — as it
  did before the bundled-Python sync — instead of being blocked by a package check a site-less
  interpreter cannot evaluate meaningfully.

## Acceptance Criteria

- **AC1 — Suites green:** on the fix PR, both workflows pass: all 4 "Portable monitor client"
  matrix jobs and the "Minimal serving runtime" job, on both push and pull_request events
  (the 10 failing check entries turn green).
- **AC2 — Minimal CLI contract holds:** `tools/minimal_cli_smoke.py` passes against a bare,
  package-less interpreter, including the `serve --profile <missing> --offline --output jsonl`
  case (exit 5, empty stderr, exactly one JSONL record naming "cannot read run config").
- **AC3 — Minimal server smoke passes:** `tools/minimal_server_smoke.py` in a
  requirements.txt-only venv exits 0; its report shows the unittest outcome parsed with skips
  accounted for and executed tests ≥ 32.
- **AC4 — No production behavior change:** with site enabled (any normal launch, including the
  `bin/strata` launchers, which set `PYTHONNOUSERSITE=1` and never `-S`), `_preflight` behaves
  byte-identically to today: exit 0 when all `SERVER_PACKAGES` resolve, else the same stderr
  message and exit 5. Only the `-S` (and `-I`) path changes.
- **AC5 — Scope:** the diff touches only `strata.py`, `tools/minimal_server_smoke.py` and (if
  added) one new/extended test under `tests/terminal/`. Nothing under `metal/`, `src/`, `sycl/`,
  `include/`, `serve/`. If the fix unexpectedly needs engine coupling, stop and split.
- **AC6 — Matrix purpose intact:** no weakening of the suites. `minimal_cli_smoke` must still
  prove `--help`/`status`/`monitor`/`code` work with zero packages and that `serve` fails early
  and typed; `minimal_server_smoke` must still require rich/textual invisible, numpy/jinja2/
  requests visible, and the full `tests.terminal.test_runtime` module OK (executed ≥ 32).
- **AC7 — Existing tests unaffected:** the terminal test suite shows no new failures versus the
  merge-base baseline (the fork's known baseline env gaps from missing optional packages are
  pre-existing and out of scope); `make test-worker` / frontend suites untouched (no app changes).

## Non-Goals

- Upstream contribution: upstream `Niko1221/Strata` main has the same unfixed `_preflight`
  (verified) — contributing the `-S` fix upstream is a possible follow-up, not part of this task.
- Restoring the other sync-era pieces the PR #17 merge dropped from
  `tests/terminal/test_runtime.py` (`test_remote_bind_without_a_key_is_planned_not_refused`,
  `test_marker_without_creation_time_…`, the `--suite serving-smoke` bench argument) — those are
  separate fork-policy decisions, unrelated to CI greenness.
- Any change to packaging, archive layout, locks, launchers, or the workflows themselves.

## Open Questions

> **All resolved during implementation (2026-10-25)** — see the Implementation Notes section in
> design.md:
>
> 1. Resolved by upstream's v0.2.3.1 sync (PR #23): upstream chose the opposite route — the CLI
>    smoke now expects the preflight's exit-5 message under `-S`, so **no `_preflight` change**;
>    the minimal-server smoke's skip-aware regex was restored by the sync, so **no smoke regex
>    change**. The actual remaining fix was adopting upstream's schema-6 monitor bundle.
> 2. Resolved: the regression guard came from upstream with schema 6 (entry-point import-closure
>    test in `tests/terminal/test_monitor_bundle.py`), adopted verbatim.
> 3. Resolved: measured on CPython 3.11.17 locally and green in CI run 16 (Python 3.11) — 47 ran,
>    4 Windows-only skips, 43 executed ≥ 32.
> 4. Resolved: step 6 ran green in CI on main (`3389f2b2`, run 16) — no split needed.

1. The ticket allows implementer's choice between "_preflight learns to run under python -S" and
   "the matrix gains the minimal environment adjustments". The verified root causes point to a
   **combination**: the `-S` skip in `_preflight` (route 1, fixes the monitor suite) plus
   restoring the upstream skip-aware summary regex in `minimal_server_smoke.py` (the smallest
   correct fix for the server suite — it is a revert of an accidental fork-side regression, not a
   new behavior). OK to proceed with both, documented in the PR?
2. Add a regression test for the `-S` serve contract under `tests/terminal/`? It needs no
   package-less environment (under `-S`, installed packages are invisible everywhere, so the CI
   condition reproduces on any interpreter). Default: yes — one small test.
3. The suite counts above were measured on Python 3.13 in this sandbox; CI runs 3.10/3.11
   (monitor) and 3.11 (server). The unittest summary format and `find_spec` semantics are stable
   across these, and MIN_TESTS 32 has margin (36 executed locally), but the implementer should
   confirm the exact count/skips on 3.11.
4. Minimal-server step 6 ("Run full server suite without terminal packages",
   `unittest discover -s serve`) has never executed in CI because step 5 always failed first. It
   is unverified locally (the run was interrupted). If it fails for reasons unrelated to this fix,
   the constraint says stop and split — confirm the implementer may treat step 6 as out of scope
   in that case and report it, rather than fixing it inside this PR.
