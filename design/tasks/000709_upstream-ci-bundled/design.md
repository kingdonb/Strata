# Design: Fix Minimal-Runtime CI Matrix Broken by Bundled-Python Sync

## Verified Root Causes (2026-10-25, reproduced locally)

### Failure 1 — Portable monitor client (4 jobs) — preflight vs `python -S`

`tools/minimal_cli_smoke.py::_run` executes every probe as `[sys.executable, "-S", …]`
(env: no PYTHONPATH/PYTHONHOME, `PYTHONNOUSERSITE=1`). For the `serve --profile <missing>
--offline --output jsonl` case it requires (`_record`, expected exit 5):

- returncode == 5,
- **empty stderr**,
- **exactly one JSON record** on stdout: `{"schema_version": 1, "event": "failed", …,
  "exit_code": 5, "error": {"message": "cannot read run config (FileNotFoundError)"}}`.

`66bc8890` added `_preflight` to `strata.py`: for `serve`/`bench` it probes
`SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")` with
`importlib.util.find_spec`. Under `-S` (and `-I`, which implies `-S`), `site` is not
initialized, so site-packages is never added to `sys.path` — `find_spec` returns `None` for all
seven packages **even when they are installed**. The preflight writes its four-line advice to
stderr and raises `SystemExit(5)` before the CLI runs. Reproduced:

```
$ python3 -S strata.py serve --profile /tmp/missing.json --offline --output jsonl
strata: the interpreter … is missing packages the API server needs: jinja2, …
EXIT=5                      # stderr text, no JSONL → smoke _record raises RuntimeError
```

With the pre-`66bc8890` entry point the same command returns the JSONL failed record with empty
stderr (verified by running the old `strata.py`): the CLI's config read fails in
`strata_cli.cli._serve` **before** `from serve.server import main`, so serve fails early without
importing any server package — exactly the "early serving failure" contract the smoke proves.

Only the `serve` invocation is affected: `--help`, `status`, `monitor`, `code` are not in
`("serve", "bench")` and skip the preflight (command = first non-`-` argv token).

### Failure 2 — Minimal serving runtime (1 job) — smoke regex vs skipped tests

`tools/minimal_server_smoke.py` (venv with requirements.txt only; asserts rich/textual invisible
and numpy/jinja2/requests visible — all hold in CI) runs
`python -m unittest tests.terminal.test_runtime`. Locally: `Ran 39 tests in 92.678s —
OK (skipped=3)`, returncode 0. The three skips are Windows-only guards that always skip on POSIX
(`test_a_reused_pid_with_another_creation_time…`, `test_liveness_check_does_not_end_the_process…`,
`test_runtime_directory_is_owner_only…`). Main's summary parser:

```python
count = re.search(r"Ran (\d+) tests in [0-9.]+s\s+OK\s*$", summary)      # bare "OK" only
passed = result.returncode == 0 and count is not None and int(count[1]) >= MIN_TESTS
```

never matches `OK (skipped=3)` → `passed: false`, exit 6 → step 5 red, step 6 skipped. Upstream
`Niko1221/Strata` main (raw fetch verified) and this fork's PR #18 tip `417e9291` carry:

```python
# Windows-only tests skip on POSIX, so unittest ends "OK (skipped=N)", not a bare "OK".
count = re.search(r"Ran (\d+) tests in [0-9.]+s\s+OK(?: \(skipped=(\d+)\))?\s*$", summary)
executed = int(count[1]) - int(count[2] or 0) if count else 0
passed = result.returncode == 0 and count is not None and executed >= MIN_TESTS
# … and in the report dict:
"test_module": TEST_MODULE, "tests_run": executed if count else None,
```

`git diff 417e9291 origin/main -- tools/minimal_server_smoke.py` shows the fork lost exactly this
block (and nothing else in that file) in the PR #17 merge (2026-10-24). Restoring it makes the
file byte-identical to upstream main again; against the captured summary it yields ran 39 −
skipped 3 = executed 36 ≥ 32 → passes. Note the sync-era runs corroborate this history: PR #18's
push run failed on a suite timing flake while its pull_request run passed with the skip-aware file.

## Fix (two files, minimal)

1. **`strata.py` — make `_preflight` a no-op under a site-less interpreter.** First thing inside
   `_preflight`, before the scan:

   ```python
   if sys.flags.no_site:
       # python -S/-I hides site-packages from sys.path, so find_spec cannot tell whether the
       # packages exist; the CLI's own typed error path is the contract for these runs.
       return 0
   ```

   - Only reachable via `python -S` / `python -I` (production launches never use them; the
     `bin/strata` launchers set `PYTHONNOUSERSITE=1`, which does **not** set `no_site`) →
     **normal-launch behavior byte-identical** (AC4).
   - No new imports, no message changes; missing packages under `-S` still surface later as a
     real ImportError at `from serve.server import main` if a run ever gets that far — same as
     pre-sync behavior.
2. **`tools/minimal_server_smoke.py` — restore the upstream skip-aware summary block** shown
   above (4 changed lines: regex, `executed`, `passed`, `tests_run`). Smallest correct fix; the
   file becomes byte-identical to upstream `Niko1221/Strata` main.
3. **(Recommended) One regression test** in `tests/terminal/` (new file, e.g.
   `test_preflight_site_less.py`, or appended to `test_terminal.py`): spawn
   `[sys.executable, "-S", str(ROOT / "strata.py"), "serve", "--profile", "<missing>",
   "--offline", "--output", "jsonl"]` with the stdlib-only env the other tests use and assert
   exit 5, empty stderr, one JSON record containing "cannot read run config". Because `-S` hides
   installed packages, the test reproduces the CI condition on any interpreter, including the
   package-full pytest environment.

## Alternatives Considered (rejected)

- **Loosen `minimal_cli_smoke` to accept the preflight's exit-5**: would water down the exact
  contract the suite exists to prove (clean, typed, single-record early failure with no stderr
  noise) and leave the misleading "install them yourself" advice on a deliberately site-less run.
- **Run the CLI smoke without `-S`**: removes the point of the check (proving stdlib-only
  operation without site-packages).
- **Re-enable `site` inside the preflight to re-check packages**: fragile, more production-file
  churn for no benefit; the packages genuinely are not importable under `-S`.
- **Edit the workflows (skip/relax steps)**: destroys the matrix's purpose; AC6 forbids it.
- **Copy upstream `strata.py` wholesale**: upstream main's version additionally carries the
  Control handover block (`strata_cli.handover`) the fork does not have — do NOT sync it; apply
  only the `-S` guard locally.

## Constraint Verification

- **Normal launches byte-identical:** the only `strata.py` change is gated on `sys.flags.no_site`
  → unreachable without `-S`/`-I`. Verify by re-reading the diff and running one site-full
  preflight case (remove a package or point at a bare venv without `-S`) → same message, exit 5.
- **No `metal/` coupling:** none of the three edits touch engine paths; if validation reveals any
  need to touch `metal/`/`src/`/`sycl/`/`include/`, stop and split.
- **Matrix purpose intact:** both smokes keep their isolation assertions; the server suite still
  runs the full `test_runtime` module and now records executed (= ran − skipped) tests.

## Validation Plan (for the implementer)

1. **Repro before fix (record in the PR):**
   - Bare interpreter: `python -S strata.py serve --profile <missing> --offline --output jsonl`
     → preflight stderr text, no JSONL, exit 5.
   - Runtime-only venv (bootstrap with `get-pip.py` if pip is absent): `python
     tools/minimal_server_smoke.py --report <abs new path>` → exit 6, `passed: false`,
     summary ends `OK (skipped=3)`.
2. **After fix:**
   - Same `-S` serve command → one JSONL record, empty stderr, exit 5.
   - `python -S strata.py --help` and the smoke's `status`/`monitor`/`code` one-shots still green;
     run the full `tools/minimal_cli_smoke.py --report <abs new path>` on a bare interpreter → 0.
   - Venv: smoke exits 0; report `tests_run` = executed ≥ 32.
   - `python -m unittest discover -s serve -p 'test_*.py'` in the venv (CI step 6 — first time it
     will actually run; if it fails for unrelated reasons, stop and split per AC5/report it).
   - Site-full preflight case unchanged (see above).
   - Terminal tests: start with `pytest tests/terminal/test_runtime.py
     tests/terminal/test_packaging_pins.py` plus the new test, then the broader
     `tests/terminal` suite; compare failures against the merge-base baseline only.
3. **CI:** the PR must show both workflows green on push and pull_request events (10 check
   entries); CI on the PR fully green.

## Implementation Notes (2026-10-25, re-scope during implementation)

Main moved twice while this task ran: PR #21 (`cdd007d9`), then PR #23 — the v0.2.3.1
sync-forward (`3389f2b2`, the branch base). The sync resolved most of the ticket itself, and
resolved the `-S` question the OPPOSITE way from this design's route 1:

- **Upstream rewrote the CLI smoke's serve case** to EXPECT the preflight: under `-S` with the
  server packages absent, `strata.py serve` must stop in the preflight (exit 5, plain message on
  stderr, no stdout) before reading the config. A `no_site` guard in `_preflight` would now BREAK
  that smoke — route 1 is dead; do not add it. `strata.py` stays untouched in this fix.
- **The server smoke's skip-aware regex is back on main** (restored by the sync) → "Minimal
  serving runtime" is green on main (CI run 16, including its first-ever step 6 run).
- **The remaining red** is step 7 "Smoke test packaged interactive Overview" in the two py3.11
  "Portable monitor client" jobs (both OSes; steps 4-6 green). Reproduced locally:
  the schema-5 bundle lacks `strata_cli/consoleinfo.py` (imported by `MonitorApp.__init__` —
  pre-existing gap) and `strata_cli/overview.py` (added by the sync at `monitor.py` L199/L317) →
  `ImportError: cannot import name 'consoleinfo' from 'strata_cli'`.
- **Upstream already fixed exactly this as bundle schema 6**: `SOURCES/MEMBERS` gain
  `consoleinfo.py` + `overview.py`, manifest schema 6, `verify` accepts 6, and
  `tests/terminal/test_monitor_bundle.py` gains an AST import-closure guard over the bundle's
  entry point (minus the launch package) plus a no-launch-package fallback guard, with the size
  bound raised 64KB → 96KB. The fork's copies of both files were exactly upstream minus that
  delta (verified by diff, 61 lines fully accounted) → **adopted upstream's two files verbatim**.

Measured locally (Linux, CPython 3.11.17, textual 8.2.8 = both CI pins): interactive bundle
smoke passed (was the ImportError); stdlib bundle smoke and minimal CLI smoke passed on a bare,
package-less interpreter; `-S` serve = preflight exit 5 + message + no stdout;
`unittest tests.terminal.test_monitor_bundle` = 11 OK; `minimal_server_smoke` in a
requirements-only venv = 47 ran, 4 Windows-only skips, 43 executed ≥ 32. Diff = the two files
only. Scratch env built with `uv` (standalone CPython 3.11) + `uv pip install -r
requirements-monitor.txt`; everything deleted after validation.

## Implementation Notes (2026-10-25, addendum: the thermal-sensor ride-along)

The owner directed another agent (Gemini) to add an unrelated feature directly onto this branch,
and made it policy: small bugfixes/features ride along inline with the touching story — no
separate patch release per fix (recorded in docs/FORK.md). The branch now carries three concerns
(bundle schema-6 fix, the thermal feature `1710a845`, the test stabilization `68d293ba`), and
this agent reviewed the additions:

- **Verified on Linux:** compile; off-darwin early return keeps Linux/Windows behavior unchanged;
  `unittest serve.test_server.MacTelemetry serve.test_responses.NoLeakedSampler` = 6 OK twice —
  and the PRE-fix thread test failed here (`2 != 3` count race), confirming `68d293ba` fixes a
  real flake (it filters `is_alive()`, tightening leak detection, not weakening it). The temp
  plumbing is consistent: NVML/amdgpu also write `out["temp"]`; `Telemetry.sample()` maxes into
  `gpu_temp`; both UIs read it. Served `test_server.py:5086` pins `assertIn("powermetrics",
  gpu_note)` — kept true.
- **Marked unverified (needs the owner's Mac):** the real-sensor reading and long-run stability of
  the per-poll `IOHIDEventSystemClientCopyServices` call.
- **Found and fixed:** (1) `CFDictionaryCreate(..., None, None)` with NULL callbacks retains
  nothing but the constructor released the four match keys/values → dangling pointers read on
  every poll (static analysis, unconfirmed on hardware); fixed by keeping `self._matching_refs`.
  (2) The user-facing `note` still claimed no rootless temperature exists; reworded truthfully.
- **Review + punch list recorded in the branch:** `docs/PR24_REVIEW.md` (commit `830cfa7c`) —
  includes the pre-release checklist (Mac verification of the thermal reader, GPU-temp label
  semantics, dynamic gpu_note, an AST stdlib-only guard for `strata_cli/handover.py`, bundle-test
  parity on schema bumps, local smoke runs before every sync-forward PR, one-concern-per-commit).

## Learnings (for future agents on this repo)

- `python -S` (and `-I`) makes installed site-packages invisible to `find_spec`: never gate
  behavior on a package-visibility probe inside a `-S` process. This repo's smokes use
  `-S` / `-I -S` deliberately to prove stdlib-only operation.
- `strata.py`'s preflight guards only `serve`/`bench`; every other command is stdlib-only by
  design. The CLI's serve failure path emits **one JSONL record on stdout with empty stderr**;
  config-read errors happen before `from serve.server import main`.
- `tests.terminal.test_runtime` contains Windows-only guard tests that always skip on POSIX →
  unittest summaries end `OK (skipped=N)` on Linux; never assert a bare `OK` (the skip-aware
  regex exists upstream for this reason).
- This fork's merges can silently revert sync-era files (PR #17's merge dropped the smoke regex
  block and some `test_runtime` tests). When a fork file diverges from upstream, diff against
  upstream main before assuming the fork's copy is current; `api.github.com` /
  `raw.githubusercontent.com` are reachable from this sandbox for that purpose (logs are not —
  they need admin auth).
- Sandbox quirks: system `python3` (3.13) has no pip/ensurepip — bootstrap with
  `curl bootstrap.pypa.io/get-pip.py` into a `--without-pip` venv; `/tmp` is ephemeral across
  terminal invocations, so keep scratch under the project dir and delete it afterwards.
