# Implementation Tasks: Fix Minimal-Runtime CI Matrix Broken by Bundled-Python Sync

- [ ] Reproduce both red suites locally and record outputs (bare `python -S strata.py serve --profile <missing> --offline --output jsonl`; runtime-only venv `tools/minimal_server_smoke.py` → exit 6, summary `OK (skipped=3)`)
- [ ] `strata.py`: make `_preflight` return 0 when `sys.flags.no_site` is set, with the skip-reason comment; no other change to the file
- [ ] `tools/minimal_server_smoke.py`: restore the upstream skip-aware summary block (regex `…OK(?: \(skipped=(\d+)\))?\s*$`, `executed = ran − skipped`, `passed` uses executed ≥ MIN_TESTS, report `tests_run: executed`) — file ends up byte-identical to upstream Niko1221/Strata main
- [ ] Add a `-S` regression test under `tests/terminal/` asserting the serve early-failure contract (exit 5, empty stderr, one JSONL record naming "cannot read run config")
- [ ] Verify `python -S strata.py serve --profile <missing> --offline --output jsonl` → one JSONL record, empty stderr, exit 5
- [ ] Verify `tools/minimal_cli_smoke.py --report <abs new path>` fully green on a bare interpreter (probe, --help, status, monitor, serve, code)
- [ ] Verify `tools/minimal_server_smoke.py --report <abs new path>` in a requirements.txt-only venv → exit 0, `tests_run` ≥ 32
- [ ] Verify site-full preflight unchanged: with site enabled and a package missing, same stderr message and exit 5 (and exit 0 when all `SERVER_PACKAGES` resolve)
- [ ] Run `python -m unittest discover -s serve -p 'test_*.py'` in the runtime venv (CI step 6, first time it executes; if it fails for unrelated reasons, stop and split per constraints)
- [ ] Run terminal tests (`pytest tests/terminal/test_runtime.py tests/terminal/test_packaging_pins.py` + the new test, then the broader `tests/terminal` suite) — no new failures vs merge-base baseline
- [ ] Confirm the diff touches only `strata.py`, `tools/minimal_server_smoke.py`, and the new test file — nothing under `metal/`, `src/`, `sycl/`, `include/`, `serve/` (stop and split otherwise)
- [ ] Push the fix branch; PR shows both matrix suites green on push and pull_request events (10 check entries) and CI fully green before review
