# Implementation Tasks: Fix Minimal-Runtime CI Matrix Broken by Bundled-Python Sync

> **Re-scope (2026-10-25, during implementation):** main moved twice while this task ran —
> PR #21 (`cdd007d9`) and PR #23 (v0.2.3.1 sync-forward, `3389f2b2`, now the branch base). The
> sync changed the contract upstream chose: the CLI smoke now EXPECTS the preflight's exit-5
> message under `-S` (the design's route 1 was dropped — a no_site guard would break the new
> smoke), the server smoke's skip-aware regex is back (server suite green on main), and the
> remaining red is the py3.11-only "Smoke test packaged interactive Overview" step: the bundle
> lacked the two modules the interactive Monitor imports at run time. Upstream fixed that as
> bundle schema 6; this task adopts it.

- [x] Reproduce the red suites locally and record outputs (pre-sync: `-S` preflight stderr + no JSONL; smoke regex miss on `OK (skipped=3)`; post-sync on `3389f2b2`: interactive bundle crash `ImportError: cannot import name 'consoleinfo' from 'strata_cli'` at `MonitorApp.__init__`, reproduced with CPython 3.11.17 + textual 8.2.8)
- [x] Confirm from CI which checks stay red on the new main: "Minimal serving runtime" green (run 16); "Portable monitor client" red only in the two py3.11 jobs at step 7 (steps 4-6 green — the old preflight failure is gone)
- [x] Adopt upstream's schema-6 `packaging/monitor_bundle.py` verbatim (pack `strata_cli/consoleinfo.py` + `strata_cli/overview.py`, manifest schema 6, verify accepts 6, members map V5/V6)
- [x] Adopt upstream's `tests/terminal/test_monitor_bundle.py` verbatim (schema-6 assertions, entry-point import-closure guard, no-launch-package fallback guard, 96KB size bound)
- [x] Verify the interactive bundle smoke green locally (py3.11 + textual 8.2.8)
- [x] Verify the stdlib bundle smoke and minimal CLI smoke green on a bare, package-less interpreter; `-S` serve gives preflight exit 5 + plain stderr + no stdout (the v0.2.3.1 smoke's contract)
- [x] Verify `unittest tests.terminal.test_monitor_bundle` (11 tests OK, including the two new guards)
- [x] Verify `tools/minimal_server_smoke.py` green in a requirements.txt-only venv (47 ran, 4 Windows-only skips, 43 executed >= 32) — matches CI run 16 green on main, which included the first-ever step 6 run
- [x] Confirm diff scope: only `packaging/monitor_bundle.py` + `tests/terminal/test_monitor_bundle.py`; no `metal/`/`src/`/`sycl/`/`include/`/`serve/`; `strata.py` untouched
- [x] Push the branch and open the PR (#24); both matrix suites green — CI passed on the PR (all 4 "Portable monitor client" jobs on push and pull_request events, including the two previously-red py3.11 interactive-Overview jobs; title check green; "Minimal serving runtime" already green on main run 16 and not triggered by this PR's paths)
- [x] Review the owner-directed additions to the branch (Gemini: rootless Apple Silicon thermal sensor `1710a845`, sampler-test stabilization `68d293ba`) — verified on Linux (tests pass twice; the pre-fix thread test failed here, confirming the flake; temp plumbing matches the NVML/amdgpu pipeline); hardware claims marked unverified; found and fixed 2 issues (`9413e02c` CF match-dictionary dangling-keys risk — static analysis; `bb3e2304` stale `gpu_note`) and recorded the review + pre-release punch list in the branch (`830cfa7c`, `docs/PR24_REVIEW.md`, FORK.md decision note)

**PR:** https://github.com/kingdonb/Strata/pull/24 — fully green on the final head `830cfa7c` (7 checks: Minimal serving runtime success on push + pull_request events — first PR-event run of this suite on the branch, triggered by the telemetry fixes touching serve/**; all 4 Portable monitor client jobs success; title success). Awaiting merge; task completes when the user confirms it is merged.
