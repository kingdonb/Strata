# Implementation Tasks: Toolchain Unlock — Provision the Dev Environment and Evaluate the M2 Unlock

Branch: additive work on the fork's `main` — one PR or a small batch (the workstreams share one
theme; batch delivery is welcome). No `metal/`, `src/`, `sycl/`, `include/`, `serve/` code changes;
no launch-path changes.

## Workstream 1 — docs/ENVIRONMENT.md

- [x] Write `docs/ENVIRONMENT.md`: one section per environment fact (the US1 list), each entry with what / how to check / status (`verified` + date, or `reported`) / source
- [x] Run the checks it documents in the sandbox first (pip bootstrap, node version, GitHub reachability, the `moe_sim.cpp` build line) so the `verified` statuses are earned, not claimed
- [x] Chase Open Question 1 (the `SQLX_OFFLINE` / `wit-bindgen` owning repo); confirmed as far as this sandbox reaches — neither fact exists in the Strata or mecris trees, so both entries stay `reported` with the charter as source (see requirements.md Open Question 1)
- [ ] Add the one-line pointer to `docs/ENVIRONMENT.md` in `AGENTS.md`'s "Working on the code" list
- [ ] Operator review of `docs/ENVIRONMENT.md`

## Workstream 2 — scripts/sandbox_setup.sh

- [x] Write `scripts/sandbox_setup.sh` with the probe pipeline: python ≥ 3.10 → venv (`--without-pip` + `get-pip.py` when pip is absent) → `requirements.txt` → optional `--build-requirements` (`requirements-build.txt`) → node/npm vs `apps/host/package.json` engines (≥ 24.12.0) → `SQLX_OFFLINE` state → GitHub reachability → `g++` for the sim
- [x] Print the capabilities report (probe | result | required? | status) and where the venv/scratch live; exit 0 only when required probes pass
- [x] Keep everything under the project dir (`.scratch/` cleaned, venv persisted); `.gitignore` gained the `.scratch/` line
- [x] Validate: fresh sandbox run → clean + report (exit 0); re-run → `exists (reused)` (exit 0); `--build-requirements` installs cmake/ninja; `--venv /proc/nope/venv` → exit 1 naming `venv requirements.txt` (exposed and fixed a required-gap accounting bug on the way: a failed venv creation previously left the exit code at 0)

## Workstream 3 — scripts/ci_matrix_parity.sh

- [x] Write `scripts/ci_matrix_parity.sh` (`--full` optional): fresh requirements-only venv → Leg A (`tools/minimal_server_smoke.py --report` then `"$VENV/bin/python" -m unittest discover -s serve -p 'test_*.py'`) → Leg B (bare-interpreter `tools/minimal_cli_smoke.py --report`, then `packaging/monitor_bundle.py build` + `tools/portable_monitor_smoke.py --bundle … --report`); textual/pty legs behind `--full`
- [x] Print the summary (interpreter version, per-leg pass/fail, suite counts); clean the parity venv and bundle after a green run (kept on red for debugging, both git-ignored); stop at the first red with the failing command echoed
- [x] Validate: the script's first run reproduced the known main red — the full server suite failed on exactly `serve/test_lifeline.py`'s watcher test (930 ran, failures=1; deterministic 3/3 in isolation), the pre-PR-#25 lifeline bug the charter was built around — red caught with the failing command and test named, stronger than the planned synthetic regression. Leg A's smoke passed (43 executed, `passed: true`, `optional_packages_visible` rich/textual false); Leg B's three commands validated green directly with the script's exact absolute-path form (`passed: true`, `isolated_no_site_packages: true`). Gotcha learned: the smoke scripts require an **absolute** `--report` path. Full-script green run pending PR #25's merge — re-run after the rebase onto updated main

## Workstream 4 — scripts/upstream_survey.sh

- [x] Write `scripts/upstream_survey.sh <from> <to>` (`--no-fetch`, `--skip-list`, `--apply`, `--ledger`): the four-command survey per fork path area; release-notes delta surfaced
- [x] Generate `scripts/upstream_skip.txt` from `docs/FORK.md`'s skip-list table (paths + reasons); add the FORK.md pointer line to it — the standing list is active, per-sync amendments (e.g. v0.2.3.1's `serve/` skip) are commented out, because `serve/` was *taken* in v0.2.2 and *skipped* in v0.2.3.1: a static list across ranges would wrongly revert it
- [x] Implement `--apply` (merge-base revert / upstream-new delete; refuses on `main`) and `--ledger` (the FORK.md row: tag + sha, range, commit/file/± counts, merge-base, proposed slices); no merge/push anywhere
- [x] Validate: both ledger rows reproduced exactly — `--ledger` for `3d1fb480..011c9e60` (404 commits, 590 files, +52967/−2271) and `011c9e60..7ddc17a3` (131 commits, 294 files, +14913/−661); `--apply` on a throwaway branch with the `serve/` amendment active reverted 8 serve files to the merge-base (content compared byte-identical), declined 6 upstream-new files cleanly, refused staging (two apply-semantics bugs found and fixed on the way: `git checkout <sha> -- <path>` stages, and blind `rm`/`restore` mis-handled files the fork deliberately does not carry — the apply is now index-aware, worktree-only, and leaves absent upstream-new files alone)

## Workstream 5 — GitHub read token (owner action + docs)

- [x] Write the token recipe + the two-curl diagnostic path (jobs list → job log → paste into the ticket record) into `docs/ENVIRONMENT.md`'s WS5 entry (read-only scope stated; the Issues/PR extension stays Open Question 4) — includes the concrete operator command (`helix secret create -n GITHUB_TOKEN -v … -p prj_01m4vp6ttsaertqw6zed8ew8vm`) and the container-creation injection caveat
- [x] Hand the recipe to the operator — the `docs/ENVIRONMENT.md` section is the hand-off, and the reviewer flagged the operator to add the secret when ready
- [ ] Once the secret exists: fetch one past failing run's log with the recipe and record that the path works (blocked on the operator adding the secret — nothing else blocks, per the reviewer's note; the anonymous-403 side of the recipe is already verified)

## Workstream 6 — docs/m2-sessions/

- [x] Create `docs/m2-sessions/README.md` with the conventions (text only, gzip > ~256 KiB, no API keys, traceable to a runbook step) and the session index
- [x] Seed the index with rows for sessions #1–#3 linking the existing in-repo records (`bench/results/2026-10-18-m2-q36-prefill/bench.json` verified present in-repo; the runbooks' filled results tables; cards `000685`/`000690`/`000697`); cite session #3's two fixes (empty-`STRATA_API_KEY` spawn bug, catalog filter omitting Q36) as the proof of value; raw backfill stays per Open Question 2 (default: pointers, not copies)
- [x] First session dir — the prepared-template route was declined at implementation (the `_TEMPLATE` directory creation was canceled), so the README's conventions are the guide and session #4 creates its dir at capture time; the one raw artifact already in-repo (session #1's `bench.json`) is linked from the index instead of copied
- [x] Edit the two runbooks' capture steps (session-#3 S10, validation-session S8) to target `docs/m2-sessions/<this-session>/…` — CoS amendment landed on the PR branch: each step now runs `mkdir -p docs/m2-sessions/<this-session>/ &&` before its `cp` (the operator's first capture would have failed on the missing parent); the `<this-session>` placeholder form is kept. The amendment note rides the commit message on PR #26 (the PR body was set at proposal time and has no edit path from this environment) + this record

## Workstream 7 — docs/M2_HARDWARE_UNLOCK_EVAL.md

- [x] Write the evaluation: the four options (always-on Apple node as a Helix server asset / compile-only microservice / macOS VM / status quo), each with costs, ops burden, license posture, the Helix mechanism that would carry it, artifact flow-back (WS5 token + WS6 archive), and the working-agreement implications
- [x] Anchor it in the week's evidence (three runbook sessions; 75–150 min wall clock, ~15 min owner hands-on; the sim pattern covering host-verifiable semantics — `moe_sim` 55 checks OK on this sandbox) and end with the recommendation marked "the owner decides; this ticket only proposes" (recommendation: B now — reuses hardware, no agreement change; A when the next Metal-heavy phase justifies ~$400–600 of hardware — with the one-compile + one-gate PoC plan); the EULA/VM-GPU posture facts are labeled as verify-at-decision-time (no macOS here to verify them from)
- [x] Keep it infra-free: no endpoint, secret, or agreement change in this ticket

## Final checks

- [x] Diff-scope audit: `git diff --stat origin/main...HEAD` shows exactly the planned 12 files — `.gitignore` (+2: `.scratch/`, `.venv-parity/`), `AGENTS.md` (+2: the pointer), `docs/ENVIRONMENT.md` (new), `docs/FORK.md` (+4: the pointer), `docs/M2_HARDWARE_UNLOCK_EVAL.md` (new), the two runbook capture steps, `docs/m2-sessions/README.md` (new), and the three `scripts/` additions (+ the skip list). Nothing outside `docs/`, `scripts/`, `.gitignore`, `AGENTS.md` — nothing in engine/server/launch paths
- [x] Run the three validation passes from the charter: (1) setup on a fresh sandbox — clean + report, exit 0, idempotent re-run green, failure path exits 1 naming the gaps; (2) parity both jobs + the full server suite — leg A smoke green (43 executed), leg B green (`isolated_no_site_packages: true`), the server suite reds on **exactly the known pre-PR-#25 lifeline test** (930 ran, failures=1, deterministic 3/3 in isolation) — the catch the script was built for; the `--full` textual legs validated green directly (textual 8.2.8 on 3.13: the interactive Overview smoke and the POSIX pty smoke both `passed: true` — CI covers them on 3.11, the local run is the same commands with the version skew recorded); **closing run on main `af38e089`** (after PRs #25, #26 and #27 merged): exit 0 — leg A smoke 47 ran `OK (skipped=4)` (43 executed), **the full server suite 930 tests `OK (skipped=14)` — full green on main for the first time**; leg B all green; summary: `leg A (requirements-only venv, python 3.13): GREEN`, `leg B (bare python3 3.13.7, no optional packages): GREEN`, `PARITY GREEN — safe to push.`; (3) survey reproduces both ledger rows exactly (404/590/+52967−2271 and 131/294/+14913−661) — re-verified with tags as input after fixing the annotated-tag peel (rows carry commit shas, not tag-object shas)
- [x] Every ENVIRONMENT.md entry carries its status + source; no entry states more than its evidence
- [x] Update this list as items complete; unresolved open questions stay listed in requirements.md (the two owner-pending items: the `GITHUB_TOKEN` secret, and the session-#1–#3 raw-artifact backfill — both recorded, neither blocks)
- [x] Feature branch pushed (`feature/000687-toolchain-unlock`, base `main` merged — up to date) and the pull request proposed
