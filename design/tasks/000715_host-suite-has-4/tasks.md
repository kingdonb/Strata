# Implementation Tasks: Fix the Host Suite's Four Baseline Reds

Repo: `Strata` (`apps/host`). Baseline: main @ e6f8eb6b, `npm ci` in `apps/host`, full suite = 1076 tests /
968 pass / 4 fail / 104 skipped, with exactly the four reds diagnosed in `design.md`.

- [x] Reproduce the baseline: `cd apps/host && npm ci --no-audit --no-fund && npm test` — confirm exactly the 4
      reds (oversize:56, engine-progress:20, qa1-storage:55, timeskip-real:98) before touching anything
      (done 2026-10-25 on feature/000715 @ origin/main merge — 1076 tests / 968 pass / 4 fail / 104 skipped,
      exactly the four)
- [x] Red 1 — add the `POST /api/chat/oversize` route to `apps/host/server/index.mjs` (import `prepareOversized`;
      handler calls `native.resolveInstance(body.nativeModelId)` and `chatRoot(String(body.sessionId ...))` early,
      replies `{ message }`, 400 `{ error: message }` on failure; keep the pinned calls within the test's 900-char
      window; match the file's compact one-line style)
- [x] Red 1 — verify `tests/oversize.test.mjs` passes fully (all 6 tests, not just the route one) — 6/6 pass
- [x] Red 2 — wire `engineProgress: instanceId => engineProgressMark(native.readyInstances().find(i => i.id === instanceId))`
      into the `createAgentBridge` call in `index.mjs` (import `engineProgressMark` from `./agent/engine-progress.mjs`)
- [x] Red 2 — verify `tests/engine-progress.test.mjs` passes (both tests) — 2/2 pass
- [x] Red 3 — restore the fork's version assertion in `tests/qa1-storage.test.mjs` (`0.2.0-beta` + comment) and
      extend it: cargo === desktop pkg === host pkg (`../package.json`), and `tauri.conf.json` has no overriding
      `version` key (or equals cargo)
- [x] Red 3 — verify `tests/qa1-storage.test.mjs` passes fully (all 6 tests) — 6/6 pass
- [x] Red 4 — fix `killTree` in `apps/host/server/timeskip.mjs` for POSIX (negative-pid group SIGTERM, ESRCH-safe),
      spawn both CLI invocations (`runCli`, `startDetached`) with `detached: true`, and route the runCli
      timeout/abort and startup-timeout kills through `killTree`; leave the Windows `taskkill /T` branch untouched
- [x] Red 4 — verify `tests/timeskip-real.test.mjs` passes fully on Linux (7 tests, including the Stop test) —
      7/7 pass; the Stop test now ends in ~105ms (was ~6s: the alive-poll loop waited out the surviving grandchild)
- [x] Full-suite validation: `npm test` → 0 fails; run it twice more to shake the two known contention flakes
      (model-folder:101 NaN race, host-lifecycle:67 parent-kill timing) — if a flake fires, confirm it passes in
      isolation and record the run in the PR, do not chase it here
      (3 runs, 2026-10-25: 1076 tests / 972 pass / 0 fail / 104 skipped each — no flake fired; 972 = 968 + the 4 fixed)
- [x] Regression sanity: `npm run typecheck` in `apps/host` — 3 PRE-EXISTING errors on main, all the
      dflash2/drafting type gap that task 000712's `26e0c751` (open PR branch) fixes; not duplicated here to
      avoid conflicting with that PR. `node --check` passes on both edited server files
- [x] Record the two contention flakes in `docs/FORK.md` "Notes for the next sync": file:line, failure signature,
      isolation-pass evidence, "flakes, not baseline reds" (FORK.md note 8)
- [x] Record the qa1 fork-adjustment lesson in FORK.md notes: fork edits inside sync-path test files are clobbered
      by the next sync — `qa1-storage`'s version assertion is one, re-apply on sync (FORK.md note 7)
- [x] Structural follow-on (owner call): add `.github/workflows/host-suite.yml` (paths `apps/host/**` + the
      workflow file; ubuntu-latest; setup-node 24; `npm ci` + `npm test`) — recommended. If declined at review,
      instead add `scripts/host_suite_parity.sh` (ci_matrix_parity.sh pattern) and document it in FORK.md
      (ADOPTED per the spec review — workflow added)
- [x] Record the adopted structural decision (CI leg or script, with the reason) in FORK.md notes (FORK.md note 9)
- [x] Update FORK.md upstream-sync ledger/notes if any sync note becomes stale due to these fixes (no ledger row
      changes — no new sync happened; notes 7-9 added instead)
- [x] PR: title starts with `[GUI]` (CONTRIBUTING area check); body leads with problem + result, then approach,
      then validation (passed / failed / not run kept apart — Windows timeskip behavior recorded as not-run in
      this sandbox)
