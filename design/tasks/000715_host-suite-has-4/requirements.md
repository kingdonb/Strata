# Requirements: Fix the Host Suite's Four Baseline Reds

## Background

The host test suite (`apps/host`, `npm test`) has **4 baseline reds on main @ e6f8eb6b**, measured in a
pristine detached worktree during task 000712 (evidence: helix-specs `design/tasks/000712_tool-calling-for-real/design.md`,
"Suite baseline" section) and reproduced in this sandbox (full suite: 1076 tests, 968 pass, 4 fail, 104 skipped;
same 4 fails). None are caused by recent PRs.

They rot silently because **no CI workflow runs the host suite**: the two matrix workflows
(`terminal-minimal-server.yml`, `terminal-portable-monitor.yml`) trigger only on serve/tools/packaging paths;
`apps/host/**` is in neither path filter.

Root causes fall into three classes:

1. **Real defects, host-sync drift** (2): the v0.2.3.1 sync (`38d95431`) brought `server/oversize.mjs`,
   `server/agent/engine-progress.mjs` and both test files, but never the two `index.mjs` lines that wire them in
   (`git log -S` on `index.mjs` for both strings: empty). The UI already calls one of them
   (`store.ts:1424` POSTs `/api/chat/oversize`), so the feature is broken at runtime, not just untested.
2. **Sync regression in a test** (1): the same sync clobbered the fork's deliberate version assertion in
   `tests/qa1-storage.test.mjs` (fork had `0.2.0-beta` + explanatory comment; sync replaced it with upstream's
   `0.2.3` pin). FORK.md "Versioning (deliberate)": the fork keeps `0.2.0-beta`.
3. **Real behavioral bug, POSIX only** (1): `server/timeskip.mjs` `killTree` signals only the direct child on
   non-Windows; the revision command (a grandchild: `strata_cli/cli.py:1579` runs it via `subprocess.run(shell=True)`)
   survives Stop. The test asserts the whole tree dies (`timeskip-real.test.mjs:119`).

Plus **two contention flakes** that appear only inside full-suite runs and pass in isolation on main and on PR
branches (record as such, do not fix here): `tests/model-folder.test.mjs:101` (NaN !== 0 at :127 — a count read
through a child process races under load) and `tests/host-lifecycle.test.mjs:67` (STRATA_EXIT_WITH_PARENT
parent-kill timing under load).

## User stories

- **US1 — Oversized messages can be sent.** As a person chatting, when my message is too large for the model's
  window, the error card's two choices (save the text as a file in the chat's folder / shortened preview) work:
  the host prepares the replacement and my message is sent in its place. Today both buttons end in a toast
  ("The message could not be prepared") because the route does not exist.
- **US2 — Long prompt reads are not killed.** As a person using a local model, when the engine is visibly reading
  a long prompt (minutes of silence while `prompt_read` moves), the agent's stall watchdog does not end the turn.
  Today the watchdog gets no engine progress (the wiring is missing), so a healthy 4-minute read can be killed
  with "The assistant stopped answering".
- **US3 — The version test proves the fork's version line.** The Cargo.toml / tauri.conf.json / desktop-package
  agreement test passes against the fork's deliberate `0.2.0-beta` and actually proves what its title says.
- **US4 — Stop ends everything a Time-skip run started.** Stopping a run on Linux (and Mac) ends the job AND the
  revision command it spawned; the run's copies are deleted and nothing leaks a live process.
- **US5 — The suite stops rotting silently** (structural follow-on, owner call): the host suite is exercised
  somewhere automatic (a CI leg, or a documented pre-push step) so future baseline reds surface.

## Acceptance criteria

- [ ] `tests/oversize.test.mjs:56` passes: `index.mjs` contains the `path === '/api/chat/oversize'` route that
      calls `prepareOversized(`, resolves the chat folder via `chatRoot(String(body.sessionId` and the model via
      `native.resolveInstance(body.nativeModelId`, all within the test's 900-char window.
- [ ] `tests/engine-progress.test.mjs:20` passes: `index.mjs` passes
      `engineProgress: instanceId => engineProgressMark(` into `createAgentBridge`; the resolver actually reaches
      the instance's `metrics` (progress is real, not a test-string match).
- [ ] `tests/qa1-storage.test.mjs:55` passes: the fork's `0.2.0-beta` assertion is restored (with the explanatory
      comment), Cargo.toml, desktop package.json and apps/host package.json agree, and `tauri.conf.json` is shown
      to carry no version override (the test's title becomes true).
- [ ] `tests/timeskip-real.test.mjs:98` passes on Linux: after `stop(id)`, the grandchild revision process is gone
      (process-group kill), copies deleted, run reads as cancelled, person's files untouched.
- [ ] Full `npm test` in `apps/host`: 0 fails (the two known contention flakes may still flake under load — they
      pass in isolation and are recorded, not fixed).
- [ ] The two flakes are recorded as flakes (where: FORK.md notes) with their failure signature and the
      isolation pass evidence, so nobody re-diagnoses them as baseline reds.
- [ ] The structural follow-on decision (CI leg vs pre-push script) is recorded in `docs/FORK.md` — adopted or
      rejected with the reason.
- [ ] No weakening of any test: the oversize, engine-progress and timeskip tests keep their assertions; the only
      test change is qa1-storage's version expectation (restoring the fork's deliberate line + strengthening it to
      match its title).
- [ ] Scope limits hold: sandbox-only validation, no M2 work, no Metal coupling, no benchmark claims.

## Constraints

- Fork invariants (FORK.md): app version stays `0.2.0-beta`; no blind version bumps; upstream syncs are
  path-scoped and deliberate.
- `apps/host/server/index.mjs` is written in a compact single-line style — new code matches its neighbors.
- The engine behind the oversize token count is the local engine's own count endpoint
  (`agent/context-fit.mjs` `countTokens`, already tolerant of failure → falls back to 3 chars/token).
- Windows `taskkill /T` already tree-kills; the POSIX fix must not change Windows behavior. Windows validation is
  not possible in this sandbox — record as not-run in the PR.

## Open Questions

- **CI leg or pre-push script?** The recommendation is a CI leg (`.github/workflows/host-suite.yml`, paths
  `apps/host/**`, ubuntu + Node 24, `npm ci` + `npm test`) because only CI protects PRs from people and bots who
  never read docs. If you would rather not add a third workflow, the fallback is a `scripts/host_suite_parity.sh`
  pre-push step documented in FORK.md (the `ci_matrix_parity.sh` pattern). Owner call — recorded in FORK.md either way.
- **Restored version pin:** the fork's pre-sync line pinned the literal `0.2.0-beta` (plus the four-way agreement
  checks). Pin + FORK.md "re-apply on sync" note is the proposal; if you prefer a pure agreement check with no
  literal pin, say so at review.
