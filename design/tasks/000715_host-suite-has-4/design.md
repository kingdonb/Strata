# Design: Fix the Host Suite's Four Baseline Reds

## Diagnosis (all four reproduced live in this sandbox, 2026-10-25, main @ e6f8eb6b)

| # | Test (file:line) | Symptom | Classification | Root cause |
| --- | --- | --- | --- | --- |
| 1 | `tests/oversize.test.mjs:56` | `assert.ok(at > 0)` fails — the string `path === '/api/chat/oversize'` is absent from `server/index.mjs` | **Real defect (sync drift)** | The v0.2.3.1 sync (`38d95431`) brought `server/oversize.mjs`, its test, and the UI caller (`src/lib/store.ts:1424` POSTs `/api/chat/oversize`), but not the `index.mjs` route. Both oversize buttons on the too-large error card fail at runtime (toast). |
| 2 | `tests/engine-progress.test.mjs:20` | regex `/engineProgress: instanceId => engineProgressMark\(/` does not match `index.mjs` | **Real defect (sync drift)** | Same sync brought `agent-bridge.mjs`, which accepts an `engineProgress` callback (`agent-bridge.mjs:120`) and its stall watchdog consumes marks (`agent-bridge.mjs:459`). `index.mjs:170` passes no callback → default no-op. Behavioral effect: a local engine reading a long prompt is silent to the Harness; within `engineGraceMs` the watchdog kills the turn at `stallMs` (4 min) with "The assistant stopped answering" even though `prompt_read` is moving (`engine-progress.mjs` docstring, upstream #3623). |
| 3 | `tests/qa1-storage.test.mjs:55` | `+ '0.2.0-beta' - '0.2.3'` at :60 | **Stale expectation (sync regression)** | The fork's v0.2.2-era test asserted `assert.equal(cargo, '0.2.0-beta')` with a fork comment. The v0.2.3.1 sync re-took the upstream test file and clobbered the adjustment with upstream's `'0.2.3'` pin. FORK.md "Versioning (deliberate)": the fork stays `0.2.0-beta`. Also: the test's title names `tauri.conf.json` but the test never reads it (the file has no `version` key — Tauri v2 falls back to Cargo.toml's). |
| 4 | `tests/timeskip-real.test.mjs:98` | `the revision command (a grandchild of the job) was ended too — true !== false` at :119 | **Real behavioral bug (POSIX)** | `server/timeskip.mjs:148` `killTree`: Windows uses `taskkill /PID <pid> /T /F` (tree kill, correct); POSIX does `child.kill('SIGTERM')` — signals only the direct child (the python `strata.py timeskip` job). The revision command is a grandchild spawned by `strata_cli/cli.py:1579` (`subprocess.run(a.revise_command, shell=True, cwd=str(candidate), ...)`) with no new session, so it survives Stop and keeps running for its full natural lifetime. |

Reproduction: `npm ci` in `apps/host`, then `npm test` → 1076 tests, 968 pass, 4 fail (exactly the four above),
104 skipped (platform/product-gated). The two contention flakes did not fire this run — they are intermittent
under full-suite load; both pass in isolation (task 000712 evidence, 3× each).

## Fixes

### Red 1 — wire the oversize route (`apps/host/server/index.mjs`)

Add, in the exact-path dispatch chain (matching neighbors' compact style), a POST handler:

```js
if (path === '/api/chat/oversize') {
  try {
    const instance = native.resolveInstance(body.nativeModelId);
    const prepared = await prepareOversized({ mode: body.mode, text: String(body.text ?? ''), root: chatRoot(String(body.sessionId ?? '')), instance });
    return json(res, 200, { message: prepared.message });
  } catch (error) { return json(res, 400, { error: error.message }); }
}
```

- Import `prepareOversized` from `./oversize.mjs`.
- `mode` is validated inside `prepareOversized`/`oversizedReplacement` (only 'file' | 'preview' produce a
  replacement; the UI sends one of the two). Validate `body.mode` up front with a 400 if it is neither — keep it
  AFTER the two resolver calls the test pins, or compact enough that both `chatRoot(String(body.sessionId` and
  `native.resolveInstance(body.nativeModelId` stay within 900 chars of the route match (the test slices
  `at + 900`).
- Reply shape: `{ message }` — exactly what `store.ts:1424` reads (`reply.message` → `dropFailedExchange` →
  `sendMessage(reply.message)`). Non-2xx makes `api.post` throw → the existing toast path.
- Token counting: `prepareOversized` defaults `fetchImpl = fetch` and asks the local engine's
  `/v1/messages/count_tokens` (`agent/context-fit.mjs:49`); it falls back to 3 chars/token when the engine
  doesn't answer. No extra plumbing needed.
- Failure semantics: `native.resolveInstance` throws when no model is loaded ("Choose a loaded model ID.") → 400
  → toast. Correct: oversize only arises with a loaded model, and unloading between error and retry is a genuine
  "cannot prepare".

### Red 2 — wire engineProgress into the agent bridge (`apps/host/server/index.mjs`)

```js
import { engineProgressMark } from './agent/engine-progress.mjs';
// inside the createAgentBridge options (line ~170):
engineProgress: instanceId => engineProgressMark(native.readyInstances().find(i => i.id === instanceId)),
```

- `native` (`createNativeControl`, defined at :141, before the bridge) exposes `readyInstances()` — internal
  instance objects including `metrics` (the `localInstances` mapping at :181 already reads `i.metrics`). Prefer
  `readyInstances()` over `state()`: no `structuredClone` per watchdog tick (the tick runs every ≤15 s per turn).
- `publicState()` also carries `metrics` (it strips only `key/configPath/fingerprint/mcpServers`), so either
  resolver works; the test pins only the `engineProgress: instanceId => engineProgressMark(` head.
- The callback is invoked lazily inside the watchdog, so definition order is safe.
- Risk: none beyond restoring upstream behavior — with no marks the watchdog is strictly more trigger-happy.

### Red 3 — restore the fork's version assertion and make the title true (`apps/host/tests/qa1-storage.test.mjs`)

Replace the last assertion block with the fork adjustment restored, plus the two reads the title promises:

```js
assert.equal(cargo, pkg);
// fork: the app version stays 0.2.0-beta (approved versioning decision — no blind bumps);
// upstream's line expects its own 0.2.3 — re-apply this on every host-test sync (FORK.md).
const hostPkg = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8')).version;
const conf = JSON.parse(await readFile(new URL('src-tauri/tauri.conf.json', root), 'utf8'));
assert.equal(cargo, hostPkg, 'the version the host reports is the app version');
assert.ok(conf.version === undefined || conf.version === cargo, 'tauri.conf.json does not override the app version');
assert.equal(cargo, '0.2.0-beta');
```

- Restores what the fork had (pin + comment) and strengthens it: the test now proves its own title
  ("Cargo.toml, tauri.conf.json and the desktop package agree on the app version the host reports") instead of
  pinning an upstream number. `conf.version === undefined || conf.version === cargo` documents the actual Tauri
  fallback without demanding a config change.
- Add a "re-apply on sync" line to FORK.md's "Notes for the next sync" — this clobber is the lesson (fork
  adjustments inside synced test files vanish on the next sync unless noted).

### Red 4 — kill the whole tree on POSIX (`apps/host/server/timeskip.mjs`)

```js
function killTree(child) {
  try {
    if (process.platform === 'win32' && child.pid) spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
    else if (child.pid) process.kill(-child.pid, 'SIGTERM');   // the whole process group: the job, the revision command and its Node
  } catch { /* already gone (ESRCH lands here too) */ }
}
```

- Spawn both CLI invocations with `detached: true` (`runCli` at :305 and `startDetached` at :454) so the python
  job leads its own process group; the grandchild (python → `sh -c` → node revise) stays in that group, so one
  negative-pid signal reaches everything. The `sh -c` shell execs a simple command, so the grandchild is the node
  process itself — still in the group.
- Route `runCli`'s timeout (:317) and abort (:324) kills through `killTree` too — same tree contract, and a bare
  `child.kill` would no longer reach the group once spawns are detached.
- Keep `startDetached`'s startup-timeout kill (:478) consistent (`killTree` as well).
- Windows: `detached: true` + `windowsHide: true` changes nothing for `taskkill /T` (it walks the parent-child
  tree, not groups). Semantic note: a detached job no longer receives a terminal Ctrl+C aimed at the host's
  group — for a fire-and-forget job ("the job goes on without the caller waiting") that is the intended reading;
  recorded here so the next reader doesn't treat it as an accident.
- Fallback on ESRCH: the negative-pid kill throws when the group is already gone — the catch absorbs it
  (same as today's catch). If python died but the grandchild lingers (rare), `stop`'s existing 8 s settle +
  folder-retry loop covers the copy deletion; the tree kill failing closed is no worse than today.

### Flakes (record only)

Record in FORK.md notes: `tests/model-folder.test.mjs:101` (count via a child process can race to NaN under
full-suite FS/process pressure; passes in isolation) and `tests/host-lifecycle.test.mjs:67`
(`STRATA_EXIT_WITH_PARENT` parent-kill timing; 4/4 in isolation). Not fixed here — fixing them is their own
ticket if they start flaking often.

### Structural follow-on (owner call)

Recommend: `.github/workflows/host-suite.yml` — `on.push/pull_request.paths: ['apps/host/**', '.github/workflows/host-suite.yml']`,
ubuntu-latest, `setup-node@v4` with Node 24 (engines floor is `>=24.12.0`; runners' preinstalled Node is older),
`npm ci --no-audit --no-fund` in `apps/host`, `npm test`. The suite is engine-free and GPU-free (this sandbox has
no GPU and runs it), python3 is preinstalled on runners so the timeskip legs run, and the known-flake risk is the
same class CI already tolerates elsewhere. This is the only option that protects PRs from contributors who never
read docs. Fallback if the owner declines a third workflow: `scripts/host_suite_parity.sh` (the
`ci_matrix_parity.sh` pattern) documented in FORK.md. Record the adopted decision in FORK.md notes.

## Merge note (2026-10-25, post-approval)

PR #31 (task 000712) merged into main while this PR was open. Base merged into the branch (`40ac3a10`):
the only conflict was `docs/FORK.md`'s notes list (both sides appended after note 6 — union resolution, all
notes kept, main's two renumbered 10–11); `apps/host/server/index.mjs` auto-merged cleanly (the two changes
occupy disjoint regions). Re-validated on the merged tree: `node --check` clean on both server files, full
suite **1085 tests / 981 pass / 0 fail / 104 skipped** (000712's nine new tests included), and
`npm run typecheck` is now clean on the branch (000712's `26e0c751` fix came in with the merge — the
"pre-existing typecheck red" note in the PR body is resolved by this merge).

## Implementation notes (2026-10-25, implementation phase)

- **Order that worked:** baseline reproduce → Red 1 (route) → Red 2 (wiring) → Red 3 (test restore) → Red 4
  (killTree) → full suite ×3 → FORK.md records → CI leg. Each red verified in isolation before the next.
- **The oversize route** landed after the `/api/chat/attachments` POST block (chat-related POST cluster),
  using the file's existing helpers (`readBody`, `error`, `json` from `util.mjs` — all already imported).
  Validation order inside the handler: mode check (400) → try { resolveInstance + prepareOversized →
  `{ message }` } catch → 400. All three test-pinned calls sit within ~400 chars of the route match (window
  is 900). Gotcha: avoid apostrophes in single-quoted strings in this file (`chat's` broke the literal on the
  first attempt — caught by `node --check` before any test ran).
- **The engineProgress wiring** is exactly two lines: the import and the option after `expertSampling` in the
  `createAgentBridge` call. `native` is defined ~30 lines above the call and the callback is lazy, so no
  ordering hazard. `readyInstances()` returns internal objects with `metrics` — verified against the
  `localInstances` mapping which already reads `i.metrics?.engine?.max_context`.
- **The Stop test's runtime dropped 6121ms → ~106ms** with the group-kill fix: it previously burned its
  alive-poll budget (40 × 150ms) waiting for a grandchild that never died. The suite is faster overall.
- **Full-suite validation:** 3 runs, each 1076 tests / 972 pass / 0 fail / 104 skipped. No flake fired
  (they are intermittent; recorded as such, not chased).
- **Typecheck caveat:** `npm run typecheck` fails on main with 3 pre-existing TS2339 errors
  (`NativeModels.tsx` reading `dflash2`/`drafting` off untyped state) — that is task 000712's ride-along,
  fixed in `26e0c751` on its open PR branch. Not duplicated here (would conflict with that PR). The 000712
  design doc's claim that the gap was "fixed in 26e0c751" refers to that branch, not main.
- **CI leg:** `host-suite.yml` mirrors the house style (`actions/checkout@v7` + `persist-credentials: false`,
  `timeout-minutes: 20`, named job). `setup-node@v4` with `node-version: 24` meets the engines floor
  (`>=24.12.0`). The suite is engine/GPU-free and the runners ship python3, so the timeskip legs run there too.
  **Verified live on PR #32 (2026-10-25):** the leg triggered on both push and pull_request events and passed
  (~70s each) — ubuntu + Node 24 + `npm ci` + `npm test` is green on GitHub's runner, same 1076-test suite as
  the sandbox; the two old matrix workflows correctly did NOT trigger (their path filters exclude
  `apps/host/**` — the rot-gap this task closes).
- **FORK.md records:** notes 7 (sync-clobber lesson + re-apply instruction), 8 (the two flakes with signatures
  and isolation evidence), 9 (CI-leg decision, dated, with the declined alternative and the one-file revert note).
- **Unchanged on purpose:** the `runCli` timeout semantics (30 min, reported as timeout — unchanged), Windows
  `taskkill /T` branch (byte-identical), and the two flaky test files (not touched).

## Learnings (for future agents on this codebase)

- **Host-sync drift class:** the v0.2.3.1 sync took `apps/host/server/agent/*` modules and `apps/host/tests/*`
  but not every `index.mjs` wiring line. When a synced host test asserts a string in `index.mjs`, check
  `git log -S '<string>' -- apps/host/server/index.mjs` first — empty history means the product line never came
  over. Both reds #1 and #2 were this.
- **Sync clobbers fork test adjustments:** fork edits inside files that are sync paths (e.g.
  `apps/host/tests/qa1-storage.test.mjs`) get overwritten by the next sync. Fork adjustments need a
  "re-apply on sync" note in FORK.md's notes list.
- **Suite runner:** `npm test` = `scripts/test.mjs` = `node --test tests/*.test.mjs` (flat files, sorted). No
  shell globbing involved; adding a file adds it automatically. Full suite in this sandbox: 1076 tests /
  104 skips (platform-gated), ~2 min, no GPU or downloads needed.
- **index.mjs style:** minified single-line statements, `json(res, <code>, { error: message })` for errors,
  exact-path dispatch via `path === '/api/...'`. Tests that slice `index.mjs` windows (like oversize's 900 chars)
  constrain how verbose a handler may be — keep the pinned calls early in the handler.
- **This sandbox's npm policy:** lifecycle scripts are blocked (`npm warn install-scripts`); esbuild's postinstall
  is skipped but the binary ships in the optional platform package, so tests importing esbuild still work after
  plain `npm ci`. `apps/host/node_modules` may be absent in a fresh clone — run `npm ci` before judging test
  results, or you will see a phantom 5th failure (`qa1-storage` "item 8", `ERR_MODULE_NOT_FOUND: esbuild`).
- **timeskill process chain:** node host → `python strata.py timeskip run` → (cli.py `subprocess.run(shell=True)`)
  → revise command. Only Windows tree-killed it; POSIX needs a process group (`detached: true` + negative-pid
  kill). Same fix applies anywhere else this codebase spawns job-trees (`killTree` is the one shared helper).
- **FORK.md is the decision ledger:** version line, skip list, sync notes (incl. owner decisions with dates).
  Anything an owner later needs to re-apply or revisit belongs there, not only in a PR body.
