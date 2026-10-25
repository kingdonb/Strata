# Design: Toolchain Unlock — Provision the Dev Environment and Evaluate the M2 Unlock

## Overview

Seven additive workstreams in the Strata fork, one theme: the environment carries the load; the M2
handles only what needs Apple silicon. Everything lands in the repo as shell scripts under a new
`scripts/` dir plus docs; nothing touches the engine, the server, or the launch paths.

The design below is grounded in paths verified in this sandbox on 2026-10-25. Where a charter fact
could not be verified from here (`SQLX_OFFLINE`, the `wit-bindgen` Makefile), it is carried as
`reported` with the verification step assigned, not silently restated as fact.

## Grounding — paths this spec was written against (all verified)

| Fact | Where |
| --- | --- |
| CI job A "Minimal serving runtime" | `.github/workflows/terminal-minimal-server.yml` — requirements-only venv (Python 3.11), `tools/minimal_server_smoke.py --report`, then the full server suite `"$venv/bin/python" -m unittest discover -s serve -p 'test_*.py'` (the step CI numbers as 6 — the log view counts "Set up job" as step 1) |
| CI job B "Portable monitor client" | `.github/workflows/terminal-portable-monitor.yml` — bare-interpreter `tools/minimal_cli_smoke.py --report` (no optional packages: the rich/textual-invisible assertions), `packaging/monitor_bundle.py build` + `tools/portable_monitor_smoke.py`, textual legs (3.11 + Linux only) |
| Fork ledger | `docs/FORK.md` — upstream syncs table (v0.2.2: `3d1fb480..011c9e60`, 404 commits, 590 files, +52,967/−2,271; v0.2.3.1: `011c9e60..7ddc17a3`, 131 commits, 294 files, +14,913/−661), the four-command survey method, the skip-list table with reasons, "path-scoped and deliberate, one PR per slice — never a blind merge" |
| M2 runbooks | `docs/M2_VALIDATION_SESSION_RUNBOOK.md` (session #2), `docs/M2_UI_SESSION_3_RUNBOOK.md` (session #3) — S10 saves the app diagnostics ("Diagnostics → View logs → Save logs") and `cp`s the engine log (the run config's `log` file, `serve/server.py` spawns with `stderr=self.log`) to "a session-results folder" — today a loose destination |
| Sim pattern | `metal/tests/moe_sim.cpp` header: `g++ -O2 -std=c++20 -I metal/src -I third_party/ggml metal/src/ref_quant.cpp metal/tests/moe_sim.cpp -o moe_sim && ./moe_sim` — runs on the Linux sandbox; `q36_chunk_parity.cpp` is the same family (the M2 builds it with the tests glob) |
| Requirements files | `requirements.txt` (pinned runtime, per-Python-version numpy markers), `requirements-build.txt` (cmake 4.4.3, ninja 1.13.2), `requirements-monitor.txt` (textual, optional) |
| Node floor | `apps/host/package.json` → `"engines": { "node": ">=24.12.0" }` |
| Prior lesson cards | helix-specs `design/tasks/000709_upstream-ci-bundled/design.md` (pip bootstrap, ephemeral `/tmp`, the `-S` preflight lesson), `000710_testlifeline-watcher/requirements.md` (step 6 = the server suite; its first CI run surfaced the latent race) |

## 1 — `docs/ENVIRONMENT.md`

**Format:** one section per fact; each entry states *what it is*, *how to check it*, its **status**
(`verified` — checked in a sandbox, dated; or `reported` — from a session record, owning repo to
confirm), and its **source**. The status convention exists because this doc will be cloned to similar
projects and must not state more than its evidence (the repo's own rule: no claim without a
measurement or source).

**Content:** the nine charter facts (see US1's list). Verified from this sandbox today: the pip
bootstrap recipe, the ephemeral `/tmp`, the Node floor, GitHub reachability + the Actions-403 rule,
the `-S`/`-I` lesson, the sim pattern command, the requirements files. Carried as `reported`:
`SQLX_OFFLINE=true` for worker builds with `.sqlx/` in-repo, and the `wit-bindgen` Makefile gotcha —
neither appears anywhere in Strata or mecris from here; the implementation step is to locate the
owning repo (likely the Helix worker build), confirm, and flip the status, or drop the entry.

**Audience and tone:** written for agents first, operator second; plain words, short sentences
(the docs' style rule). Two cross-links: the Actions-403 entry points to the WS5 recipe; the sim
entry points to `docs/QWEN36_METAL.md` §11.

**AGENTS.md pointer:** one line in "Working on the code": environment and sandbox facts →
`docs/ENVIRONMENT.md`. (The fork's `AGENTS.md` is deliberately fork-specific — `FORK.md` — so this
edit is in keeping with it.)

## 2 — `scripts/sandbox_setup.sh`

**Invocation:** `scripts/sandbox_setup.sh [--build-requirements] [--venv DIR]`. Default venv: `.venv`
(the repo's convention — `requirements.txt`'s header says setup.py installs into `.venv`).

**Steps, in order, each idempotent:**

1. **Python probe + venv.** Pick `python3`, require ≥ 3.10 (the repo's floor). If the interpreter has
   no pip/ensurepip (the sandbox's 3.13 case): `python3 -m venv --without-pip "$VENV"` then
   `curl -fsSL https://bootstrap.pypa.io/get-pip.py -o .scratch/get-pip.py && "$VENV/bin/python" .scratch/get-pip.py`.
   Otherwise a plain venv. This is 000709's recorded recipe, promoted from a learning into code.
2. **Runtime deps.** `"$VENV/bin/python" -m pip install -r requirements.txt`. Record the interpreter
   version and which numpy pin the version markers selected (CI runs 3.11 → 2.4.6; a 3.13 sandbox
   gets 2.5.3 — the report shows the skew instead of hiding it).
3. **Build deps (optional, `--build-requirements`).** `pip install -r requirements-build.txt`
   (cmake, ninja) — only for tickets that compile something locally (e.g. the sim).
4. **Node probe.** `node --version`, `npm --version`; compare `process.versions.node` against the
   `apps/host/package.json` engines floor (≥ 24.12.0). Missing Node is reported as a gap for
   host-work tickets, not fatal for terminal/engine tickets — the report carries a per-probe
   `required?` column so the exit decision is visible.
5. **`SQLX_OFFLINE` check.** Print the variable's state; the probe is labeled `reported` until the
   owning repo is confirmed (Open Question 1). The check is cheap and stays even then.
6. **GitHub reachability.** `curl -fsS https://api.github.com/rate_limit` and a HEAD on
   `raw.githubusercontent.com` — no token needed; a 403 from an Actions-logs endpoint is the
   documented rule, not a failure (cross-link the WS5 recipe).
7. **Sim-toolchain probe.** `g++ --version` present (the sim pattern's only host dependency).

**Capabilities report:** a stdout table — probe | result | required? | status — plus where the venv
and scratch live. Exit 0 when every required probe passes; exit 1 naming the missing ones. Scratch
under the project dir (`.scratch/`), deleted after bootstrap; the venv persists (git-ignored —
confirm `.gitignore` covers `.venv*`; if not, add the one line).

**Deliberately not a wrapper:** no Python, no config file — one bash script, the repo's root-level
shell-script pattern (`setup.sh`, `bench.sh`, `update.sh`). Optional wiring into the Helix project's
`.helix/startup.sh` (a stub today) is Open Question 3 — the script itself stays agent-invoked-capable.

## 3 — `scripts/ci_matrix_parity.sh`

**Invocation:** `scripts/ci_matrix_parity.sh [--full]`. Builds a fresh requirements-only venv
(same recipe as WS2, `--without-pip` + get-pip when needed — the two scripts duplicate these ~10
lines on purpose; a shared helper is not worth the coupling for two scripts) and runs the legs in
CI's order, stopping at the first red with the failing command echoed:

- **Leg A — minimal serving runtime** (mirrors `terminal-minimal-server.yml`): venv from
  `requirements.txt` only → `tools/minimal_server_smoke.py --report .scratch/minimal-server-smoke.json`
  → the full server suite: `"$VENV/bin/python" -m unittest discover -s serve -p 'test_*.py'`.
  This leg is the one that catches the `test_lifeline` class: a regression in the requirements-only
  environment (no `rich`/`textual`/`regex`) that a full-dev-env local run cannot see.
- **Leg B — portable monitor, Linux legs** (mirrors `terminal-portable-monitor.yml`): the bare
  system interpreter without optional packages → `tools/minimal_cli_smoke.py --report` →
  `packaging/monitor_bundle.py build .scratch/strata-monitor.pyz` +
  `tools/portable_monitor_smoke.py --bundle ... --report`. The textual-installed interactive and
  pty legs run only with `--full` (they exercise packaging, not the parity class; default-off keeps
  the pre-push run fast).
- **The rich/textual-invisible assertion** is inherent, not extra: Leg A's venv installs only
  `requirements.txt`, Leg B's smokes run on the bare interpreter — the same absence CI asserts.

**Scratch discipline:** all reports/venvs under the project dir; the parity venv and bundle are
deleted after the run (the ephemeral-`/tmp` lesson applied in reverse — nothing here lives in `/tmp`
at all). The summary (interpreter version, per-leg pass/fail, suite counts) prints at the end.

**Known skew, stated:** local Python is the sandbox's 3.13; CI is 3.11 (job A) and 3.10/3.11
(job B). The pins carry per-version markers, so the local run is the same commands and the same
dependency *class*, not byte-identical deps — the report records the interpreter so a red is never
misread as CI parity when it is a version skew. (No pyenv/uv install is added for exact parity;
if that is ever wanted it is a separate, opt-in step.)

## 4 — `scripts/upstream_survey.sh <from> <to>`

**Inputs:** two refs (normally upstream tags, e.g. `v0.2.2` `v0.2.3.1`). Uses the `upstream` remote
(`FORK.md`'s recorded `https://github.com/Niko1221/Strata.git`); fetches tags first unless
`--no-fetch`. The path areas are a static list of the fork's top-level dirs (`apps/ bench/ cmake/
docs/ include/ metal/ packaging/ ref/ serve/ src/ strata_cli/ strata_control/ sycl/ tests/ third_party/
tools/ .github/` + root files) — the fork's own layout, not a guess.

**Modes (all read-only unless `--apply` is given):**

- **Survey (default):** per area — `git diff --name-only <from> <to> -- <area>` with count,
  `git log --oneline <from>..<to> -- <area>` capped, and the release-notes delta
  (`docs/release-notes-*.md`) surfaced separately. This is FORK.md's four-command survey, wrapped.
- **`--skip-list`:** echo the effective skip list.
- **`--apply` (on a branch, explicit):** apply the skip list per FORK.md's recorded method — for each
  entry: files modified between merge-base and `<to>` reverted to the merge-base; files new in
  `<to>` deleted. Refuses to run on `main`. The skip list lives in `scripts/upstream_skip.txt`
  (one path-or-glob per line, `#`-commented reasons), generated at ticket time from FORK.md's
  current table; FORK.md gains a pointer line making the `.txt` its machine-readable form — one
  source of truth, two renderings. When a future sync changes the list, FORK.md's table and the
  `.txt` are updated in the same PR.
- **`--ledger`:** print a ready-to-paste FORK.md row — date, `<to>` tag + sha, the range, commit /
  file / ± counts (`git rev-list --count`, `git diff --name-only | wc -l`, `git diff --shortstat`),
  the merge-base, and the areas with deltas as the proposed slices (the slice decision stays human,
  per the standing rule).

**Non-goals:** no merge, no rebase, no push — the sync stays path-scoped and deliberate, one PR per
slice. The script makes the recurring survey cheap and complete; it does not make it automatic. The
rebase-both-sides lesson (PRs #18/#19) and the serve/-skip ledger amendment live in FORK.md and are
quoted in the script's `--help`, not re-encoded as logic.

**Validation anchor:** `--ledger v0.2.2 v0.2.3.1`-equivalent runs must reproduce the two recorded
rows' numbers (ranges and counts in the grounding table) — that is the acceptance test.

## 5 — The GitHub read token

**Owner action (the only non-agent step in the ticket):** create a fine-grained PAT — repository
access: this fork; permissions: **Actions: read** + **Metadata: read** (metadata is mandatory with
Actions) — and add it as a Helix project secret named `GITHUB_TOKEN`, so sandbox agents see it in
the environment. The ticket writes the recipe into `ENVIRONMENT.md`'s WS5 entry.

**The documented diagnostic path** (plain `curl`, no `gh` dependency):
1. `curl -sS -H "Authorization: Bearer $GITHUB_TOKEN" https://api.github.com/repos/kingdonb/Strata/actions/runs/<run-id>/jobs`
   — find the failed job's `id`.
2. `curl -sSL -H "Authorization: Bearer $GITHUB_TOKEN" .../actions/jobs/<job-id>/logs` — the log
   (a redirect; follow it).
3. Paste the failing section into the ticket record — the diagnosis lives with the ticket, not in
   the agent's head.

**Scope discipline:** read-only. The optional Issues/PR read-write extension (agent-filed decision
notes) is recorded as an open question and is *not* part of the recipe's default.

## 6 — `docs/m2-sessions/`

**Layout:**

```
docs/m2-sessions/
  README.md                      # the index: one row per session + the conventions (sizing, no keys)
  2026-10-18-session-1-prefill/  # per-session dir (date, session N, slug)
    RESULTS.md                   # the filled results table, copied from the runbook/ticket record
    engine-q2_0.log.gz           # the run config's `log` file (gzipped when > ~256 KiB)
    app-diagnostics.txt          # the app's Save-logs output
    gates/                       # solo/cmp gate JSONs, q36_chunk_parity output
    telemetry.txt                # dispatch lines, memory/swap lines, machine-state captures
  ...
```

**Conventions (stated in the index README):** text artifacts only, no binaries; files over ~256 KiB
gzipped with the `.gz` name kept; never an API key (`docs/TROUBLESHOOTING.md`'s rule); every artifact
traceable to the runbook step that produced it (the runbooks' no-invented-commands rule).

**Runbook edits (the only existing-file changes besides the AGENTS.md and FORK.md pointers):**
session-#3 runbook S10 and the validation-runbook's capture step redirect their Save-logs / `cp`
targets to `docs/m2-sessions/<this-session>/…`. The "Save-logs step names this destination" charter
line is thus made literal.

**Seeding:** the index starts with rows for sessions #1–#3 pointing at what already exists in-repo
(`bench/results/2026-10-18-m2-q36-prefill`, the runbooks' filled §5/§6 tables, the ticket cards
`000690`, `000697`) — the evidence trail is connected on day one. Raw-file backfill of #1–#3 is
Open Question 2; the archive's full value starts with the next session (#4), whose artifacts land
directly in the new layout.

## 7 — `docs/M2_HARDWARE_UNLOCK_EVAL.md`

**Structure:** a short decision document, not an essay —
1. **The question:** can the M2 unlock so agents stop treating it as a scarce, owner-mediated device?
2. **The week's evidence** (what changed since the original spike): three runbook sessions completed;
   the interactive loop's measured cost (75–150 min wall clock per session, ~15 min owner hands-on);
   the sim pattern (`moe_sim` / `q36_chunk_parity` on the host) covers kernel semantics verification
   without the M2 — the M2's irreplaceable work is the runtime build + gates + the feel, not
   host-verifiable semantics.
3. **The four options**, each with costs / ops burden / license posture / Helix mechanism / artifact
   flow-back / working-agreement implications:
   - **A. Always-on Apple node as a Helix server asset** — the M2 runs Strata's own server (or just an
     SSH-reachable build+gate service); carried by Helix provider endpoints (serving) plus the WS5
     token and WS6's archive (flow-back). License posture: clean — Apple hardware as intended.
   - **B. Compile-only microservice** — a small authenticated HTTP service on the M2 that runs
     `cmake --build build-metal`, the compile test and the parity gates on request, returning logs
     (which land in `docs/m2-sessions/`). Narrower than A; keeps serving out of scope.
   - **C. macOS VM** — virtualized macOS on non-Apple hardware is not licensed by Apple's EULA; on
     Apple hardware a VM buys little over A. Documented as the option it is, with the licensing line.
   - **D. Status quo** — owner-run runbook sessions; the measured cost is the baseline every other
     option is compared against.
4. **Recommendation** with the reasoning from the evidence, explicitly marked **the owner decides;
   this ticket only proposes** — and the revised working agreement each leading option would imply
   (e.g. A: runtime gates could be agent-driven with the owner's minutes-scale contact kept for the
   feel blocks).

**Explicit non-goals:** no infrastructure is provisioned, no endpoints configured, no agreement
rewritten — the document is the deliverable (charter: "the owner decides; this ticket only proposes").

## Learnings for future agents

- The CI "step 6" naming comes from the Actions log view counting "Set up job" as step 1; the fork's
  own cards (000709, 000710) use it, so keep the label when quoting CI steps but always name the step
  too.
- The fork's skip-list lives in prose (FORK.md's table). Machine-consuming it means a `.txt` twin
  updated in the same PR — don't parse the markdown table.
- The sandbox's system Python is 3.13 with no pip/ensurepip: every venv is created `--without-pip`
  and bootstrapped with `get-pip.py`. CI uses 3.11 (job A) / 3.10–3.11 (job B) — version skew is
  recorded in reports, never assumed away.
- `/tmp` does not survive across terminal invocations in this sandbox; scratch lives under the
  project dir and is cleaned. This applies to the scripts' own artifacts too.
- Session artifacts flow: the engine's stderr goes to the run-config `log` file (not the app's
  Engine-logs dialog, which only captures `serve/server.py`'s own output); per-request numbers
  surface via `/metrics` → Monitor (000697's evidence-routing correction).
- `SQLX_OFFLINE` / `wit-bindgen` are environment facts from the week's session records that are not
  verifiable from the Strata or mecris trees — the ENVIRONMENT.md status convention exists so such
  entries are honestly labeled until their owning repo is confirmed.

## Implementation notes (2026-10-25, during implementation)

- **WS1 probes all ran green** (statuses in docs/ENVIRONMENT.md are earned): Python 3.13.7 no
  pip/ensurepip → bootstrap produced pip 26.2.2; node v24.22.0/npm 11.19.1 ≥ the 24.12.0 floor;
  api.github.com and raw.githubusercontent.com 200; anonymous job-log fetch 403 "Must have admin
  rights to Repository." (run 40213677056, job 121230110062); `-S` find_spec lesson reproduced
  (pip invisible under `-S`, visible without); `moe_sim` built and ran: `all stages OK (55 checks)`.
- **The `/tmp` lesson got a counter-observation:** a probe on 2026-10-25 found `/tmp` persisting
  across two terminal invocations in this sandbox. The entry stays `reported` with the rule intact
  (scratch under the project dir costs nothing), and the probe result is recorded in the doc.
- **Open Question 1 resolved as far as this sandbox reaches:** `sqlx` and `cargo install
  wit-bindgen` exist nowhere in the Strata or mecris trees → both ENVIRONMENT.md entries stay
  `reported` with the charter as source.
- **WS3's first run caught the class it was built for, for real:** on this base (main tip
  `0a3027a6`, the PR #24 merge) the requirements-only server suite fails on exactly
  `serve/test_lifeline.py`'s watcher test — the pre-PR-#25 lifeline bug (PR #25, another ticket,
  open with a green workflow per its spec record; its branch is not on the intermediate server).
  Deterministic 3/3 in isolation, so not a local flake. The script is correct: red → failing
  command + test named, exit 1. Leg B validated green directly (the script stops at leg A's red by
  design). **Completed after the merges:** with PR #25 (`73f652a2`) and this PR (`b0eb8d21`) on
  main, the script ran full-green on main — server suite 930 tests `OK (skipped=14)`, both legs
  green, exit 0. The catch-then-green arc is the tool's proof: it found the bug class, and it
  certifies the fix. **Closing run (the birth-purpose demonstration, requested at close):** on
  main `af38e089` (PRs #25 + #26 + #27 merged) — exit 0; leg A smoke 47 ran `OK (skipped=4)`
  (43 executed); the full server suite **930 tests `OK (skipped=14)` — full green on main for the
  first time**; leg B bare-interpreter legs green; interpreter python 3.13.7 (CI: 3.11 leg A,
  3.10/3.11 leg B — skew recorded, never hidden).
- **Gotcha:** `tools/minimal_cli_smoke.py` and `tools/portable_monitor_smoke.py` require an
  **absolute** `--report` path (`--report must be an absolute new file`) — CI passes absolute
  `RUNNER_TEMP` paths; the parity script does the same via the absolute `$SCRATCH`.
- **.gitignore took two lines, not one** (`.scratch/` and `.venv-parity/`) — the parity venv is
  deliberately kept on a red run for debugging, so it needs ignore coverage of its own.
- **WS4's ledger anchor held exactly:** `--ledger` reproduces both recorded rows byte-for-byte on
  the counts (404/590/+52967−2271; 131/294/+14913−661). Upstream has moved on since the last sync
  (tags now fetched locally: v0.2.4 … v0.2.6) — the next sync's range starts at `7ddc17a3`.
- **The skip list is not static across ranges:** `serve/` was *taken* in the v0.2.2 sync and
  *skipped* in v0.2.3.1 — so `scripts/upstream_skip.txt` keeps the standing list active and per-sync
  amendments commented out (uncomment or pass `--skip-file` per sync). A single static list would
  have wrongly reverted serve/ on a v0.2.2-shaped range.
- **Two `--apply` semantics bugs found by validation and fixed:** (1) `git checkout <sha> -- <path>`
  stages the revert — the staged state then follows a branch switch (46 files came back to the
  feature branch once; `git reset --hard` recovered; the script now uses `git restore --source`
  worktree-only); (2) blind `rm`/`restore` mishandled upstream-new files a clean fork tree does not
  carry (phantom "deleted" counts and untracked resurrections of files past skip decisions removed,
  e.g. `docker/fetch-engines.py`, `strata_cli/bench_standard.py`) — the apply is now index-aware:
  revert only files the fork tracks, drop only upstream-new leftovers that exist on disk, leave
  absent files alone, and decline upstream deletions implicitly (fork keeps its copy).
- **CoS amendment (2026-10-25, on the open PR):** the two capture steps cp'd into
  `docs/m2-sessions/<this-session>/` without creating the parent first — the operator's first
  capture would have failed on a missing directory. Each step now runs `mkdir -p
  docs/m2-sessions/<this-session>/` immediately before its `cp` (placeholder form kept). The PR
  body cannot be edited from this environment (the body was set at proposal time; re-proposing is
  forbidden by the update rule), so the Validation-section note rides the amendment commit's
  message (`docs(m2): create the session dir before the capture cp (CoS amendment on PR #26)`)
  and this record.
- **Upstream's release tags are annotated** — `git rev-parse --short <tag>` returns the tag
  *object's* sha (`v0.2.3.1` → `9bc52164`), not the commit (`7ddc17a3`). The ledger peel
  (`rev-parse --short "$TO^{commit}"`) was fixed after the first tag-form run produced a row with
  tag-object shas; the counts never lied (rev-list/diff auto-peel), only the display did.
- **The survey's default-fetch path validated** with tags as input (`fetched upstream --tags`),
  and the produced row now matches FORK.md's recorded shape exactly:
  `| 2026-10-25 | **v0.2.3.1** (\`7ddc17a3\`), range \`011c9e60..7ddc17a3\` (131 commits, 294
  files, +14913/−661) | ... |`.
