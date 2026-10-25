# Requirements: Toolchain Unlock — Provision the Dev Environment and Evaluate the M2 Unlock

## Background

This is the fork `kingdonb/Strata` — a development line of `Niko1221/Strata` with a divergent
Apple-Silicon Metal/Qwen3.6 kernel line (`docs/FORK.md`). Over the week of 2026-10-19…25, agents on
successive tickets rediscovered the same sandbox terrain every time: the pip-less system Python, the
ephemeral `/tmp`, the CI matrix that local work never fully mirrored (the `test_lifeline` red that
reached CI because nothing local ran the full server suite), the upstream-sync survey method, and
where M2 session evidence lives.

Re-scoped per Kingdon, 2026-10-25, from an evaluation spike into an implementation ticket. Seven
workstreams share one theme: **make the environment carry the load, so the owner's M2 handles only
what genuinely needs Apple silicon.** The Strata repo should come provisioned with as much machinery
as possible, so every new story/ticket is fully empowered in the existing sandboxes.

## Scope — the seven workstreams

| # | Workstream | Deliverable(s) |
| --- | --- | --- |
| 1 | Codify the environment | `docs/ENVIRONMENT.md` (+ one-line pointer from `AGENTS.md`) |
| 2 | One-shot provisioning | `scripts/sandbox_setup.sh` with a capabilities report |
| 3 | CI-matrix parity | `scripts/ci_matrix_parity.sh` |
| 4 | Upstream sync tooling | `scripts/upstream_survey.sh <from> <to>` + machine-readable skip list |
| 5 | GitHub read token | Operator adds a project secret; the ticket documents the diagnostic path |
| 6 | M2 feedback loop | `docs/m2-sessions/` archive + runbook capture-step edits |
| 7 | Hardware-unlock evaluation | `docs/M2_HARDWARE_UNLOCK_EVAL.md` — recommendation only |

## User stories

### US1 — The environment written down once
As an agent starting a Strata ticket in a fresh sandbox, I want the environment facts recorded in the
repo, so I stop re-deriving them from scratch and stop repeating the week's mistakes.

Acceptance criteria:
- [ ] `docs/ENVIRONMENT.md` exists and covers, at minimum: system Python 3.13 has no pip/ensurepip and the `get-pip.py` bootstrap into a `--without-pip` venv; `requirements.txt` (runtime, pinned) vs `requirements-build.txt` (cmake, ninja); `/tmp` is ephemeral across terminal invocations — scratch lives under the project dir and is deleted after use; Node ≥ 24.12.0 per `apps/host/package.json` `engines` — verify, don't assume; `SQLX_OFFLINE=true` for worker builds, `.sqlx/` in-repo; the `wit-bindgen` Makefile gotcha (`cargo install wit-bindgen` installs the library crate — the CLI is `wit-bindgen-cli`); `api.github.com` / `raw.githubusercontent.com` reachable from sandboxes while Actions logs 403 anonymously (→ US5); the `python -S` / `-I` lesson (site-packages invisible to `find_spec` — never gate behavior on package-visibility probes inside a site-less process); the public-RPC rate-limit rotation + backoff note (nocknock-side, cross-reference only); the sim pattern (`g++ -O2 -std=c++20 -I metal/src -I third_party/ggml metal/src/ref_quant.cpp metal/tests/moe_sim.cpp -o moe_sim && ./moe_sim`) as the standing way to host-verify kernel semantics without the M2.
- [ ] Every entry carries a status — `verified` (checked in a sandbox, with the date) or `reported` (from a session record, target repo to confirm) — and a source (file path, workflow, or ticket record), per the repo's rule that a claim carries its evidence.
- [ ] `AGENTS.md` gains a one-line pointer to `docs/ENVIRONMENT.md` in its "Working on the code" list.

### US2 — One-shot provisioning
As an agent on a fresh sandbox, I want one script to take the checkout from zero to productive in
minutes, identically every time, and to tell me exactly what is ready and what is missing.

Acceptance criteria:
- [ ] `scripts/sandbox_setup.sh` exists and runs the pip bootstrap → runtime venv from `requirements.txt` → optional build requirements (`--build-requirements`) → node/npm version check → `SQLX_OFFLINE` check → prints a capabilities report (what is ready, what is missing, per probe).
- [ ] It is idempotent: re-running a prepared checkout skips completed steps and still prints the report.
- [ ] All scratch (venvs, reports) lives under the project directory, never `/tmp`, and the script's report says where it put things.
- [ ] On a fresh sandbox the script runs clean end-to-end and exits 0; it exits non-zero only when a required capability is missing, naming it.
- [ ] It changes no tracked file (venvs and reports are git-ignored or deleted).

### US3 — CI-matrix parity pre-push
As a Strata contributor, I want one local command that reproduces the two minimal-matrix CI jobs plus
the full server suite, so a test that passes here but fails in the requirements-only environment (the
`test_lifeline` class of failure) never reaches CI again.

Acceptance criteria:
- [ ] `scripts/ci_matrix_parity.sh` exists and reproduces, locally: the requirements-only venv; the rich/textual-invisible assertions; both smokes (`tools/minimal_server_smoke.py`, `tools/minimal_cli_smoke.py`); and the full server suite — the workflow's "Run full server suite without terminal packages" step (`"$venv/bin/python" -m unittest discover -s serve -p 'test_*.py'`, the step CI numbers as 6 because the log view counts "Set up job" as step 1).
- [ ] It also runs the Linux legs of the portable-monitor job (bundle build + stdlib smoke); the textual-installed legs are available behind a flag and skipped by default.
- [ ] A deliberately-broken requirements-only regression (e.g. reverting a `serve/` fix) makes the script fail with the failing command and test named.
- [ ] Scratch stays under the project dir and is cleaned after the run; the summary (versions, pass/fail per leg) is printed.

### US4 — Upstream sync made cheap and complete
As the operator who syncs upstream, I want a parameterized script that runs the survey, applies the
skip list, and generates the `FORK.md` ledger row, so recurring syncs are cheap and complete.

Acceptance criteria:
- [ ] `scripts/upstream_survey.sh <from> <to>` runs the four-command survey (fetch tags; `diff --name-only` per path area; commit subjects per area; release-notes pointer) against the `upstream` remote for the `<from>..<to>` range.
- [ ] It can apply the skip list on a branch (revert modified files to the merge-base, delete upstream-new files), using a machine-readable `scripts/upstream_skip.txt` whose entries carry the same paths and reasons as `docs/FORK.md`'s table, and which `FORK.md` points to.
- [ ] It prints a ready-to-paste `FORK.md` ledger row (date, synced-through tag + sha, range, commits/files/±counts, merge-base, proposed slices) for the given range.
- [ ] Running it against `v0.2.2` and `v0.2.3.1` reproduces the two recorded ledger rows (ranges `3d1fb480..011c9e60` and `011c9e60..7ddc17a3` with their commit/file/±counts).
- [ ] It never merges or pushes: the sync stays path-scoped and deliberate, one PR per slice (`FORK.md`'s standing rule).

### US5 — CI logs diagnosable without the owner
As an agent diagnosing a post-merge red, I want a documented, token-based path to the failing job's
Actions logs, so local reproduction does not depend on the owner pasting logs.

Acceptance criteria:
- [ ] The operator adds a fine-grained `GITHUB_TOKEN` (Actions: read; metadata) as a Helix project secret; the recipe to create it is written down.
- [ ] `docs/ENVIRONMENT.md` (or the WS5 section of it) documents the diagnostic path end-to-end with the exact curl calls: list the run's jobs → fetch the failing job's log → paste the failure into the ticket record.
- [ ] The token carries no write scope; the optional extension (Issues/PR read-write for agent-filed decision notes) stays an owner decision, recorded as an open question.
- [ ] The secret is added by the operator when ready — not by this ticket.

### US6 — The M2 feedback loop
As an agent, I want each M2 session's compiler logs, gate outputs and telemetry archived in-repo under
`docs/m2-sessions/`, so I can mine prior compile errors and gate numbers instead of rediscovering them.

Acceptance criteria:
- [ ] `docs/m2-sessions/` exists with a `README.md` index: one row per session (date, runbook, build sha, headline result, artifact links), linking to the records that already exist in-repo (`bench/results/2026-10-18-m2-q36-prefill`, the runbooks' filled results tables, the ticket cards).
- [ ] Per-session directories hold: the engine log (the run config's `log` file), the app diagnostics (the Save-logs output), gate outputs (solo/cmp gate JSONs, `q36_chunk_parity` output), telemetry lines (dispatch, memory, swap), and a `RESULTS.md` copy of the filled results table.
- [ ] Large logs are gzipped (threshold stated in the index README), no binaries, and never an API key (`docs/TROUBLESHOOTING.md`'s rule).
- [ ] The two runbooks' capture steps (session-#3 S10, validation-session S8/S10) point their Save-logs / `cp` targets at `docs/m2-sessions/<this-session>/` instead of "a session-results folder".
- [ ] Session #3's two fixes (the empty-`STRATA_API_KEY` spawn bug, the catalog filter omitting Q36 on Mac) are cited in the index as the proof of value.

### US7 — The hardware-unlock evaluation
As the owner, I want the standing written evaluation of the M2 unlock options, informed by the week of
evidence, so I can decide with the trade-offs laid out.

Acceptance criteria:
- [ ] `docs/M2_HARDWARE_UNLOCK_EVAL.md` exists and compares: always-on Apple node as a Helix server asset vs compile-only microservice vs macOS VM vs status quo.
- [ ] Each option states: costs, ops burden, license posture (including the macOS-on-Apple-hardware-only reality for VMs), which Helix mechanism would carry it, and how artifacts flow back (WS6's archive; WS5's token).
- [ ] It states the revised working agreement each option would imply (the M2's validation role, owner contact time) and ends with a recommendation explicitly marked "the owner decides; this ticket only proposes".
- [ ] It cites the week's evidence: the runbook pattern works (sessions #1–#3), the interactive loop's measured cost (75–150 min wall clock per session, ~15 min owner hands-on), and the sim pattern covering host-verifiable semantics without the M2.
- [ ] No infrastructure is changed by this ticket — the evaluation is a document.

## Constraints

- **What does not change:** Benchmark Day stays gated (tally 4/24); no benchmark numbers are published
  from this work; the M2 remains the validation instrument for runtime gates unless the owner rewrites
  the agreement; production launch paths stay byte-identical.
- **No engine/`metal/` coupling anywhere in this ticket.** All deliverables are additive shell scripts
  and docs; no changes to `strata.py`, `serve/`, `src/`, `sycl/`, `include/`, or `metal/` code. The
  only existing-file edits are: one `AGENTS.md` pointer line, the two runbook capture steps, a
  `FORK.md` pointer to the machine-readable skip list, and (git-ignored) nothing else.
- Repo house rules (`CONTRIBUTING.md`) apply throughout: no claim without its measurement or source;
  facts read from session records are marked as reported, not verified.

## Validation

- The setup script runs clean on a fresh sandbox and prints the capabilities report.
- The parity script reproduces both matrix jobs locally and runs the full server suite.
- The survey script reproduces the v0.2.2 and v0.2.3.1 ledger rows from the tags.
- `docs/ENVIRONMENT.md` is reviewed by the operator; the secret is added by the operator when ready.
- No engine/`metal/` coupling anywhere in this ticket (diff scope check).

## Open Questions

1. **Where do the `SQLX_OFFLINE` and `wit-bindgen` Makefile facts live?** Neither appears in the Strata
   tree (no sqlx, no `cargo install wit-bindgen`) nor in `mecris` from this sandbox. Which repo do they
   belong to, so `docs/ENVIRONMENT.md` can cite the source? Until answered, both entries ship marked
   `reported` with "owning repo to confirm".
2. **Backfill the M2 archive?** Sessions #1–#3's raw artifacts live in ticket chats and on the owner's
   Mac. Should this ticket backfill what is retrievable into `docs/m2-sessions/`, or start the archive
   from the next session and index pointers to the ticket records for #1–#3?
3. **Auto-provisioning:** should the Helix project's `.helix/startup.sh` call `scripts/sandbox_setup.sh`
   so every new ticket starts provisioned, or is the agent-invoked flow (documented in
   `ENVIRONMENT.md`) enough?
4. **WS5 extension (owner's call):** should the token also carry Issues/PR read-write so agents can
   file decision notes, or stays read-only?
5. **WS7 anchoring:** is there a cost ceiling (e.g. a monthly budget or hardware budget) the hardware-
   unlock recommendation should be anchored against?
