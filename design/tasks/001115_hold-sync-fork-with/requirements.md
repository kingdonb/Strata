# Requirements: Sync Fork With Upstream v0.2.40

## Background

The kingdonb/Strata fork last merged upstream tag `v0.2.38` (PR #162, 2026-12-22). Upstream has since released `v0.2.39` (engine 0.1.91) and `v0.2.40` (Strata 0.2.40, Control 0.1.92). The owner approved this sync on 2026-12-23 (`docs/chudmax-sessions/2026-12-23.md`: "The next fork release is cut from the latest upstream (v0.2.40)" — but this task does **not** cut it).

Facts verified during planning (tag `v0.2.40` = `c4420c0d60`, fetched from `https://github.com/Niko1221/Strata.git`):

- 87 upstream commits after `v0.2.38` (same count from fork main `9b6932ba2` and current `d790adec9`; merge-base = `91eb3c22e`, the v0.2.38 tag commit). 423 files changed, +98,552 / −3,729.
- A read-only trial merge (`git merge-tree --write-tree d790adec9 v0.2.40`) gives exactly **16 conflicted files**, none under `engine/src/cascade3` (upstream does not touch it).
- Headline: the DeepSeek-V4.1-Flash-1214 family (`engine/src/dsv41`, family key `deepseek41`). Also: NemoChonk GSQ-RCO kernels on four backends (packs unpublished, `NEMOCHONK_GSQRCO_RELEASED = false` upstream), about a dozen NemoChonk memory fixes, Glimmer prefill/vision fixes, TUI delete of local model files, Hugging Face cache recognition. v0.2.40 changes no engine binaries.

## User Stories

1. **As a fork maintainer**, I want upstream v0.2.40 merged cleanly into the fork's `main` so the fork keeps parity with upstream's Terminal, engine, app and docs, and no fork addition (Cascade-3 engine and release train, Wolf train, built-in Strata tools, tool approval, Qwen3.6 on Apple Silicon) regresses.
2. **As a fork user**, I want upstream's fixes and the new DeepSeek-V4.1-Flash-1214 family available after the sync.
3. **As a Wolf operator**, I want DeepSeek-V4.1-Flash kept out of the Wolf train (not Western weights): `deepseek41` stays in `excluded`, never in `families` or `recommend`; the NemoChonk GSQ-RCO builds stay unreleased (`GSQRCO_RELEASED = false` as upstream has it, no Wolf policy repo entry).
4. **As a reviewer**, I want the PR to list every conflict and how it was resolved, so the merge is auditable against the fork's rule ("take upstream's side, re-apply the fork's addition").

## Acceptance Criteria

- [ ] A `Merge tag 'v0.2.40'` commit exists on the task branch (rebased onto current `main` before the PR); `git diff v0.2.40 <branch>` shows only fork additions — no lost upstream files, no lost fork files.
- [ ] All 16 conflicted files resolved; the PR lists each one and how it was resolved.
- [ ] Wolf policy unchanged on the allowed side: `deepseek41` remains only in `excluded`; `families` and `recommend` still `(inkling-2-mini, nemochonk, cascade-3, glimmer)`; the NemoChonk GSQ-RCO switch stays `false` as upstream has it; the three Wolf test files (`test_fork_train_policy.py`, `test_fork_wolf_release.py`, `test_fork_wolf_e2e.py`) are green.
- [ ] `python3 tools/check_no_ggml.py --sources` reports **0 problems** (upstream's new `engine/src/dsv41/` included).
- [ ] Cascade-3 untouched by the merge: `engine/src/cascade3/` standalone CMake + CTest still green (14/14).
- [ ] `python tools/check` is green in the sandbox; any step that could not run is named in the PR.
- [ ] Fork check green on the PR (cleanroom, the fork's own Python tests, Cascade-3 CPU build + CTest).
- [ ] No release steps, no tags (no `v0.2.40-mbp.rtx.*` / `v0.2.40-wolf.*`).
- [ ] PR opened against kingdonb/Strata `main`, title starting `[Other]`. Never push or PR against upstream `Niko1221/Strata`.

## Out of Scope

- Cutting `v0.2.40-mbp.rtx.1` / `v0.2.40-wolf.1` (follow-up, after live-verify per the Wolf cadence policy).
- The Cascade-3 out-of-memory ticket (`spt_01mahrfc5phcmmd304wqadpwxv`) and any cross-engine fix implementation — the sync only records candidate fixes as follow-up tickets.
- The Project Maya licence decision (flagged to the owner, session log 2026-12-23 — upstream's files arrive as-is).
- Any Metal build (`engine/metal/` needs macOS; the reviewer builds it).

## Open Questions

- **Tag push**: FORK.md says "push the upstream tags the fork merged … to the fork" (list ends at v0.2.37; v0.2.38 appears never to have been pushed). This task says "no release steps, no tags" — does that also forbid pushing the upstream `v0.2.39`/`v0.2.40` tag refs to the fork's remote (a mirror action, not a release)? (Assumed: skip both, leave the FORK.md list line updated.)
- **Cascade-3 version string**: at the v0.2.38 sync the owner chose to bump `strata-cascade3 --version` to `0.1.90.1` when upstream hit 0.1.90. Upstream engine is now 0.1.91/0.1.92 — bump `strata-cascade3` to `0.1.92.1` in this sync (assumed: yes, same precedent) or leave at 0.1.90.1?
