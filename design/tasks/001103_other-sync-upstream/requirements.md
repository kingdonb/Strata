# Requirements: Sync Upstream v0.2.38 and Allowlist Muse-Glimmer in Wolf Train

## Background

The kingdonb/Strata fork currently tracks upstream `Niko1221/Strata` tag `v0.2.37` (merged via PR #132). Upstream has released tag `v0.2.38` (commit `91eb3c22e`, engine 0.1.90, strata-glimmer 0.1.90). This task merges that tag into the fork's `main` while preserving all fork additions (Cascade-3 engine and release train, Wolf train, built-in Strata tools / MCP server, tool approval), and extends the Wolf release-train policy to offer Meta Muse-Glimmer 1.5 30B.

## User Stories

1. **As a Wolf Terminal user**, I want Meta Muse-Glimmer 1.5 30B offered, set up and served by the Wolf train, so I can run a Western-origin 30B MoE model on NVIDIA, AMD, Intel and Mac hardware.
2. **As a fork maintainer**, I want upstream v0.2.38 merged cleanly so the fork keeps parity with upstream's Terminal, engine, app and docs, and no fork addition (Cascade-3, Wolf, MCP, tool approval) regresses.
3. **As a fork user**, I want upstream's fixes: the single-pass `strata update` fix plus stale-server restart reminder, and the Qwen4 thinking-to-code (think-end fenced code block) fix.
4. **As a release operator**, I want the tree ready to cut `v0.2.38-mbp.rtx.1` and `v0.2.38-wolf.1`, with ELI5 release notes drafted covering Muse-Glimmer and Cascade-3's 45.92 tok/s.

## Acceptance Criteria

- [ ] A `Merge tag 'v0.2.38'` commit exists on `feature/001103-other-sync-upstream`; after resolution, `git diff v0.2.38 main` shows only fork-only additions (no lost upstream files, no lost fork files).
- [ ] Cascade-3 has zero regressions: `engine/src/cascade3/` standalone CMake + CTest passes (shared-header changes in `gguf_reader.hpp` / `model_family.hpp` compile into the Cascade-3 build).
- [ ] `python3 tools/check_no_ggml.py --sources` reports **0 problems** (upstream's new `engine/src/glimmer/` included).
- [ ] Wolf policy tests pass: `terminal/tests/terminal/test_fork_train_policy.py` and `terminal/tests/terminal/test_fork_wolf_release.py` updated and green (families `(inkling-2-mini, nemochonk, cascade-3, glimmer)`, shapes `["inkling2", "nemochonk", "cascade3", "glimmer"]`, mock carry feed counts glimmer entries).
- [ ] `python tools/fork/fork_release.py bake --train wolf` completes in a **throwaway git worktree** without stopping: every `terminal/data/` file ruled, all `package.replace` rows still match exactly once, channel/hook sites intact.
- [ ] `docs/WOLF.md` documents four families (adds Meta Muse-Glimmer 1.5 30B); `docs/FORK.md` notes that GitHub Releases serves assets flat (strip the `engine/` prefix from pack-engine URLs when assembling `strata-feed.json`).
- [ ] Fork doc version references updated to 0.2.38 / engine 0.1.90 (AGENTS.md, FORK.md).
- [ ] PR opened against kingdonb/Strata `main`, title starting `[Other]`. Never push or PR to upstream `Niko1221/Strata`.

## Out of Scope

- Actually tagging/cutting the two releases (release workflows run as a follow-up; this task only leaves the tree ready).
- Building a fork-owned `strata-glimmer` engine (Wolf carries upstream's engine packages, like inkling2/nemochonk).
- Changing `refuse_in_names` (see design.md — the runtime repos allowlist already permits Glimmer's companion files).

## Open Questions

- **Recommend order**: append `glimmer` after `cascade-3` in `wolf.policy.json` `recommend` (assumed default), or list it first as the newest family?
- **Release execution**: stop after the merge is "ready to cut", or also push the `v0.2.38-wolf.1` / `v0.2.38-mbp.rtx.1` tags within this task (assumed: stop; releases are a follow-up per the Wolf cadence policy)?
- **ELI5 note placement**: keep the drafted release notes in the PR description only (assumed), or also store them somewhere in the repo?
