# Implementation Tasks: Pick Low-Hanging Fruit in the Strata Fork Post-Sync

## Fruit A — Qwen3.6 friendly labels in the app

- [x] Read `app/host/src/lib/native-catalog.ts` and its callers/tests to see where labels resolve and what `sourceFamily` carries (0.2.16 moved `apps/` to `app/`)
- [x] Add a family-aware Qwen3.6 label layer (qwen36-keyed record; no Qwen3.6 size under a bare name in the existing map)
- [x] Update/extend the app tests for the new labels; run typecheck and `npm test` in `apps/host` (targeted tests + typecheck pass; full suite before the PR)
- [x] Commit (own commit) — `feat(app): label the Qwen3.6 sizes through their family`

## Fruit B — the Mac drafter message vs reality

- [x] Trace the start-report path (`terminal/strata_cli/launch/runner.py` `report_drafting`, `terminal/strata_control/drafting.py` `engine_info`) for a Mac model with no draft layer
- [x] Write a test that exposes the gap (or confirm there is none) — **no gap remains**: the fork fixed the plan line (35b776c34, G14) and the start (519c7e8c0) for `drafter: none` feed models; `mac_fit.engine_args` honours `no_mtp`; the start safety net is 4d3e390b2; Qwen3.6's MTP layer is inside its GGUF (it always drafts), so the feed model is the only no-draft-layer Mac case. Upstream 0.2.16 did not touch this.
- [x] Run the drafting, feed-model and launch test modules — 121 + 93 passed in the current tree
- [x] Commit (own commit) — none needed; verification recorded here

## Fruit C — same-base update path decision + docs

- [x] Write the same-base update convention into `docs/FORK.md` (the v0.2.15-mbp.rtx.2 release notes already practised it: installer rerun, or `strata update --force`)
- [x] Commit (own commit) — `docs(fork): record the same-base update convention and the settled app labels`

## Wrap-up

- [x] Update `docs/FORK.md` open-work list to mark what this task settled (Qwen3.6 names in the app)
- [x] Run the full validation (`npm test` in `app/host` — 2,041 passed/0 failed; `python -m pytest terminal/tests/terminal` — 3,512 passed/0 failed), merge origin/main (already an ancestor), push `feature/000861-pick-low-hanging-fruit`, propose the pull request
- [x] PR #40 merged into main (https://github.com/kingdonb/Strata/pull/40); the FORK.md changes and the Qwen3.6 labels are on main, and the next fork release carries them

## Owner-scheduled (not this task, listed for the record)

- [ ] Run the Qwen3.6 Metal gates on the merged engine on the Mac, in an owner window
- [ ] Run `./setup.sh --setup --family qwen36` end to end on the Mac
- [ ] Build the fork's `macos-arm64-metal` engine package and add it to the fork feed
