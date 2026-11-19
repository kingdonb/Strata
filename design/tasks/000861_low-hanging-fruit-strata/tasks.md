# Implementation Tasks: Pick Low-Hanging Fruit in the Strata Fork Post-Sync

## Fruit A — Qwen3.6 friendly labels in the app

- [x] Read `app/host/src/lib/native-catalog.ts` and its callers/tests to see where labels resolve and what `sourceFamily` carries (0.2.16 moved `apps/` to `app/`)
- [x] Add a family-aware Qwen3.6 label layer (qwen36-keyed record; no Qwen3.6 size under a bare name in the existing map)
- [x] Update/extend the app tests for the new labels; run typecheck and `npm test` in `apps/host` (targeted tests + typecheck pass; full suite before the PR)
- [x] Commit (own commit) — `feat(app): label the Qwen3.6 sizes through their family`

## Fruit B — the Mac drafter message vs reality

- [~] Trace the start-report path (`strata_cli/launch/runner.py` `report_drafting`, `strata_control/drafting.py` `engine_info`) for a Mac model with no draft layer
- [ ] Write a test that exposes the gap (or confirm there is none); if a gap exists, fix it in the smallest place, keeping the closed reason set of `drafting.py:827` intact
- [ ] Run the drafting, feed-model and launch test modules; then `python -m pytest tests/terminal`
- [ ] Commit (own commit)

## Fruit C — same-base update path decision + docs

- [ ] Write the "Updating between releases on the same base" subsection into `docs/FORK.md` (installer-rerun convention, with the `strata update` refusal explained)
- [ ] Commit (own commit)

## Wrap-up

- [ ] Update `docs/FORK.md` open-work list to mark what this task settled
- [ ] Open the pull request with one line per fruit and the validation results (passed / failed / not run, kept apart)

## Owner-scheduled (not this task, listed for the record)

- [ ] Run the Qwen3.6 Metal gates on the merged engine on the Mac, in an owner window
- [ ] Run `./setup.sh --setup --family qwen36` end to end on the Mac
- [ ] Build the fork's `macos-arm64-metal` engine package and add it to the fork feed
