# Requirements: Update Stale Wolf Tests for the Cascade-3 Family

## Background

The v0.2.37 fork sync added the third model family (Nemotron-Labs-Cascade-3) to the Wolf train: `tools/fork/trains/wolf.policy.json` and `wolf.json` now list 3 families (`inkling-2-mini`, `nemochonk`, `cascade-3`), the runtime messages name 3 models, and `.github/workflows/fork-wolf-release.yml` gained a `cascade3` build job. The three Wolf test files still assert the pre-Cascade-3 two-family world, so they fail on the merged tree:

- `terminal/tests/terminal/test_fork_train_policy.py` — 9 failures
- `terminal/tests/terminal/test_fork_wolf_release.py` — 27 failures
- `terminal/tests/terminal/test_fork_wolf_e2e.py` — 4 failures

All failures have the same root causes: stale 2-family expectations, expected message strings that were partially updated (missing comma after "(Thinking Machines)"), and test fixtures that do not produce the cascade3 pieces the workflow now produces. This is a test-only fix; runtime behavior must not change.

## User Stories

1. **As a fork maintainer syncing upstream**, I want the three Wolf test files to pass 100% so the release "Checks" gate is green again on every Wolf PR.
2. **As a maintainer reviewing the fix**, I want the tests to keep pinning real behavior exactly (exact family lists, exact message wording, exact release file sets) so the suite stays a real gate, not a rubber stamp.
3. **As a release engineer**, I want the test fixtures to mirror what the publish job actually builds (the cascade3 engine tarball on the release, the cascade3 shape entry in the carry folder) so the e2e and PublishSteps suites prove what ships.

## Acceptance Criteria

1. `python -m pytest terminal/tests/terminal/test_fork_train_policy.py -q` → 0 failures.
2. `python -m pytest terminal/tests/terminal/test_fork_wolf_release.py -q` → 0 failures.
3. `python -m pytest terminal/tests/terminal/test_fork_wolf_e2e.py -q` → 0 failures.
4. The diff touches only the three test files (plus nothing under `tools/`, `terminal/`, `include/`, `src/`, `.github/`).
5. The tests assert the 3-family policy explicitly wherever they assert the family list: `INKLING`, `NEMOCHONK`, `CASCADE-3` (order per each assertion's own convention — policy order for `tp.families()`, sorted for the baked-catalog child output).
6. Expected message strings match the runtime word for word, including the comma after "(Thinking Machines)" (see `offer_words()` in `terminal/strata_control/train_policy.py`).
7. Test names no longer claim a wrong count (e.g. `test_3_the_catalog_lists_exactly_the_two_families` renamed to say three families).
8. Platform-dependent tests that cannot run here (the darwin-only setup test using `NAME_THE_MODEL`) still get the corrected constant — the stale 2-family wording is gone from all three files.
9. The PR targets the kingdonb/Strata fork (never upstream Niko1221/Strata) and its title starts with `[Other]`.
10. No assertion is weakened to make a test pass: each updated expectation mirrors what the runtime/workflow actually produces (verified by running).

## Open Questions

- None blocking. One scope note: the release-file failures include a handful of assertions about the self-hosted Mac runner option (`vars.WOLF_MAC_RUNNER == 'self'`, `astral-sh/setup-uv`, PR #127) that are stale for the same "tree moved, tests did not" reason but are not Cascade-3-specific. They are included, because the goal is 0 failures on `test_fork_wolf_release.py`; flag it at review if they should be split into a separate PR instead.
