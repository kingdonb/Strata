# Requirements: Pick Low-Hanging Fruit in the Strata Fork Post-Sync

## Background

The fork (kingdonb/Strata) is synced on upstream v0.2.15 (merged 2026-11-17,
PR #37) and has published releases `v0.2.15-mbp.rtx.1` and `.2`. The owner
asked for a review of unimplemented low-hanging fruit **and** wants the
codeable fruit picked in this task's implementation phase.

The review findings (versions, triage, sources) live in `design.md`.
This phase implements the fruit that can be done from this checkout.

## User stories

1. As a fork user running the app from a source checkout, I want Qwen3.6 sizes
   shown with friendly labels on the Models screen, so they read like the
   Flash-Next sizes do.
2. As the fork owner on the Mac, I want the plan and the start message to say
   what actually drafts for a model whose list entry has no draft layer, so
   the drafting line never claims MTP while nothing drafts.
3. As the fork owner, I want the same-base update path decided and written
   into `docs/FORK.md`, so the next release on an existing upstream base
   follows a recorded convention instead of improvising.

## Out of scope (owner-scheduled, not this task)

- Running the Qwen3.6 Metal gates, the end-to-end `--family qwen36` setup, and
  building the fork's Metal engine package — these need the owner's Mac in an
  approved window. They stay follow-up tasks; this task only keeps them listed.
- Windows Terminal in fork releases; the desktop app in fork releases
  (deferred, needs owner decisions on demand and keys).

## Acceptance criteria

- [ ] `nativeVersionLabel` returns a friendly label for Qwen3.6 sizes without
      adding any Qwen3.6 size under its bare name to the existing label map
      (FORK.md "Names the two sides share" constraint).
- [ ] The app's typecheck and tests pass (`npm test` in `apps/host`).
- [ ] The Mac drafter message: the plan line and the start report are verified
      against the no-draft-layer case; any gap found is fixed with a test.
- [ ] `docs/FORK.md` records the same-base update decision.
- [ ] Nothing on the default path changes byte for byte except the intended
      fixes; existing suites (`python -m pytest tests/terminal`) still pass.
- [ ] Each fruit lands as its own commit, with a line in the pull request.

## Open Questions

- Same-base update path: keep today's convention (re-run the installer; both
  release notes already say so) and just document it, or adopt a bumped fork
  Control digit (e.g. 0.1.61.1) so `strata update` accepts same-base
  releases? Default if unanswered: document the installer-rerun convention.
- Should the Mac-message verification include an on-Mac run in an owner
  window later, or is a passing test suite here sufficient evidence?
