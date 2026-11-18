# Requirements: Post-Sync Low-Hanging Fruit Review for the Strata Fork

## Background

Upstream (Niko1221/Strata) released v0.2.15 on 2026-11-16; the fork merged it on
2026-11-17 and has since published fork releases `v0.2.15-mbp.rtx.1` (11-17) and
`v0.2.15-mbp.rtx.2` (11-18). Both release notes say what is **not** in the fork
yet: a Metal engine for the Mac, the desktop app, a Windows Terminal.

The owner asked for a review of the fork after the sync and a list of
unimplemented items that look like low-hanging fruit.

## User story

As the fork owner, I want a short, evidence-backed list of unimplemented
low-hanging fruit in kingdonb/Strata, so that I can pick follow-up tasks
without re-discovering the fork's state.

## Deliverable

A review (this spec) that:

1. States the fork's current position versus upstream (versions, what was synced).
2. Lists every open, unimplemented item with its source of truth
   (`docs/FORK.md`, release notes, upstream 0.2.15 known problems).
3. Triages each item: fruit (do next) / bigger (deferred) / decided-against.

## Acceptance criteria

- [ ] Every listed item cites where it is documented in the repo.
- [ ] Items are ordered by effort-to-value, with the constraint that Mac
      work needs an owner-approved window (overnight as a rule).
- [ ] No item is claimed implemented unless verified in the tree or in a
      published release.
- [ ] `tasks.md` is a checklist the owner can turn into follow-up spec tasks.

## Open Questions

- Should the Windows Terminal join the fork release build workflow now, or
  stay deferred until the desktop app is also released? (It is the only
  item on the "not in this release" list with no clear priority on record.)
- Is the upstream Mac "Drafting: MTP while nothing drafts" bug worth fixing
  early in the fork (per the 2026-11-14 owner policy: fix here, note in
  FORK.md, do not report upstream), or left for upstream's next release?
