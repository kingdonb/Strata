# Requirements: Bound the Session #4 Decode-Rate Delta from the Archived M2 Evidence

## Background

M2 validation session #4 (2026-10-25, `docs/m2-sessions/2026-10-25-session-4/` on main) recorded
decode 9.8 tok/s on the 4,201-token H1 bench, while earlier records show 12.6 tok/s sustained
(13.3 peak) for session #3's S6 app gate and 12.2–16.3 tok/s client-side for an earlier lever-on
live session "including at depth". The H1 gate (zero loan/refill aborts) is rate-independent, so
this is not a regression claim — but the delta is unexplained and should be bounded before it is
misread later.

This card is **analysis-only**: sandbox-only, in-repo evidence, zero M2 time, zero Metal coupling.
No code changes, no M2 steps, no fixes. The deliverable is a bounded variable analysis written into
the ticket record (this card's docs), with every confounder labeled `verified (in-archive)` or
`unverifiable-from-archives`, plus the list of what the NEXT sitting's S0 must capture to close the
question. No cause is claimed anywhere in the record.

## User story

As the owner or the next agent reading the M2 archive, I want the 9.8-vs-12.6–13.3 delta bounded
against what the archives actually record, so the 9.8 number is read in its own context (gate band,
seat, configuration, machine state) instead of being compared raw against numbers from different
seats, configurations, and builds — and so the next sitting's S0 captures exactly the missing
variables.

## Acceptance criteria

- [ ] The per-session variable inventory exists (design.md §3): what each sitting's archive records
      for engine build, prompt/decode configuration, env, thermal, memory/swap, and timestamps —
      each item cited to its artifact, each gap named.
- [ ] The four asked questions each carry a verdict labeled `verified (in-archive)` or
      `unverifiable-from-archives` (design.md §4–§6): swap/settling during the bench, configuration
      comparison across sittings, thermal pattern.
- [ ] The bounded explanation names every confounder explicitly with its label (design.md §7);
      nothing is claimed beyond the artifacts; no cause is attributed.
- [ ] The next sitting's capture list exists (design.md §8): what S0 (and S2/S5) must record to
      close the open axes.
- [ ] Record-fidelity discrepancies found while reading the archive are listed (design.md §9) so
      the next RESULTS fill does not repeat them.
- [ ] No file in the Strata repo is modified; no M2 step is planned or run.

## Out of scope

- Any change to `src/`, `metal/`, `serve/`, runbooks, or the session archive in the Strata repo.
- Any M2 sitting, benchmark, or measurement.
- Attributing a cause to the delta.

## Open Questions — answered at design review (2026-10-25)

The four questions below were asked at spec-writing time; the reviewer's rulings are recorded
against each. No further input is needed for this card.

1. **Swap-before.** The runbook's S0 asks for `sysctl vm.swapusage`, but the archived RESULTS S0
   row does not carry it. Does the owner's S0 paste in the task chat still exist? Pasting that one
   line into this record would give the 22.4 GB reclaim figure its baseline and partially date the
   machine's settling.
   **Ruling: non-blocking** — if the sitting's S0 paste exists in the task chat, attach it; else
   leave labeled unverifiable (as `design.md` §4 does).
2. **Session #3's raw engine log.** It is owner-side, awaiting archive (per
   `docs/m2-sessions/README.md`). Can it be backfilled? It would pin S6's decode position and the
   adopted config's env — the single largest close for the position/lever axes.
   **Ruling: recommended when the operator is back** — owner-side file; a follow-up, not this card.
3. **The S3 temperature min–max.** RESULTS.md records 44.4–52.0 °C; the archived telemetry samples
   span 48.5–50.0 °C. Did a second capture exist (screenshots in the task chat)? If not, the
   RESULTS row should be corrected to the archived range at the next touch of that file.
   **Ruling: agreed — correct at the next touch of that file, NOT in this ticket** (the
   out-of-scope rule holds).
4. **Where the record lives.** Default per the ticket: findings stay in this card's docs. If the
   owner wants them beside the session archive too, a docs-only `ANALYSIS.md` could be added under
   `docs/m2-sessions/2026-10-25-session-4/` in a separate, explicitly docs-only change.
   **Ruling: a separate docs-only `ANALYSIS.md` beside the session archive is recommended as a
   follow-up AFTER this card completes** — owner-visible, no urgency, not in this ticket.
