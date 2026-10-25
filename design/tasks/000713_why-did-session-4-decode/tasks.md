# Implementation Tasks: Bound the Session #4 Decode-Rate Delta from the Archived M2 Evidence

This is an **analysis-only card**: the deliverable is the bounded variable analysis in `design.md`.
There is no code change, no M2 step, and nothing to build in an implementation phase — the analysis
was performed in the planning phase per the ticket's instruction, and the findings above are the
deliverable.

## Completed (the analysis itself)

- [x] Inventory what the session archives record per sitting — build, config, env, thermal,
      memory/swap, timestamps, step timers — with every gap named (`design.md` §3)
- [x] Q2 verdict: swap/settling during the bench not determinable from the archives; the one
      in-archive bound (decode wall ≈ GPU step + ≈1 ms) recorded (`design.md` §4)
- [x] Q3 verdict: decode configuration NOT the same across sittings — three verified deltas
      (MTP, levers/env, seat/position) plus the build/base delta (`design.md` §5)
- [x] Q4 verdict: no throttle-correlated pattern in the archived lines; bench window unsampled;
      no clock/power samples anywhere (`design.md` §6)
- [x] The bounded confounder table, every entry labeled `verified (in-archive)` or
      `unverifiable-from-archives`; no cause attributed (`design.md` §7)
- [x] The next sitting's S0/S2/S5 capture list that closes the open axes (`design.md` §8)
- [x] Record-fidelity discrepancies in the archive listed for the next RESULTS fill (`design.md` §9)
- [x] Reviewer rulings incorporated into the record — four open questions answered, none of them
      adding in-ticket work (no RESULTS.md edit, no ANALYSIS.md now, no Strata-repo change;
      `design.md` §11, `requirements.md` Open Questions)

## Not this ticket

The items below belong to a **future M2 sitting's runbook** (zero M2 time is spent on this card);
they are recorded in `design.md` §8 and listed here only so they are not lost:

- S0: swap/memory-pressure baseline, one-shot root powermetrics, engine version + binary identity,
  lever-env and model-file identity pastes.
- S2: full (untrimmed) bench engine log; machine-state paste immediately before/after; optional
  one-round `--mtp 2 --draft-vocab 8192` contrast arm.
- S5: copy the engine log the launch actually used (the launch config's `"log"` path); record
  swap-before in the S0 row.

Backfilling session #3's owner-side engine log is an owner decision (see `requirements.md`
Open Questions 2).
