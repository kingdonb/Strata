# Implementation Tasks: Validation Session #2 Runbook (T6 Fold A/B + T8 Divergence Checks)

- [x] Traceability pass: re-check every runbook command against `docs/QWEN36_METAL.md` §5/§6/§8 and ticket
      000688's interactive-M2 list (no invented engine flags; numeric-arg cuts only where §6 blesses them —
      "cut --rounds or the size list for a first look"); fix any drift found. (No drift: `main` still at the
      PR #13 merge; the T8-r1 tool landed on its branch — `q36_prefix_reuse.py`, `ac5e0169` — and S5's paste
      is pre-filled from its recorded CLI.)
- [~] Deliver the runbook as this ticket's PR: the design doc is the runbook (card
      `spt_01m5bgj85gewt1qgve81w25r8z`, already cited by 000688); if the owner's review answer to Open
      Question 1 is yes, also add `docs/M2_VALIDATION_SESSION_RUNBOOK.md` to the Strata repo with the same
      content in the same PR. (Decision 1 = yes: the mirror is written and pushed to
      `feature/000690-validation-session-2`.)
- [x] Post a pointer to the finished runbook in the T8-r1 (000688) and T9-r1 (000685) ticket chats so their
      M2 steps resolve to the card they cite. (Runbook pointer sections appended to both cards.)
- [x] Final check of the results table's cell names against the review doc's §11 rows before the PR — the
      table may only name cells that exist there (filled vs fed labeled per row). (All six named cells
      verified verbatim in §11; the card's table gained the gate-2 row to match the mirror.)
- [x] Out-of-scope check on the finished text: no step flips a default, runs the ablation matrix or the 32k
      comparison, or runs anything on the M2; E2 appears only as an explicit exclusion. (Scan clean.)

## Pull request

- PR #14 **merged** (2026-10-20): `feature/000690-validation-session-2` → `main` —
  https://github.com/kingdonb/Strata/pull/14 (proposal `prp_01m5bpry8qcfrktr5m0jrp5h2g`, approved on the
  owner's delegation). The runbook is in-repo at `docs/M2_VALIDATION_SESSION_RUNBOOK.md`.
- Optional follow-up, not assumed: cross-link the runbook from `docs/QWEN36_METAL.md` §8 (the card cites
  §8; the reverse pointer would help the next session find it) — offered to the owner, not done unasked.
