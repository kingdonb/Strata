# Requirements: Validation Session #2 Runbook (T6 Fold A/B + T8 Divergence Checks)

## Background

The working agreement (2026-10-20 rev. 2) batches the pending M2 validations into occasional single short
sessions instead of ad-hoc runs. Validation session #1 already happened inside T9-r1's dev loop — its
before/after is measured and merged (PR #13, `dispatches 11,210 → 1,610`, `TTFT 80.4 → 79.4 s`). Session #2's
queued tenants (review doc `docs/QWEN36_METAL_REVIEW.md` §7, §11):

1. **T6's GQA-fold A/B** — the deep-decode lever's flip decision, the session's headline: decode tok/s at
   pos ≈4,100 and the 4,098-token read at `--ctx 16384`, fold off vs on (`docs/QWEN36_METAL.md` §8's gate-4
   commands).
2. **T9-r1's before/after** — DONE. Nothing re-runs; cited so the scoreboard's filled cells are named.
3. **T8-r1's divergence-prefix checks** — only if its candidate (`feature/000688-keep-the-common-prefix`) has
   landed by session time: the same-prefix reuse run plus the divergence-retention behavior, exactly as
   ticket 000688's interactive-M2 list specifies (ladder ×2 + `q36_prefix_reuse.py`).
4. **Optional: T10-r0's rows-per-expert histogram ride-along** — if its sim work has landed; minutes, same
   sitting.

This ticket is sandbox/docs only: it writes the runbook so that when the owner books the sitting, every step
is one paste with a stated expected output and abort point. Nothing here runs on the M2, and no benchmark
claim is made — the runbook makes the session's own measurements turnkey.

## User stories

1. **The owner, booking the session:** I open one doc, paste commands top to bottom, and at every step I know
   what output to expect, what result means "stop and reassess" vs "continue", and how much clock the step
   should take — without reading any other ticket.
2. **The scoreboard (review §11):** when the session ends, each measured number has a named destination cell —
   the numbers land in the scoreboard's cells, not in prose.
3. **T8-r1's implementer (ticket 000688):** my M2 step list is already written; the runbook bundles it
   verbatim (ladder ×2 + cmp → 10/10; the reuse scenario set R1–R5 + R3m + the `STRATA_Q36M_PREFIX_RESET=1`
   A/B) and skips it cleanly if my candidate has not landed.
4. **The working agreement:** the session's promise is minutes-scale hands-on contact, not hours; the runbook
   carries a per-step time budget, a running overrun check, and a hard stop with a defined drop order.

## Acceptance criteria

1. **Every command is traceable** to `docs/QWEN36_METAL.md` §5 (build + model path), §6 (ladder, bench tool,
   memory gate), §8 (the T6 gate commands), or ticket 000688's M2 list — no invented engine flags. The only
   allowed numeric-argument cuts (`--sizes`, `--rounds`) are ones §6 itself blesses ("cut --rounds or the size
   list for a first look"), and the runbook labels the fidelity used.
2. **Preconditions block** records the §3 confound lesson's fields: date, temperature in both states (before
   cool / after hot), Chrome closed, swap before and after, build hash(es) per engine (git SHA + the
   `build-metal/strata` binary provenance), model file path + quant, and each arm's timing.
3. **Every step** states: the exact one-paste command, the expected output (quoting the recorded line
   formats), and an abort criterion (what result means stop-and-reassess vs continue).
4. **Results table template** wired to review §11: each step names the scoreboard cell(s) it fills or feeds;
   T9-r1's already-filled cell is cited (PR #13), not re-run; cells the session only feeds (headline
   11.3k-depth row, Benchmark Day items) are labeled as fed, not filled.
5. **Session length estimate** per step from the recorded measured bases (§6's TTFT table, ~8 tok/s decode at
   ~4.1k), a hard stop time, and a mid-session overrun check with a defined drop order.
6. **E1 only** rides the session (owner-side screenshot of the Unsloth model-load log, review §8 E1 → §11's
   "MTP in the benchmark session" cell). E2 (the clean 32k rerun) is explicitly NOT this session — Benchmark
   Day content; the runbook says so.
7. **Out of scope respected:** the runbook contains no step that flips a default, runs the ablation matrix,
   or runs the 32k comparison; this ticket runs nothing on the M2.

## Explicitly out of scope

- Running any of it (that is the scheduled session itself, with the owner).
- The ablation matrix and the controlled 32k comparison (Benchmark Day, review §7 blocks 4 and 6).
- Any default flip (the fold stays opt-in; the A/B only decides whether a flip is scheduled).
- Fixing the phantom stop token (ticket 000688's separate follow-up) or any engine change.

## Open Questions

1. **Home for the runbook:** the design doc (this spec — the request allows "a doc in the repo or a Helix
   spec doc") is the primary deliverable. Should the implementation PR also mirror it into the Strata repo
   (e.g. `docs/M2_VALIDATION_SESSION_RUNBOOK.md`, next to the doc it quotes) so future sessions keep it
   in-repo?
2. **Gate-2 parity step (S5) is conditional** on the A/B landing in flip territory (≥1.5×) — make it
   unconditional (~+10 min) so the M2 gate record is complete even when the verdict is "no flip"?
3. **Hard stop = start + 90 min** (hands-on ≈15 min total, the rest is watching): does that match what the
   agreement promised the owner, or should the sitting be capped shorter (a ~45-min short form is in the
   runbook)?
4. **T8-r1's tool CLI is not written yet** (`q36_prefix_reuse.py` is 000688 AC 8): if T8-r1 lands after the
   runbook PR but before the session, S4's one paste gets filled from the tool's `--help` at session time —
   acceptable, or should S4 stay blocked until the tool is merged and its flags recorded?
