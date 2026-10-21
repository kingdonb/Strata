# Implementation Tasks: Keep the Common Prefix on Divergence

Dev-first: sandbox work first, the Metal compile and runtime gates are interactive M2 steps (bundled validation
session, runbook spt_01m5bgj85gewt1qgve81w25r8z). When a step below needs a Metal compile or a Mac runtime run,
say so plainly in the ticket chat and stop.

## Sandbox (internal)

- [x] Add `metal/src/engine/q36_prefix_plan.hpp` — std-only, no Metal includes: `match_len`, `PrefixCheckpoint`,
      `PrefixPlan`/`plan_prefix`, and the chain helpers (`push_checkpoint` with cap-2 + same-pos replace and the
      caller-opaque `slot` tag, `drop_deeper_than`), per design.md's decision order.
- [x] Add `metal/tests/prefix_plan_test.cpp` (std-only `main()`, plain `g++ -std=c++20` buildable here) covering:
      extension; fresh request; divergence exactly at the checkpoint index; divergence deeper in the generated
      region (re-evaluates the shared part); divergence before every checkpoint (reset); ids shorter than a
      checkpoint; exact re-send (empty tail); cap enforcement drops the oldest (slot recycled); same-position
      replace; post-restore pruning of deeper checkpoints; reset clears the chain; the token-prefix guard
      rejecting a mismatched checkpoint; an unfilled (empty-token) chain entry never selected.
- [x] Run the unit test in the sandbox until green; record the command and result in the ticket chat.
      Command: `cd metal/tests && g++ -std=c++20 -Wall -Wextra prefix_plan_test.cpp -o /tmp/prefix_plan_test &&
      /tmp/prefix_plan_test` → all green, 23 checks. First run caught a real header bug (the extension
      early-return left `eval_start` at 0 instead of `reuse`) — fixed, re-run green. (Strata `b70cf58b`.)
- [x] Wire the serve loop in `metal/src/engine/q36_metal.cpp`: chain + lazy checkpoint buffers (S/conv per
      non-QSA layer, logits, hlast when MTP; stderr line with the bytes on first alloc); `plan_prefix` at
      request start; full-reset branch unchanged; restore branch (after `fill_scratch`: memcpy S/conv/logits/
      hlast, `s.pos = eval_start`, prune deeper checkpoints, one stderr log line); prompt-eval loops and
      `pp_line` keyed off `eval_start`; checkpoint push at prompt end after the `hlast` copy (skipped when the
      request read nothing — the empty-tail hlast guard); `STRATA_Q36M_PREFIX_RESET=1` env override forcing the
      old behavior; DONE f[8]/f[14] report `eval_start` / `ids.size() - eval_start`. (Strata `1a2ad16e`.)
- [x] Self-review the integration against design.md (extension and ladder paths byte-untouched; no `.metal`
      changes; no CUDA/sampling changes). Then stop and post in the ticket chat: the next step is the Metal
      compile — sandbox work is done. (2026-10-20: `git diff --stat` = only `metal/src/engine/q36_metal.cpp`,
      101+/12-; the ladder's requests diverge at token ~3 < every checkpoint position, so they take the
      untouched reset path; the restore's completeness is anchored on the MTP verify window's own checkpoint
      set — S/conv/pos/hlast — which is the codebase's own definition of the state needed to evaluate at an
      arbitrary point; the attention kernels' `[0, pos)` read bound is proven by today's green ladder, where
      stale-beyond-pos KV is zeroed and any beyond-pos read would have corrupted it.)

## Interactive M2 (with the user, bundled validation session)

Status 2026-10-20: **M2 complete, all gates green** (run by Gemini-3.8-Flash on the M2, host 24 GB, the model
from §5, `--ctx 4096`; build `ac5e0169`, `strata 0.1.45.3-metal`). Results:

- [x] Build on the Mac — clean; binary at `ac5e0169`.
- [x] Ladder parity twice: `identical: 10 of 10` (`q36_cmp_gate.py`, both runs 128-token greedy). The ladder
      exercises only the untouched reset path, as designed. **Checkpoint footprint measured: 66.9 MB per slot**
      (S+conv+logits; +hlast under MTP — the same 66.9 rounded).
- [x] Run the measurement on the Mac; AC 1–5 all pass:
      - extension delta-only: R2 reused **111 of 123**, read 12 (plain and MTP and A/B alike);
      - restore: R3 reused **63 (= |P|)**, read **36 of 99**, tokens **bit-identical to a fresh full read**
        (the log line: `divergence at 87 of 124 live tokens: resume from the checkpoint at 63`);
      - re-roll: R4 reused 63, read **0**, tokens reproduce R1's;
      - fallback: R5 reused 0 (full reset, unchanged);
      - the A/B (`STRATA_Q36M_PREFIX_RESET=1`): R3/R4/R5 read fully again, and the A/B's R3 tokens equal the
        fresh R3 — reset and restore agree on the outputs. (The A/B config's `R3_restored_at_prompt_end` /
        `R4_reroll_free` FAIL lines in the M2 printout were a tool artifact — those checks assert the restore
        behavior the flag disables; fixed in the tool same day: they now run only on the restore configs, and
        `R4_reproduces_R1` runs everywhere.)
      - **The phantom stop token's count signature is confirmed**: R2's `reused` = |P|+|G1| = 111 counts the
        unconsumed final token (the state's real end is 110) — the follow-up ticket's evidence, recorded.
- [x] R3m (review addition): the MTP config (`--mtp 2 --draft-vocab 8192`) — kept tokens bit-identical to the
      fresh full evaluation; the stale draft cache beyond the restore point did not change the kept text.
      Harness finding folded back: the fresh-process check must run sequentially (two 35B processes in unified
      memory swap-thrash) — `eng.close()` before `eng2` + a `.fresh` log suffix, matching the fork's `b33eb9d5`.
      Artifacts preserved at `/tmp/q36-t8r1-*` on the M2.

## After M2 is green (back to sandbox, then PR)

- [x] Address anything the M2 run shook out (state/restore bugs go back through the unit tests first).
      Nothing shook out of the engine — the only M2 findings were harness-side (sequential fresh process,
      A/B check gating), both folded into `q36_prefix_reuse.py` (`5a2ca2c3`), unit tests re-run green.
- [x] Update `docs/QWEN36_METAL.md` §2.2: the prompt-end checkpoint chain (depth 2), restore conditions and
      full-reset fallback, `reused`/`prompt_read` reporting the restore point, the measured counts from the
      M2 record (no benchmark claim). (`5a2ca2c3`.)
- [x] Promote to a pull request (`[Engine]` title per CONTRIBUTING.md): problem and result first, then
      approach, then validation (passed / failed / not run, kept apart), then limits; the phantom stop token is
      a separate ticket — the A/B reuse run's extension row documents its count signature as that ticket's
      evidence. Proposed 2026-10-20 (`prp_01m5faksse1ykeecspkbqsmyjv`); **PR #15 opened** —
      https://github.com/kingdonb/Strata/pull/15 (`[Engine] keep the conversation prefix on divergence in the
      Metal q36 serve loop`, `feature/000688-keep-the-common-prefix` → `main`, origin/main merged at
      `1e0bf97c`, branch mergeable). Waiting on the owner's merge; the task stays open until it merges.

## Resolved decisions (review, 2026-10-20)

- Phantom stop token: separate ticket; this diff stays on the restore path.
- Chain depth 2 confirmed. `STRATA_Q36M_PREFIX_RESET=1` confirmed. MTP-on restore scenario (R3m) added to the
  M2 run list.
