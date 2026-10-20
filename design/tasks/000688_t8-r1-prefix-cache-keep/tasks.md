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

Status 2026-10-20: the handoff prompt (build + Gate 1 ladder ×2 + Gate 2 `q36_prefix_reuse.py --mtp` + report
format) was delivered to Gemini via the owner; awaiting the results back in the ticket chat. Sandbox work is
done — nothing left to do here until the paste arrives.

- [ ] Build on the Mac (`cmake -S metal -B build-metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=...
      -DSTRATA_GGML_DIR=... && ninja -C build-metal`) and fix any compile fallout from the integration.
- [ ] Ladder parity twice: `q36_solo_gate.py` × 2 + `q36_cmp_gate.py` → 10/10 token-identical (AC 6); compare
      against a pre-change reference under `bench/results/` if one exists.
- [x] Add `tools/qwen35/q36_prefix_reuse.py` (rides `q36_harness.Eng`, greedy): R1 prompt → R2 strict extension
      → R3 divergence restore (+ fresh-process re-run of R3's ids for the bit-identical check) → R4 exact
      re-send (re-roll) → R5 early divergence (reset fallback); whole set repeated with
      `STRATA_Q36M_PREFIX_RESET=1` for the A/B; JSON + printed table. (Written and checked in the sandbox:
      `py_compile` clean, the DONE-field parser and the divergent-tail rotation unit-checked. Strata `feat`
      commit.)
- [ ] Run the measurement on the Mac; check AC 1–5; record the counts (reused/read per request, checkpoint
      bytes, parity verdicts) in the runbook card spt_01m5bgj85gewt1qgve81w25r8z — behavior measurement only.
- [ ] R3m (review addition): run the R3 divergence-restore scenario with `--mtp 2 --draft-vocab 8192` — kept
      tokens bit-identical to the fresh full evaluation; record that the stale draft cache did not change the
      kept text.

## After M2 is green (back to sandbox, then PR)

- [ ] Address anything the M2 run shook out (state/restore bugs go back through the unit tests first).
- [ ] Update `docs/QWEN36_METAL.md` §2.2: the prompt-end checkpoint chain (depth 2), restore conditions and
      full-reset fallback, `reused`/`prompt_read` reporting the restore point, the measured counts from the
      runbook record (no benchmark claim).
- [ ] Promote to a pull request (`[Engine]` title per CONTRIBUTING.md): problem and result first, then
      approach, then validation (passed / failed / not run, kept apart), then limits; the phantom stop token is
      a separate ticket — the A/B reuse run's extension row documents its count signature as that ticket's
      evidence.

## Resolved decisions (review, 2026-10-20)

- Phantom stop token: separate ticket; this diff stays on the restore path.
- Chain depth 2 confirmed. `STRATA_Q36M_PREFIX_RESET=1` confirmed. MTP-on restore scenario (R3m) added to the
  M2 run list.
