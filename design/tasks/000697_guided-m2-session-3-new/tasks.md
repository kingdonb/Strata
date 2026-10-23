# Implementation Tasks: Guided M2 Session #3 — New UI Walkthrough + End-User Engine Checks

- [~] Verify the runbook draft against the current `main` checkout (knob names, UI paths, the S5 adoption
      fork) and write `docs/M2_UI_SESSION_3_RUNBOOK.md` into the Strata repo on a docs branch
      (`feature/000697-guided-m2-session-3`), PR titled `[Docs] …`.
- [ ] Sandbox rehearsal, host side: `npm ci`, `npm run build`, `npm run check`, `npm test` in `apps/host`
      (record the test counts), plus a `preview:ui` walkthrough of the S4 tour path with screenshots saved
      to this task's `screenshots/`; reconcile any drift between the draft and the real UI strings.
- [ ] Settle the open questions with the owner before the sitting (model adoption path, Node on the M2,
      session window, gemini/agy's role, the fixed prompts) and put the answers into the runbook.
- [ ] Run the live guided session on the M2 per the runbook (Gates 1–3 + the S9 feel block), the owner's
      hands, the agent interpreting in the task chat; record every result as it lands (results table +
      saved diagnostics + screenshots).
- [ ] Write and push `docs/M2_UI_SESSION_3_RESULTS.md` (gates' outcomes, per-lever verdicts with glance
      numbers, UI notes, findings, the parked wishes) in the second `[Docs]` PR, naming the saved
      diagnostics/screenshots as evidence.
- [ ] Cross-link the results record from `docs/QWEN36_METAL_ROADMAP.md` (one pointer line per named
      ticket) — only if the owner approves it in review.
- [ ] Out-of-scope check on everything written: no benchmark claims, no scoreboard edits, no default flips,
      no code fixes; findings recorded as findings; the T6 fold A/B untouched (session #2's tenant).
