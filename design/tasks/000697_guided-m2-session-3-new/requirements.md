# Requirements: Guided M2 Session #3 — New UI Walkthrough + End-User Engine Checks

## Background

Fork `main` is `3f9900c1` (0.2.0 base + our work). Merged engine work, none of it end-user-tested:

- **PR #10** — FP16 KV cache (`--kv-f16`, `docs/QWEN36_METAL.md` §9)
- **PR #11** — associative scan + matrix-unit GEMMs (`STRATA_Q36M_GDN_WY=1`, `STRATA_Q36M_DENSE_MMA=1`, §10)
- **PR #13** — T9-r1 multi-row split-K attention (`STRATA_Q36M_ATTN_ROWS`) + the dispatch counter (`STRATA_Q36M_DISPATCH_LOG`, §6)
- **PR #15** — T8-r1 divergence prefix cache (the serve loop restores the prompt-end checkpoint; `STRATA_Q36M_PREFIX_RESET=1` is the A/B, §2.2)

The **app UI that shipped with the 0.2.0 base** (`apps/host`) has never been smoke-tested by us.

The deliverable is the **guided session and its recorded results — not a benchmark**. The session runs on
the owner's M2: the agent guides step by step through the task chat, the owner's hands are on the machine,
and gemini/agy may observe or participate at the owner's discretion.

Feature check gates (informal, no benchmarking):

1. App builds and launches; the new UI loads a model and completes a conversation.
2. T9-r1: the dispatch-counter log produces plausible output during a chunk prefill.
3. T8-r1: a stop/resume exercises the divergence-prefix path — no hang, no garbage output.
4. Incremental feel: the same 2–3 fixed prompts, a before/after glance at speed and quality per lever —
   "does it look better or worse" is the question. Nothing more granular.

## User stories

1. **The owner, in the live session:** I follow one runbook top to bottom with the agent interpreting each
   result in the task chat; at every step I know what to click or paste, what output to expect, what means
   "note it and move on" vs "stop this step", and how much clock the step should take — without reading any
   other ticket.
2. **The owner, first contact with the 0.2.0 UI:** I walk the screens once with the agent narrating —
   onboarding, Models, Chat, Monitor, Settings — and my impressions (what works, what feels off, what is
   missing on a Mac) land in the results record, not in my memory.
3. **The roadmap (the next ticket):** after the session, one results record holds what worked, what felt
   better/worse, the informal per-lever verdicts and glance numbers, regressions, UI notes, and the wishes
   for bigger measurements — each named as evidence, never as a benchmark claim.
4. **gemini/agy, observing:** I can follow the same runbook read-only; the session's protocol does not
   depend on which agents are present.
5. **The working agreement:** the session has a per-step time budget, a running overrun check, a hard stop,
   and a defined drop order that always keeps the three feature gates.

## Acceptance criteria

1. **Runbook first, turnkey.** A runbook doc (`docs/M2_UI_SESSION_3_RUNBOOK.md`) with: preconditions, one
   paste or one click-path per step, expected outcome per step, and a failure→note→continue rule. Every
   engine flag/env var is traceable to `docs/QWEN36_METAL.md` (§2.2, §6, §9, §10) — no invented flags; every
   UI path is verified against the app source (or the sandbox preview) before it is written down.
2. **The four gates are explicit runbook steps** with pass/fail/blocked outcomes and the exact evidence line
   to capture (the load log's `--kv-f16` memory line; the `q36 dispatches: …` stderr line; the engine log's
   `… reused + … read` line and Monitor's Conversation cache; the Monitor glance numbers).
3. **The live session happens with the owner** on the M2, guided through the task chat; the runbook is the
   shared script; the agent records results as they land.
4. **A results record** (`docs/M2_UI_SESSION_3_RESULTS.md` plus the filled runbook table): gates'
   pass/fail/blocked, per-lever feel verdicts (better / same / worse / can't tell) with the glance numbers,
   UI walkthrough notes, regressions and surprises as findings, and the parked "wishes" for bigger
   measurements. Informal timings (stopwatch-grade) are wanted; publishable numbers are not produced.
5. **Machine-state discipline** carried over from session #2: date, git SHA + dirty count, Chrome closed,
   swap before/after, temperature before/after, the engine binary and model file provenance — recorded in
   both states so no glance number is ever mislabeled.
6. **Clock discipline:** per-step budget, a hard stop (proposed: start + 2.5 h), and a drop order
   (the feel toggles first, then the tour details; the gates never drop; a dropped gate is recorded as
   deferred, never silent).
7. **Out of scope respected:** no benchmarks, no re-baselines, no ablation tables, no scoreboard updates, no
   publishable numbers; no default flips; no engine or app code fixes inside this ticket (findings are
   recorded); the T6 fold A/B stays session #2's runbook, not this one.

## Explicitly out of scope

- Benchmarks, re-baselines, ablations, scoreboard cells, Benchmark Day content (still gated).
- Fixing anything the session finds (engine or app) — findings are recorded for their own tickets.
- The T6 GQA-fold A/B (`STRATA_Q36M_ATTN_GQA`) — session #2's tenant, unchanged.
- Re-running T9-r1's or T8-r1's measured M2 numbers (PR #13 / PR #15 already recorded them; this session
  adds end-user evidence, not re-measurement).

## Open Questions

1. **Model adoption on the M2:** will the app's Qwen3.6 page adopt the existing GGUF
   (`~/w/Strata-data/models/qwen36/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`) without a re-download? The installer
   supports adopting files you already have (`gguf_dir`), but the folder layout the MCP expects
   (`<models_dir>/<tag><model>/`) may differ from the terminal's data-dir layout. If the app insists on a
   re-download: accept-and-continue (download in the background, engine checks proceed) or defer the UI gate
   — the owner decides live; the runbook carries both branches.
2. **Node.js ≥ 24.12.0 on the M2:** the app needs it in source mode (`apps/host/package.json` engines). Is
   it installed? If not, which install path does the owner want during the session (`brew install node` or
   other)? The runbook has a check step; the answer decides whether S3 runs.
3. **Session window:** the full form is ~2.5 h (vs session #2's 90 min) because the UI walkthrough is new.
   Is that acceptable, or should the short form (~1.5 h, gates only) be the plan?
4. **gemini/agy's role:** observe-only in the task chat (default) or hands-on participants on some steps?
5. **The fixed prompts:** are the proposed three OK (P1 short question; P2 a ~1.5–2k-token paste + "summarize
   in five bullets"; P3 a follow-up on P2), or does the owner prefer their own set? They stay fixed across
   every A/B arm.
