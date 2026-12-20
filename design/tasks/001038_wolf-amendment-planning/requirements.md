# Requirements: Cascade-3 Wolf Engine Bring-up Planning

## Background

The `wolf/cascade-3` branch of kingdonb/Strata carries a working brief (`docs/CASCADE3.md`) for bringing up
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (a Nemotron-H hybrid: 23 Mamba-2 + 6 NoPE-attention + 23 MoE blocks) as the
Wolf train's everyday model. The branch is pushed but no PR is open, no plan step has started, and two decisions are
open (who quantizes the model; sibling engine vs a mode inside NemoChonk). The engine work itself will be handed to
another agent; this task prepares that handoff.

**This task's deliverable is a prompt, not code.** The prompt is given to Antigravity Gemini (Neon or Helium), which
turns the brief into the final implementation plan on the existing `wolf/cascade-3` branch and gets it merged.
Implementation of the engine happens later, off that plan.

## User stories

1. **As the owner, I want an assessment of the current "wolf" plan and the `wolf/cascade-3` work**, so I know what
   stands, what is verified against the source, and what is still open before Gemini takes over.
2. **As the owner, I want a ready-to-run prompt for Antigravity Gemini** that directs it to build the final
   implementation plan (spec and build the engine, with the Mamba-2 layer as the hard part), building off the
   existing branch and updating the PR to get it merged.
3. **As the owner, I want to test the prompt with Gemini before it acts on the branch**, so wording, scope and
   deferred decisions can be corrected cheaply.
4. **As the future implementer, I want Gemini's plan to be correctness-first** — a reference run gates every later
   step — so the engine is built against saved reference outputs, not against hope.

## Acceptance criteria

- The assessment names every claim in `docs/CASCADE3.md` that was checked against the fork's source and the result
  (all of them check out; see design.md).
- The prompt is self-contained: an agent that has never seen this conversation can execute it with only repo access.
- The prompt carries the owner's rules verbatim in intent: NVIDIA's own weights only, no community quants, no
  abliterated/Heretic variants, OpenMDW-1.1 license read before ship; no ggml/llama.cpp code in the repository
  (`tools/check_no_ggml.py`); PRs to kingdonb/Strata against `main` with `[Area]` titles, never upstream.
- The prompt encodes the GPU-node situation: one occupied node (RTX 5060 Ti 16 GB, the served model stays running
  for the Hermes agent; swapping the served model to Cascade 3 later is expected and is not the planner's concern —
  GPU time is asked for, nothing left running).
- The prompt keeps the two open decisions open and routes them to the owner instead of deciding them.
- The prompt was reviewed with the user and adjusted before handoff.

## Non-goals

- No code changes to the Strata repository in this task; no engine implementation; no model downloads or runs.
- No decision here on who quantizes Cascade 3 or on sibling-vs-mode — both are handed to Gemini's plan with the
  evidence and the owner's sign-off point.
- No change to the `mbp.rtx` train, no drafter, no vision, no multi-GPU (all out of scope in the brief already).

## Open Questions

Resolved in design review, 2026-12-20:

1. **One node.** The one GPU node is `chudmax` (the brief's "rtx box" is the same machine under its serving name;
   identical hardware). The plan says so in one place instead of straddling two names.
2. **Who quantizes stays open but non-blocking.** It only gates the 16 GB shipping pack; the reference run and the
   BF16 bring-up proceed on NVIDIA's own files regardless. The fork presents both routes to the owner when the pack
   is built — the plan does not stall on it.
3. **The PR.** This task finalizes `docs/CASCADE3.md` on `wolf/cascade-3` and proposes the PR against `main` itself.
   The Gemini prompt (design.md §4) becomes the handoff artifact for the separate child tickets that drive the
   implementation.
