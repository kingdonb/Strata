# Requirements: M2 Validation Session #4

## Problem

Main `af38e089` carries this week's fixes together for the first time (PR #22 Metal 4K+ prompt loan fix,
PR #24 rootless Apple-Silicon thermal telemetry + interactive-monitor bundle schema 6, PR #25 lifeline
watcher identity fix, PR #26 toolchain unlock + the #26-amended capture rules, PR #27 sampler-isolation
mock guard). The fixes are unit-green and, in PR #22's case, M2-validated at 4,201 tokens pre-toolchain —
but nothing yet proves all three on the M2 against the post-toolchain main, and nothing is archived under
the new conventions (the archive's own index says session #4 lands there directly).

## User stories

- As the owner, I want one guided sitting that re-proves the three fixes on current main with the numbers
  recorded, so I know my M2 serves 4K+ prompts, shows my GPU/SoC temperature rootless, and leaves no
  orphaned engine when a server dies hard.
- As an agent mining the archive later, I want the engine log, the gate outputs and the telemetry lines in
  `docs/m2-sessions/2026-10-25-session-4/`, so the next ticket reads evidence instead of asking the owner.

## Scope

Validate three hypotheses, each with its gate (full definitions in design.md):

- **H1**: a 4,201-token prompt through live prefill/decode; the engine log shows the fix's own line and
  zero abort signatures (`prompt path borrows`, `refilling a lent slot`, `refilling the lent slots`,
  `fill_slot_queued`); the run completes. Numbers recorded: prompt tok/s, prefill seconds (TTFT), decode
  tok/s.
- **H2**: during a sustained decode, ≥ 3 `/v1/telemetry` samples with a non-null rootless `temp` ≥ 1 s
  apart, the interactive monitor rendering captured, the truthful `gpu_note` line captured.
- **H3**: one hard server kill mid-decode — engine gone ≤ 15 s, watcher gone, no orphan, the managed host
  stopped, the port closed.

Record per-hypothesis PASS/FAIL + the numbers into the runbook results table (mirrored into the session's
`RESULTS.md`); land the artifacts per the archive conventions; ship as a normal PR to main.

## Out of scope

- Any benchmark: no re-baselines, no new matrices, no scoreboard edits, no default flips.
- Any code fix: a FAIL captures its artifacts and stops — the diagnosis is a follow-up ticket.
- The app's UI (Terminal seat only; app-diagnostics recorded as "not used", not left empty).
- CI-only surfaces (the packaging bundle and sampler-isolation guards ride along already merged; no
  re-validation beyond the recorded pre-gates).

## Open questions

- None at approval time. The sitting's only owner-side variable is the first post-toolchain build's
  duration (S1 records it; a build failure is a finding for the toolchain ticket, not this session's).
