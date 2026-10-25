# Implementation Tasks: M2 Validation Session #4

- [x] Anchor the session on main `af38e089`: branch `feature/000711-m2-validation-session-4` at the merge,
  the card's three hypotheses each traced to its code on that base (design.md's line-level map). (Done:
  H1 `generate.cpp:15390` + the abort lines; H2 the `_AppleSiliconThermal` → `gpu_temp` → `devices[0].temp`
  → monitor path; H3 `serve/lifeline.py`'s watcher + the managed-host tree.)
- [x] Create the session dir per the #26-amended capture rules and write the runbook: S0 state, S1 build,
  S2 H1 gate (the bench tool at 4,201 tokens + the four zero-count greps), S3 H2 gate (launch + sustained
  decode + telemetry capture), S4 H3 gate (hard kill mid-decode + the after-checks), S5 the capture with
  `mkdir -p`, gzip-over-256-KiB and the no-key sweep. (Done: `docs/m2-sessions/2026-10-25-session-4/RUNBOOK.md`.)
- [x] Write the results table (mirrored into `RESULTS.md`) with the pre-gate row filled and the sitting's
  cells marked fill-at-S5; the artifact checklist naming every expected file. (Done: `RESULTS.md`,
  `gates/README.md`.)
- [x] Record the sandbox pre-gates on the base: `serve.test_lifeline` 6/6 (portable-watcher path),
  `serve.test_server.MacTelemetry` 5/5 (`test_thermal_reading_apple_silicon`), the fix-in-tree static
  check — each labeled as wiring evidence, not the hardware gate. (Done: `gates/pregate-*.txt`.)
- [x] Add the session #4 row to the archive index (`docs/m2-sessions/README.md`). (Done.)
- [x] CoS review approved the plan as written (2026-10-25), with one addition: the H2 results row records
  the capture method (screenshot / tmux capture-pane) so the rendering artifact is traceable to how it was
  taken. (Done: the method-recording paste folded into RUNBOOK.md S3; the field added to both results
  tables; the artifact checklist names the capture-method line.)
- [ ] The sitting (owner + gemini/agy, the card's hardware steps): run S0–S5 on the M2, paste the results
  into the task chat; the agent interprets and fills `RESULTS.md` on this branch as the artifacts land.
- [ ] Land the sitting's artifacts (engine log, gate outputs, telemetry lines, the filled `RESULTS.md`)
  as commits on the PR branch; a FAIL captures its artifacts, records FAIL and stops — diagnosis is a
  follow-up ticket.
