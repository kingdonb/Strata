# Requirements: Cascade-3 honors --vram-reserve-mib and starts without it on older engines

## Background

The settings page (`terminal/serve/runconfig.py`, `EDITABLE`, key `vram_reserve_mib`) offers
"VRAM in MiB the engine leaves free for other programs" for every model. For a saved value it
writes `--vram-reserve-mib N` into the run config's `args`. The `strata-cascade3` engine does
not know that option, so the start dies:

```
strata-cascade3: error: unknown argument '--vram-reserve-mib' (try --help)      (exit code 2)
```

Confirmed 2026-12-24 with the released engine 0.1.93.1. The setting is genuinely useful for
this engine: it fills a 16 GB card with experts and leaves 512 MiB, which is little for a
desktop, a browser or a voice program.

Repo: the kingdonb/Strata fork. Only `engine/src/cascade3`, `terminal/serve/cascade3_kind.py`,
`terminal/strata_control/cascade3_family.py`, their tests, `docs/CASCADE3.md` and `docs/FORK.md`
change. Not `runconfig.py`, no other family (upstream's).

## User stories

1. **A person who sets the reserve in the settings page** starts Cascade-3. The engine keeps
   that many MiB of VRAM free for other programs, and `--plan` and the serve print the same
   numbers (fewer resident experts by exactly the bytes given up).
2. **A person with a too-big number** (one that leaves no room for a single expert) gets the
   start refused with one sentence that names the option, the number and what the card has —
   not a crash, and not an empty pool.
3. **A person on a Mac** can save the value; the engine accepts the option and one line says it
   does nothing on Metal, the way `--vram-experts-mb` does today.
4. **A person whose engine on disk is older than the Terminal** (for example the released
   0.1.93.1) still gets a start: the Terminal starts the engine without the option and one log
   line says the setting needs an engine update.

## Acceptance criteria

1. `strata-cascade3` takes `--vram-reserve-mib N` (whole number, 0 or more, a CUDA-road knob).
   Without the option nothing changes — not one byte of the plan, the pool, or any log line.
2. The option replaces the constant `kGpuVramReserveBytes` (512 MiB) at every place the
   constant is used: the pool's size (`compute_resident_slots`, both `slots_for` calls),
   `largest_holdable_tokens`, and the plan line (`in.vram_reserve_bytes` fed in `plan_line`,
   so `--plan`/`--plan-only` and the serve agree).
3. `--help`, the comment block at the top of `c3_main.cpp` and `docs/CASCADE3.md` name the option.
4. The KV growth keeps the promise: free memory never ends a road below the reserve, except
   where the spec names a road otherwise — the KV-growth analysis and its proposed smallest fix
   are in `design.md`, and **no growth-road code changes without the owner's answer**.
5. A reserve that leaves no room for a single expert ends the start with one sentence naming
   the option, the number and the card's free bytes (the engine's existing fail road; not a
   crash, not an empty pool).
6. On `--backend metal` the option is accepted and one line says it does nothing.
7. `cascade3_kind.engine_args()` asks what the installed engine can do (the version-gate way the
   other families use): an engine that predates the option starts without it, with one log line.
8. `kC3EngineVersion` goes up by one (0.1.93.2 → 0.1.93.3) and the version line in
   `docs/FORK.md` matches.
9. Every new test was first run red against the unmodified tree, and the run is recorded in the
   PR draft.
10. Under 250 changed lines with tests, no refactor; the diff stays inside the files named above.

## Validation (each must be run and recorded)

- CPU CMake + CTest of the engine tree, `python3 tools/check_no_ggml.py --sources` (0 problems),
  Docker CUDA compile with `-Wall -Wextra` (arch 89 and 120), targeted
  `.venv/bin/python -m pytest terminal/serve/test_cascade3_kind.py -q`.
- One quick GPU smoke is allowed; the real 16 GB card numbers are measured by the coordinator
  (no model download in this ticket).

## Open Questions

1. **The version gate's blind spot (point 5).** Proposed: read the installed engine's version
   from its component manifest (`shape_engine.installed("cascade3")`), the same way
   `qwen4_family.engine_has()` does — no subprocess, and it covers the fault scenario (a
   released engine installed as a component). When no cascade3 component is installed at all
   (a dev binary served by a custom path), no version is readable and the gate would drop the
   flag with the log line. OK to err that way, or should the gate additionally probe
   `exe --version` when the config's exe names a real file (the `hy4_kind.probe()` way)?
2. **Too-big reserve vs `--cpu-fallback`.** The check rides the engine's existing failure road
   (`compute_resident_slots` returns false → `gpu_fail`), so with `--cpu-fallback` given the
   start hands the serve to the CPU references (which have no VRAM pool and would serve)
   instead of exiting. Is that the wanted shape, or must a too-big reserve always end the
   start with exit 2 even under `--cpu-fallback`?
3. **The KV still-short road's smallest fix (point 2).** Proposed: floor `rebuild_pool`'s
   shrink loop at the reserve (`never re-pool below R / expert_bytes slots`). Confirm before
   any growth-road change lands, or say to leave the road as it is and document only.
4. **CPU backend of a CUDA build.** The option changes the PLAN line's numbers there, but the
   CPU serve has no VRAM pool (its experts live in host RAM). The ticket asks for a no-op line
   only on Metal — is the silent no-op on the CPU road acceptable?
