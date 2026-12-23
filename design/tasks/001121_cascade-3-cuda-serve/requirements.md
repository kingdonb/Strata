# Requirements: Cascade-3 CUDA serve prefill in 1,024-token chunks (opt-in)

## Background

The measure-only ticket 001118 (PR #182, `docs/CASCADE3.md` "Where prefill time goes") found the
serving prefill chunk is fixed at 512 by three compile-time constants, patched them locally
(never committed, never parity-checked), and measured prefill **+9.6%** at 4,608 tokens and
**+12.4%** at 32,768 on the sandbox RTX 4000 SFF Ada 20 GB, for **82 fewer pool slots**
(2,592 → 2,510). This ticket makes that knob real, safely: opt-in, plan-checked, never failing
startup, with the default path byte-for-byte what it is today.

The coupling to replace (verified on `main`):

- `kC3ServePrefillChunk = 512` — `c3_main.cpp:2368`, used at three serve-loop sites
  (L2854 streaming serve, L3039 `--prefill-parity`, L3291 `--path-parity` chunked pass).
- `kC3GpuPrefillMaxTokens = 512` — `gpu/c3_gpu_engine.hpp:563`; the engine sizes its chunk
  scratch once in init for exactly this many tokens (`c3_gpu_engine.cu:2136-2141`, capped by
  the 192 MiB `kC3GpuPrefillScratchBudget`, `gpu/c3_gpu_engine.hpp:581`).
- The scratch budgets: `kGpuScratchBytes = 240 MiB` (`c3_main.cpp:2362`, pool-sizing input,
  subtracted in `compute_resident_slots` L4132-4136 and passed to
  `c3plan::largest_holdable_tokens` L4154) and the 192 MiB engine budget.

## User stories

- As the fork owner, I run the CUDA serve with `--prefill-chunk 1024` (or set
  `STRATA_C3_PREFILL_CHUNK=1024`) and get the measured prefill speedup, with one clear line
  telling me what it did to the expert pool — or one clear line falling back to 512 when the
  plan says it does not fit.
- As the owner, I keep serving with no flag and nothing changes: same logits, same pool, same
  behavior byte for byte (the printed plan line excepted — see requirement 2).
- As a maintainer reading `docs/CASCADE3.md`, I see the 512-vs-1024 tables (prefill, decode,
  parity deltas, pool cost), the machine and the commands, and one plain sentence on whether
  1024 should become the default — so the default decision stays mine, informed by a later
  run on the RTX 5060 Ti.

## Scope

- Only `engine/src/cascade3` (CUDA side and `c3_main.cpp`), its tests, and `docs/CASCADE3.md`.
  Do not touch Metal (`metal/`), other engines, or the Python side. kingdonb/Strata fork only.
  PR title starts with `[Engine]`. Under 200 changed lines, under 8 files.
- Allowed chunk values: **512 and 1024**. Default **512**. `--prefill-chunk` on the
  `strata-cascade3` binary plus env `STRATA_C3_PREFILL_CHUNK` (flag wins).
- Keep the 1,024-token checkpoint grid (`kC3CheckpointGrid`, `c3_main.cpp:2376`) as it is.

## Requirements

1. **A runtime chunk option.** `--prefill-chunk N` (values 512 and 1024, default 512) and env
   `STRATA_C3_PREFILL_CHUNK`; invalid values are rejected with a clear parse error. The chosen
   chunk flows into the engine at init (the chunk scratch is sized from it) and the serve
   loop's three chunk sites read it. The 1024 ask must survive the existing clipping
   (`prefill_chunk_cap_`, the checkpoint grid) unchanged in shape.
2. **The plan prints the truth.** `plan/c3_memory_plan.hpp` gains the scratch as an input so
   the pool slot count the `[c3] PLAN` line prints accounts for the chosen chunk's scratch
   (86.7→86.7… more precisely: 165.4 MiB of row scratch at 512, 330.9 MiB at 1024), and the
   "largest prompt" startup line from PR #180 (`largest_holdable_tokens`) uses the same
   number. Extend the plan unit test (`c3_memory_plan_test.cpp`).
3. **Fallback, never a failure.** If the plan says 1024 does not fit with at least the current
   minimum pool, fall back to 512 and print one clear line saying so. No value of this option
   ever fails startup (an option that refuses to boot is worse than no option).
4. **Default path untouched.** With no flag: same allocations, same order, same logits. The
   only intended default-path change is the plan line subtracting the scratch it previously
   ignored (requirement 2) — say so in the PR body.

## Acceptance criteria (the "Done when" contract)

- [ ] Default build, no flag: `ctest` passes and a 4,608-token prefill gives the same logits
      dump as `main` (`--path-parity` / the dump tools from PR #173). State the command and the
      max abs difference, expected 0.
- [ ] With `--prefill-chunk 1024`: logits after a 4,608-token and a 32,768-token prefill
      compared against chunk 512 — max abs and mean abs difference and top-1 agreement of the
      next-token logits. A small float difference is expected (different GEMM batch shapes);
      report it, do not hide it.
- [ ] Speed, three fresh-process runs each, prefill and decode (first 200 tokens after the
      prefill), 512 vs 1024, at 4,608 and 32,768 tokens, stock VRAM and the room-limited shape
      (`vram_hog 0 4096`). Report every run, not the best one.
- [ ] `docs/CASCADE3.md`: a short section with the tables, the machine, the commands, and a
      plain sentence on whether 1024 should become the default (**do NOT change the default in
      this PR** — that is the owner's decision after a run on the RTX 5060 Ti).
- [ ] PR body uses the headings of `.github/pull_request_template.md` verbatim, with a plain
      "Not run" list (RTX 5060 Ti, Metal).

## Non-goals

- No default change, no auto-scaling of the chunk by VRAM headroom, no new chunk sizes beyond
  512/1024, no Metal or Python changes, no kernel rewrite.

## Open Questions

1. **The fallback floor.** The ticket says "at least the current minimum pool" but no minimum
   pool exists in the code today. My proposal (design §4): plan both chunks on the measured
   free VRAM; allow 1024 only if its pool is ≥ 90% of the 512 plan's pool, else fall back with
   one line. On the sandbox that allows the measured −3.2% loss and trips on a genuinely
   starved card. Is 90% the floor you want, or do you have an absolute slot number in mind?
2. **Default plan line shifts.** Once the plan accounts for scratch, the no-flag `[c3] PLAN`
   line prints ~45 fewer slots (240 MiB more subtracted on a 16 GiB nominal card). Requirement
   2 reads as intended, but if you want the no-flag plan line byte-identical to today's, say
   so and the plan will subtract the delta only when the chunk ask is 1024.
3. **Pool-slot reconciliation.** PR #182's local patch grew `kGpuScratchBytes` by 192 MiB
   (240→432) yet the printed pool dropped by 82 slots (438 MiB at 5.35 MiB/slot), not the ~36
   the arithmetic gives. The spec treats this as an open accounting question the implementer
   must reconcile with a measurement (design §7). If you already know where the other ~46
   slots went, tell me and the spec gets the answer instead.
