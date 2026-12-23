# Requirements: Cascade-3 CUDA: measure and remove prefill host sync stalls

## Background

Upstream commit `421e3dc85` (`glimmer_engine.cu`, v0.2.39) made Glimmer's prefill faster by
(a) replacing host-side `cudaStreamSynchronize` / `cudaEventSynchronize` between chunks with
`cudaStreamWaitEvent`, and (b) copying the 4-byte greedy argmax back with the last chunk's sync
instead of a second round trip. This fork's Cascade-3 CUDA engine
(`engine/src/cascade3/gpu/c3_gpu_engine.cu`) has its own prefill sync structure; nobody has
measured how much of a Cascade-3 prefill's wall time is spent blocked in host syncs.

**HOLD:** do not start any work until the prefill investigation
`spt_01mafze2kbnwhf5fkd4skdp75s` is merged. This spec may be written and reviewed meanwhile.

**Scope change (2026-12-23, from the user):** work proceeds with **Part 1 (measure) only**.
Part 2 is additionally blocked until the KV-ladder out-of-memory ticket
`spt_01mahrfc5phcmmd304wqadpwxv` — which also works in `c3_gpu_engine.cu` and on the shared GPU —
has merged, so a Part-2 PR cannot collide with its in-flight changes. `nvidia-smi` is checked
before every GPU run and the foreign process (if any) is left alone.

**Part 1 status (2026-12-23): done.** Five cold runs measured on the sandbox RTX 4000 SFF Ada:
prefill 5133-5149 ms, blocked in syncs 93.7-94.2% — all of it required-for-correctness drain
with the GPU at 98-99% SM utilization; the removable fraction measures ~1-2%, under the gate.
Numbers, commands and machine: `Strata/.scratch/syncprof/results.md`; analysis in `design.md`.
Part 2 remains blocked on the KV-ladder ticket; the close-with-numbers path needs a maintainer
call at review (raw ratio vs removable fraction).

## User stories

1. As a fork maintainer, I want the per-site count and blocked-milliseconds of every host sync
   one 4,608-token prefill makes, so I know whether syncs matter before anyone touches the engine.
2. As a fork maintainer, if syncs are more than 3% of prefill time, I want the ones that are not
   needed for correctness removed the same way upstream did it, with proof the numbers did not
   change.

## Requirements

- **R1 — Part 1, measure only, no engine change.** Audit the sync call sites in
  `engine/src/cascade3/gpu/c3_gpu_engine.cu` (grep shows 22 hits; 2 are comments, 20 real call
  sites), then measure one cold, greedy prefill of a 4,608-token prompt with
  `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0`: per-site sync counts and
  milliseconds blocked per site, against total prefill milliseconds. Three runs. Every number
  goes in the PR with the exact command and the machine.
- **R2 — Decision gate.** If blocked-in-sync time is ≤ 3% of prefill time, close the ticket with
  the numbers and no code change. Only above 3% does Part 2 happen.
- **R3 — Part 2, only if the gate opens.** Remove the syncs that are not needed for correctness,
  in the same spirit as upstream `421e3dc85`. Changes stay inside `c3_gpu_engine.cu` only, under
  300 changed lines.
- **R4 — Part 2 acceptance.** Cold prefill ms before and after (three runs each, same prompt);
  `--path-parity` output unchanged against main; `--logits-dump` byte-identical to main with the
  CPU-miss pool off (`STRATA_CPU_EXPERTS=0`); ctest green.
- **R5 — Evidence rules.** No number without its command and machine (Helix sandbox RTX 4000 SFF
  Ada, sm_89, CUDA 13.0.2). The weight pack used is named in the PR. A "Not run" list accompanies
  the checks. PR against kingdonb/Strata `main` only, title starts `[Engine]`.

## Non-goals

- No edits outside `c3_gpu_engine.cu` — in particular never `engine/src/cascade3/metal/` (the
  sandbox cannot build it; see project rule §6).
- No device-side routing redesign and no prefill CUDA-graph capture; both blow the 300-line cap.
- No decode-path changes (the decode loop already has its CUDA-graphs road).
- No multi-round benchmark sweeps on Helix credits (official numbers belong on chudmax).

## Done when (the contract)

- Part 1 numbers are in the PR with the command and the machine.
- If Part 2 was done: cold prefill ms before and after (three runs each, same prompt),
  `--path-parity` output unchanged against main, logits dump byte-identical to main with the pool
  off, ctest green.
- If Part 1 shows under 3%: the ticket closes with the numbers and no code change.

## Open Questions

1. **Pack.** Default plan: download the fork's published Q4G32 pack
   (`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, 19.51 GiB) to `.scratch/`. Acceptable,
   or should the measurement run on a labeled synthetic real-shaped pack to save the download?
2. **Profiler disposition.** Part 1 must make no engine change, so the measurement profiler runs
   as an uncommitted local patch. If Part 2 happens, the profiler rides the Part-2 PR as the
   measurement harness. OK, or should the env-gated profiler be committed even in the close-without-change case?
3. **Prompt shape.** 4,608 deterministic LCG token ids (the engine's own parity-prompt shape) —
   routing spreads wide over all 128 experts, unlike a real chat prompt's hot-set. Acceptable for
   this measurement, or is a real (tokenized) chat prompt wanted?
4. **Docs.** Should the Part 1 numbers also land in `docs/CASCADE3.md` (fork convention) even if
   Part 2 does not happen and the PR closes with numbers only?
