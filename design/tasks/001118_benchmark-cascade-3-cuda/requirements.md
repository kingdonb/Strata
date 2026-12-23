# Requirements: Cascade-3 CUDA prefill time by block kind (measure only)

## Background

On the owner's RTX 5060 Ti 16 GB (`chudmax`), NemoChonk Compact prefills flat with length:
1,092 tok/s at 2,999 tokens, 1,233 at 12,057, ~1,130 at 39,982
(`docs/benchmarks/2026-12-23-nemochonk-compact-rtx5060ti.md`). Cascade-3 on the same card falls
from 525 tok/s at 4,096 tokens to 356 tok/s at 32,768 (`docs/chudmax-sessions/2026-12-23.md`).
NemoChonk activates more parameters per token (A7B vs A3B), so "less work" does not explain the
gap. The host-sync ticket (`docs/CASCADE3.md`, "Host syncs in prefill") showed the card is
98-99% busy during prefill, so the time is real GPU work; nobody knows which work.

The prerequisite KV out-of-memory fix (`spt_01mahrfc5phcmmd304wqadpwxv`, PR #180,
`94d5514bf`) has merged to `main` (`0f6fb4ce5`), so 32,768-token runs are safe.

## User stories

- As the fork owner, I open `docs/CASCADE3.md` and read a section "Where prefill time goes"
  with tables naming which block kind takes what share of a prefill chunk, how it changes with
  position, and what the expert pool streams — so I can decide what to fund next with numbers.
- As a maintainer picking up a follow-up, I read a ranked list of at most three candidate
  tickets, each with the share of prefill time it attacks, sized by the measurement.
- As a reader comparing engines, I read three short paragraphs on how NemoChonk handles the
  same three work items and whether Cascade-3 has an equivalent — so the gap has names.

## Scope

- kingdonb/Strata fork only. PR title starts with `[Benchmark]`.
- **Measure only. No change to serving code.** Docs-only PR under 120 changed lines.
- Any profiler or knob patch stays an **uncommitted local patch** (the host-sync ticket's
  pattern, `docs/CASCADE3.md` "Host syncs in prefill"); the committed tree diff is docs only.
- Machine: the Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, driver 590.48.01) — **not** the
  5060 Ti; the docs say so explicitly. Official benchmark numbers stay on `chudmax`.

## Requirements

1. **Per-block-kind GPU time per chunk** (CUDA events on the stream, not host timers — the
   host-sync ticket showed host timers measure drain): the 23 Mamba-2 blocks, the 23 MoE
   blocks split into (a) router and top-k, (b) expert streaming H2D, (c) expert GEMMs for
   resident experts, and the 6 attention blocks. Report ms and share per kind for chunk 1,
   chunk 9 (of a 4,608-token prompt) and the last chunk of a 32,768-token prompt.
2. **The curve**: prefill tok/s per chunk from 0 to 32,768 tokens, and which block kind's time
   grows with position.
3. **Expert traffic**: GiB streamed and hit rate per chunk; plus the 4,608-token run repeated
   with a second process holding VRAM so the pool is room-limited like a 16 GB card (the
   `vram_hog` recipe, `tools/release_grid/vram_hog.cu`).
4. **One knob experiment**, no committed code change: chunk size 512 against the largest the
   engine accepts. NemoChonk uses 1,024 to 4,096 on this class of card.
5. **Three reading paragraphs** (read, do not copy — guideline 6a), each saying whether
   Cascade-3 has an equivalent and what the measured share from step 1 says it could be worth
   at most: NemoChonk's grouped MoE prefill on tensor cores, its prefill chunk auto-scaling by
   VRAM headroom, its borrowing of hot expert slots for prefill staging ("[pp-pool]").
6. **The plain answer**, from the measurements: is part of the gap architecture-forced? Two
   candidates to confirm or reject with numbers: (i) the Mamba-2 state scan is sequential in
   time within a chunk; (ii) Cascade-3's 6 attention blocks are full attention (cost grows
   with position) while NemoChonk's are sparse top-2048 (`nc_config.hpp` `dsa_topk = 2048`).

## Acceptance criteria (the "Done when" contract)

- [ ] A section "Where prefill time goes" in `docs/CASCADE3.md` with the three tables, the
      curve, the knob result, the three paragraphs, the plain answer, the commands and the
      machine, and a ranked list of at most three follow-up tickets, each with the share of
      prefill time it attacks. **No speed promise for any of them.**
- [ ] Every measured number names its machine and command. Three runs per configuration.
- [ ] `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0` on every GPU run; `nvidia-smi`
      checked before each (shared GPU policy: wait 5 min, up to 6 times, never kill a foreign
      process); model loaded only while measuring.
- [ ] Docs-only PR: `git diff main` touches only `docs/CASCADE3.md` (+ session log if wanted);
      cleanroom check passes; profiler/knob patches reverted and verified gone before commit.
- [ ] Not-run list in the PR: RTX 5060 Ti, Metal.

## Non-goals

- No fix, no serving-code change, no kernel rewrite, no speed claims or projections.
- Not run: the RTX 5060 Ti (`chudmax`), the Metal build, sm_120 hardware.

## Open Questions

1. **The knob's shape.** The chunk constants are compile-time: `kC3ServePrefillChunk = 512`
   (`c3_main.cpp:2368`), `kC3GpuPrefillMaxTokens = 512` (`c3_gpu_engine.hpp:563`), and the
   serve loop clips every chunk to the 1,024-token checkpoint grid (`c3_main.cpp:2874`) — so
   the largest the engine accepts *today* is 512 and there is no runtime flag. The plan reads
   "no code change if a flag or constant already exists" as: patch the constants locally
   (uncommitted recompile, same status as the profiler) to test 1,024 (and 2,048, which also
   needs the checkpoint grid raised). Confirm that reading — or should the knob experiment
   only report "512 is the ceiling and it is compile-time" without a bigger-chunk run?
2. **Prompt shape.** The host-sync ticket's 4,608-token LCG prompt (seed `0x5eedc0de`) is not
   reproducible from the repo (its generator lived in `.scratch/`, since cleaned). Plan: a
   `.scratch/` generator using the engine's own parity-LCG recipe (`c3_main.cpp:3031`, default
   seed `0x2545F4914F6CDD1D`), 4,608 and 32,768 ids, used for every run in this ticket so all
   comparisons are like-for-like. Acceptable, or do you want the exact `0x5eedc0de` ids
   recovered from the closed ticket's session first?
3. **Knob sizes on the sandbox.** 1,024-token chunks cost ~338 MiB of extra scratch and shrink
   the expert pool slightly (recorded from the plan line); 2,048 costs ~660 MiB. Test both, or
   1,024 only (NemoChonk's 16-24 GB Ada entry lands on 1,024-2,048)?
