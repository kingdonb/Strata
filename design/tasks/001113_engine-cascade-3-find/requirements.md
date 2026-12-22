# Requirements: Cascade-3: find why chunked prefill does not repeat run to run, and where it departs from decode

Investigation ticket on the kingdonb/Strata fork, `engine/src/cascade3/` only. PR #169's
`--path-parity` measurement (docs/CASCADE3.md, "Prefill path vs decode path") found two effects:

- **Prefill-vs-decode**: the chunked prefill's logits rows differ from `decode_step`'s by
  mean_abs 0.13–0.22 and max 2.1–5.5 nats; 70 top-1 flips in 1,780 positions, all at near-tie
  margins. Where in the 52-block trunk the difference enters is unknown.
- **Run-to-run (the more urgent one)**: the decode path repeats exactly (7/7 reruns); the
  chunked prefill does not — prose-02 ran twice and gave 9 flips then 8, max_abs 3.213 then
  3.532, mean_abs unchanged. Every served prompt goes through prefill. The carrier is
  unidentified (pool size ruled out; the earlier "cuBLAS algorithm choice" theory was
  retracted when three identical post-rebuild runs disproved it).

This ticket finds where each effect comes from. It fixes nothing unless the fix is under 20
lines and obviously right (an uninitialised buffer, a missing sync); otherwise it reports.

## User stories

1. As a maintainer of the Cascade-3 serving path, I know which of the five named suspects
   explains the prefill run-to-run drift — or that all five are ruled out — so I can decide
   whether a fix ticket is worth writing.
2. As a maintainer reading `docs/CASCADE3.md`, I find under "Prefill path vs decode path" the
   first-differing block for the run-to-run drift, the outcome of each suspect experiment
   (ruled in / ruled out / not tested, with the command), and the 52-row prefill-vs-decode
   per-block table.
3. As a contributor, I can reproduce Part A cheaply: a 64-id prompt, five fresh processes,
   per-run row dumps whose first-differing position the tooling reports.
4. As a reviewer, I see capture code that sits behind the parity flags only, changes nothing
   in the serving path, and keeps any new arithmetic in a tested place.
5. As the owner, I get a ≤20-line obviously-right fix in the same PR only if one showed
   itself; every claim in the docs carries its command and machine, and the not-run list
   names what was not measured.

## Functional requirements

- **R1 — cheap reproduction (Part A.1).** Run `--path-parity` on
  `tools/cascade3_prompts/prose-02-short.ids` (64 ids) five times in fresh processes, dumping
  each run's prefill logits rows (or their per-position sha256) under `.scratch/`. Report at
  which position the runs first differ. If all five reproduce exactly, escalate the same
  protocol to the full `prose-02.ids` (263 ids — the file where the drift was first measured)
  before concluding anything.
- **R2 — in-process double prefill (Part A.2).** Within ONE process, run the chunked prefill
  twice from a `reset_slot` and compare the two row sets. This is the discriminator between
  carriers that live per process (load-time state) and state that survives a slot reset
  (expert residency / promotion counters, cuBLAS handle state, scratch contents).
- **R3 — block bisect, run-to-run (Part A.3).** Capture the residual stream after each of
  the 52 blocks (plus the embedding output and the post-`norm_f` hidden) for two prefill
  runs, and report the first block whose output differs and that block's kind (Mamba-2, MoE,
  attention — the pack is 23 M / 23 E / 6 `*`).
- **R4 — five suspect experiments (Part A.4).** One experiment each, every outcome recorded
  with its command: (S1) the CPU-miss MoE pool's thread order — run with
  `STRATA_CPU_EXPERTS=1` and again with `--vram-experts-mb` large enough that nothing spills;
  (S2) the expert cache eviction / promotion order (the `kC3CpuMissPromoteThreshold = 4`
  promotion is state that outlives a slot reset); (S3) cuBLAS non-deterministic algorithms;
  (S4) reads of scratch memory not fully written (a chunk shorter than the `max_chunk_`
  scratch — the 64-id file exercises exactly this); (S5) atomics or scatter-adds in the
  expert grouping (static audit + a cross-run comparison of the captured routing ids).
- **R5 — block bisect, prefill-vs-decode (Part B).** With the same per-block capture,
  compare the prefill path's residual stream against `decode_step`'s after each block on
  `prose-02-short.ids`, and report a 52-row table (max and mean abs difference per block),
  the first block past 1e-3, and where the difference grows fastest.
- **R6 — capture is parity-only.** Any capture code is armed only by the parity modes,
  gated behind the existing parity flags' style (`--path-parity` / `--prefill-parity`), and
  changes nothing in the serving path. New CLI knobs, if needed, are parity-mode-only.
- **R7 — new arithmetic is tested.** If any new C++ arithmetic is added (beyond memcpy-style
  capture and file dump), a CPU ctest pins it. Plan: the row/block comparison arithmetic
  lives in a committed Python tool with a pytest instead, keeping new C++ to capture+dump.
- **R8 — conditional fix.** If a cause is found and its fix is ≤20 lines and obviously right,
  it may land in the same PR, re-verified by re-running the R1 protocol to exactness plus the
  affected ctest. Anything larger or less obvious goes to a named follow-up ticket, and this
  PR reports only.
- **R9 — docs.** `docs/CASCADE3.md`, under "Prefill path vs decode path": the R3
  first-differing block, the R4 outcomes with commands, the R5 table, and one cause paragraph
  stated only as strongly as the experiments support. "Not found; these five ruled out" is an
  acceptable result and gets written plainly. The not-run list (RTX 5060 Ti, sm_120 hardware,
  Metal) stays explicit.

## Constraints

- Fork rules: work and push only to `kingdonb/Strata`; PR title starts `[Engine]`; cleanroom
  (`python3 tools/check_no_ggml.py --sources` = 0 problems); no edits under
  `engine/src/cascade3/metal/`.
- Under 600 changed lines; rebase onto `main` before opening the PR; the PR body lists every
  check with its command, machine and count, plus the not-run list.
- The sandbox GPU (RTX 4000 SFF Ada, 20 GB) is shared: `nvidia-smi` before real-pack runs,
  wait-and-recheck instead of killing foreign processes, model loaded only while measuring.
- The real pack is ~19.5 GiB and the CPU backend is irrelevant here — all GPU runs go through
  the Docker-build / host-execute recipe (binary + CUDA libs staged in `.scratch/cudalibs/`),
  wrapped in `timeout`.
- Turns are short: write results to `.scratch/` as they land; scratch cleaned before commit.

## Acceptance criteria (Done when)

- [ ] R1: five fresh-process runs on `prose-02-short.ids` with per-run row dumps; the
      first-differing position reported (or the R1 escalation executed and reported).
- [ ] R2: the in-process double-prefill result reported (same question answered).
- [ ] R3: the first-differing block for two prefill runs, with its kind, reported.
- [ ] R4: each of S1–S5 has a recorded outcome (ruled in / ruled out / not tested) and the
      exact command that produced it.
- [ ] R5: the 52-row prefill-vs-decode per-block table, with the first block past 1e-3 and
      the fastest-growing block named.
- [ ] R6: capture code verified parity-only (the serving path untouched; the capture hooks
      are null-gated and never armed outside the parity modes).
- [ ] R7: any new arithmetic tested (pytest for the Python tool; a CPU ctest if C++ drifts in).
- [ ] R8: fix landed only if the ≤20-line obviously-right bar is met and re-verified;
      otherwise the docs name the follow-up.
- [ ] R9: `docs/CASCADE3.md` updated; the PR body lists what was run (command, machine,
      count) and what was not (RTX 5060 Ti, sm_120 hardware, Metal).
- [ ] `python3 tools/check_no_ggml.py --sources` clean; the Cascade-3 CPU build + ctest green;
      fork-check steps run locally before the push.

## Open Questions

1. If the five fresh-process runs on `prose-02-short.ids` all reproduce exactly (the drift
   does not show on the short file), is escalating the same protocol to the full
   `prose-02.ids` — and, if needed, a second prompt — the wanted behavior before writing
   "not reproduced"? The plan assumes yes (R1), since a not-reproducing repro proves nothing
   about the measured drift.
2. If the R3 bisect lands the first-differing block on a Mamba-2 or attention block, all five
   named suspects are MoE-side. Should the cuBLAS suspect (S3) then be promoted to a
   first-class experiment (a GEMM-only repro on that block), or does it stay one-of-five with
   the extra probe left to a follow-up? The plan assumes: follow the evidence, one extra
   GEMM-focused probe allowed under the same reporting rules.
