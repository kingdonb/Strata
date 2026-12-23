# Implementation Tasks: Cascade-3: find why chunked prefill does not repeat run to run, and where it departs from decode

## Set up

- [x] Create the feature branch from a fresh `main`; confirm the knobs exist
      (`--vram-experts-mb`, `STRATA_CPU_EXPERTS`, `STRATA_C3_CUDA_GRAPHS`,
      `STRATA_CPU_PREFILL_MAX_TOKENS`) and the pack + `.scratch/cudalibs/` recipe from the
      001112 notes is usable; start `.scratch/find-notes.md`.
      Reviewer lead folded in: test the CPU-miss pool ON vs OFF first (the 001105 switch,
      `STRATA_CPU_EXPERTS=0`), and measure Part B with the pool off as well as on.
      DONE: branch mergeable on origin/main; pack fetched (20,948,321,024 bytes, sha256
      verifying in the background); GPU free at start.

## Capture plumbing (parity-only)

- [x] Add `C3BlockCapture` + the null-gated capture hooks in `prefill_chunk` and
      `decode_step_impl_`'s roads (rows per block; routing ids at each MoE block's
      readback), armed only by the parity paths; `metal/` untouched. DONE: struct sits in
      the CPU-visible zone of `c3_gpu_engine.hpp` (the class itself is nvcc-only); decode
      hooks live in `enqueue_segment_` (fused pre-norm: after block b+1's dual, d_x_ holds
      s_out(b)) and `enqueue_tail_` (point 52); prefill hooks after the embed gather and
      each block's residual add; all gated on `blk_cap_ != nullptr` (and `scal == nullptr`
      on the decode road).
- [x] Add `--parity-dump-dir`, `--parity-prefill-twice` to `--path-parity`
      (`--parity-blocks` dropped per the reviewer's keep-it-minimal note: a dump dir
      implies the block capture; twice requires a dump dir); the report output unchanged.
- [x] Add `tools/cascade3_block_compare.py` (rows compare, per-block table, routes
      compare) and `tools/test_cascade3_block_compare.py`; run the pytest green
      (10 passed).
- [x] CPU build + ctest green (17/17); `python3 tools/check_no_ggml.py --sources` →
      0 problems; Docker compile sm_89 green (59 targets). sm_120 compile-only still to do.

## Part A — run-to-run (in this order)

- [~] A.1: five fresh-process `--path-parity` runs on `prose-02-short.ids` with row dumps;
      compare; record the first-differing position (or escalate to full `prose-02.ids` per R1
      if all five reproduce).
      SHORT-FILE RESULT: all five runs bitwise-identical, pool ON (rows_prefill sha256
      6b7facca… ×5) and pool OFF (b3d880b2… ×5); in-process pass 2 bitwise == pass 1 in
      every run. The drift does not show on 64 ids — escalated to the full prose-02.ids
      (263 ids) × 5 pool ON + × 5 pool OFF (running). Pool ON vs OFF DO differ
      (CPU-vs-card arithmetic for spilled experts is visible) — but no run-to-run drift.
      ESCALATION RESULT (263 ids, per the reviewer's approved rule): same — pool ON
      `dd9151cf…` ×10 (incl. pass 2), pool OFF `baa11c89…` ×10, no drift; graphs-ON plain
      runs (gon ×5) reproduce the dump runs' report exactly. Escalated one more step to
      the 001105 shape: a 4,608-id prompt (nine 512-chunks,
      `prose-02-4608.ids` tiled from prose-02.ids) — 5 fresh runs default env ALL
      IDENTICAL (flips 14, max_abs 12.02, mean_abs 0.2366) and the both-switches runs
      running. No drift in the path-parity harness at any length tried (64/263/4,608),
      either road, either pool setting. The remaining candidate is timing: the pool's
      H2D-overlap promote path racing only under miss-heavy pressure or contention —
      miss-heavy runs (`--vram-experts-mb 200`, the 001072 recipe) queued next, plus
      dump-timing-perturbed runs whose block dumps bisect the race if it fires.
- [ ] A.2: in-process double prefill from one `reset_slot` (`--parity-prefill-twice`);
      compare; record whether pass 2 reproduces pass 1.
- [ ] A.3: block bisect between two prefill runs (`blocks_prefill.bin` vs
      `blocks_prefill2.bin`); record the first-differing block and its kind.
- [ ] A.4: run S1–S5 against the bisect's answer (S1 pool threads / no-spill, S2 residency +
      promotion counters, S3 cuBLAS read off the A.2 evidence, S4 short-vs-padded chunk +
      grid audit, S5 atomic audit + `routes.bin` equality); record each outcome with its
      command in `.scratch/find-notes.md`.

## Part B — prefill vs decode

- [ ] B.1: with the same capture, run the prefill-vs-decode per-block comparison on
      `prose-02-short.ids` (`blocks_decode.bin` vs `blocks_prefill.bin`, graphs off for the
      capture run); produce the 52-row table, the first block past 1e-3, and the
      fastest-growing block.

## Report (and conditional fix)

- [ ] If a ≤20-line obviously-right fix showed itself: land it, re-run the A.1 protocol to
      exactness (5/5 identical dumps), rerun the affected ctest; otherwise record the
      follow-up ticket's name and scope.
- [ ] Update `docs/CASCADE3.md` under "Prefill path vs decode path": the A.3 first-differing
      block, the S1–S5 outcome table with commands, the B.1 52-row table, the cause paragraph
      (or the plain "not found; these five ruled out"), and the not-run list.
- [ ] Write the PR body: every check with command, machine and count; the not-run list (RTX
      5060 Ti, sm_120 hardware, Metal); which Done-when lines are unticked and why.
- [ ] Rebase onto `main` (note the commit), clean `.scratch/` artifacts out of the tree,
      push, and open the PR with the `[Engine]` title.
