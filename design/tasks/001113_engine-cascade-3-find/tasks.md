# Implementation Tasks: Cascade-3: find why chunked prefill does not repeat run to run, and where it departs from decode

> Resume check (after an interrupted turn): all experiments below are DONE and verified —
> nothing was redone. The branch is pushed (`85304d886` = the branch tip, origin/main
> `17cf5a019` merged), the docs section is in, and the PR proposal is pending approval.
> Part A established: no run-to-run drift in 45+ runs (both binaries, 64/263/4,608 ids,
> pool on/off/miss-heavy, graphs on/off, dump-perturbed); in-process pass 2 exact ×20;
> single-expert A/B: pool vs card DIFFER (max abs 1.37e-2, mean 2.9e-3, bitwise), pool
> 8T == 1T bitwise; five suspects ruled out. Part B established: divergence from block 0
> (3.7e-5), first past 1e-3 at block 2, MoE jump at block 4, mean 0.376 by block 51
> (short file; 0.49 full file).

## Set up

- [x] Create the feature branch from a fresh `main`; confirm the knobs exist
      (`--vram-experts-mb`, `STRATA_CPU_EXPERTS`, `STRATA_C3_CUDA_GRAPHS`,
      `STRATA_CPU_PREFILL_MAX_TOKENS`) and the pack + `.scratch/cudalibs/` recipe from the
      001112 notes is usable; start `.scratch/find-notes.md`.
      Reviewer lead folded in: test the CPU-miss pool ON vs OFF first (the 001105 switch,
      `STRATA_CPU_EXPERTS=0`), and measure Part B with the pool off as well as on.
      DONE: branch mergeable on origin/main (merged again after PR #170 landed); pack
      fetched and sha256-verified; GPU free at start.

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
      0 problems; Docker compile sm_89 green (59 targets); sm_120 compile-only green;
      docs check green (7 passed); pack-compare pytest still green (20 passed).

## Part A — run-to-run

- [x] A.1: five fresh-process `--path-parity` runs on `prose-02-short.ids` with row dumps;
      compare; record the first-differing position (or escalate to full `prose-02.ids` per
      R1 if all five reproduce). SHORT-FILE RESULT: all five runs bitwise-identical, pool
      ON (`6b7facca…` ×5) and pool OFF (`b3d880b2…` ×5); in-process pass 2 bitwise ==
      pass 1 in every run. Escalated per the approved rule: full `prose-02.ids` — same
      (pool ON `dd9151cf…` ×10, OFF `baa11c89…` ×10, graphs-ON plain runs match); then one
      more prompt, the 001105 shape: a 4,608-id nine-chunk file (`prose-02-4608.ids`,
      tiled, committed) — 5 default-env runs identical (flips 14 / 12.02 / 0.2366) and 5
      both-switches runs identical (flips 17 / 10.97 / 0.2237). The drift does not show at
      any length tried in the path-parity harness.
- [x] A.2: in-process double prefill from one `reset_slot` (`--parity-prefill-twice`):
      bitwise identical in every one of the 20 dump runs (short, full, miss-heavy).
- [x] A.3: block bisect between two prefill runs — nothing to bisect: every compared pair
      is bitwise identical (within-run pass 1 vs 2, across fresh processes, both pool
      settings, both binaries including PR #169's own tree `4f55c250f`: flips 8 / 4.018 /
      0.1613 ×5, inside PR #169's measured 9→8 band). The first-differing block for A does
      not exist in this harness; the cross-LENGTH divergence (64-id vs the 263-id run's
      first 64 rows) starts after block 0 at 2e-5 — the GEMM shape's K-split, not a
      run-to-run carrier.
- [x] A.4: S1–S5 recorded with commands (docs/CASCADE3.md suspect table): S1 thread order
      ruled out (pool 8T == 1T bitwise in the single-expert A/B; settings deterministic);
      S2 eviction/promotion ruled out in this build (pass-2 state ride is exact; routing
      ids identical everywhere); S3 cuBLAS ruled out (in-process rerun exact); S4 scratch
      overread ruled out (input row exact, divergence at reduction-order scale); S5
      atomics/grouping ruled out (3 atomicAdd sites all sampler-side; combine sums in
      selection order; routing ids stable). PLUS the reviewer's single-expert A/B: the
      pool's rows DIFFER from the card's for the same expert+input (max abs 1.37e-2, mean
      2.9e-3, bitwise differ; both keep f32 h — pure dot-product reduction order), and the
      pool-vs-card split is exactly what moves near-tie picks deterministically.

## Part B — prefill vs decode

- [x] B.1: the per-block prefill-vs-decode comparison on `prose-02-short.ids`, pool ON and
      OFF (53 capture points; the docs table is the 52 block rows). Pool off: enters at
      block 0 (max 3.7e-5), first past 1e-3 at block 2, jumps through the MoE blocks
      (block 4: 0.004 → 0.14), final mean 0.376 (pool on: 0.340). Full-file table also
      measured (same shape, final mean 0.49).

## Report (and conditional fix)

- [x] Conditional fix: no ≤20-line obviously-right fix applies — the drift did not
      reproduce, and every ruled-out suspect leaves nothing to patch. The pool-vs-card
      arithmetic difference is pre-existing, deterministic, and the pool-off switches are
      already documented (PR #170's combo); making the two paths bit-equal is a design
      change, not a 20-line fix. Recorded as the follow-up candidate in the docs.
- [x] Update `docs/CASCADE3.md` under "Prefill path vs decode path": the no-drift result
      with commands, the S1–S5 outcome table, the single-expert A/B, the 52-row table, the
      cause paragraph ("not found — the five suspects ruled out; the surviving explanation
      is timing-dependent and unconfirmed"), and the not-run list.
- [x] Write the PR body: every check with command, machine and count; the not-run list
      (RTX 5060 Ti, sm_120 hardware, Metal); which Done-when lines are unticked and why.
- [x] Rebase onto `main` (merged `17cf5a019`, PR #170), clean `.scratch/` artifacts out of
      the tree, push, and open the PR with the `[Engine]` title.
