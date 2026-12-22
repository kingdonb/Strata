# Implementation Tasks: Cascade-3: find why chunked prefill does not repeat run to run, and where it departs from decode

## Set up

- [~] Create the feature branch from a fresh `main`; confirm the knobs exist
      (`--vram-experts-mb`, `STRATA_CPU_EXPERTS`, `STRATA_C3_CUDA_GRAPHS`,
      `STRATA_CPU_PREFILL_MAX_TOKENS`) and the pack + `.scratch/cudalibs/` recipe from the
      001112 notes is usable; start `.scratch/find-notes.md`.
      Reviewer lead folded in: test the CPU-miss pool ON vs OFF first (the 001105 switch,
      `STRATA_CPU_EXPERTS=0`), and measure Part B with the pool off as well as on.
- [ ] Docker build (sm_89) of the unmodified tree; run `--path-parity` on
      `prose-02-short.ids` once to confirm the baseline shape prints and the run completes.

## Capture plumbing (parity-only)

- [ ] Add `C3BlockCapture` + the null-gated capture hooks in `prefill_chunk` and
      `decode_step_impl_` (rows per block; routing ids at each MoE block's readback), armed
      only by the parity paths; `metal/` untouched.
- [ ] Add `--parity-dump-dir`, `--parity-prefill-twice`, `--parity-blocks` to `--path-parity`
      (validation: parity-mode-only, GPU-only, bf16-only); keep the existing report output
      unchanged; print each dump's sha256.
- [ ] Add `tools/cascade3_block_compare.py` (rows compare, per-block table, routes compare)
      and `tools/test_cascade3_block_compare.py`; run the pytest green.
- [ ] CPU build + ctest green (count reported); `python3 tools/check_no_ggml.py --sources`
      → 0 problems; Docker compile sm_89 + sm_120 compile-only.

## Part A — run-to-run (in this order)

- [ ] A.1: five fresh-process `--path-parity` runs on `prose-02-short.ids` with row dumps;
      compare; record the first-differing position (or escalate to full `prose-02.ids` per R1
      if all five reproduce).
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
