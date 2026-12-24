# Requirements: Measure What Limits the Cascade-3 Prefill Attention Kernel

Owner-approved 2026-12-23 (task 001131). Measurement only — the deliverable is numbers plus one
recommendation. No kernel change, no model download, no speedup promise. Start only when no other
task holds the shared sandbox card (RTX 4000 SFF Ada 20 GB, `sm_89`, driver 590.48.01).

## Background

Cascade-3's chunked prefill attention kernel
(`c3_gpu_attn_prefill_tiled_kernel<kQTile>`, `engine/src/cascade3/gpu/c3_gpu_engine.cu:1203-1318`,
shipped height `kC3GpuAttnPrefillBr = 4` at :1324) grows with the prompt: 18% of a 4,608-token
prefill and 64% of a 32,768-token one on this card (`docs/CASCADE3.md`, "Where prefill time goes,
by block kind"). Two readings of what limits it conflict and neither was measured:

- **Reading 1 — memory bandwidth**: the sentence "the kernel is bandwidth-bound at long context"
  in the tiling change's design (`helix-specs/design/tasks/001088_engine-cascade-3-q-tiled/design.md:61`).
- **Reading 2 — core-limited**: arithmetic from the ticket — one launch reads ~0.57 GB at position
  4,096 and ~2.18 GB at 16,384, and takes ~31 ms (docs' 185 ms per-chunk attention ÷ 6 layers) and
  ~117 ms (scaled). Both ≈ 19 GB/s against a ~280 GB/s datasheet card.

The next kernel ticket differs depending on the answer, so this ticket measures first and ships
nothing.

## User stories

1. **As the owner planning the next attention ticket**, I want a measured answer (memory vs.
   instruction/occupancy) for what limits this kernel on `sm_89`, so the next change is the right
   one of: taller tile (fewer prefix reads) / fewer instructions per key / more resident warps.
2. **As a reviewer of the docs**, I want the register table, the two per-launch profile tables and
   the exact commands in `docs/CASCADE3.md`, so the conclusion is reproducible without re-profiling.
3. **As the fork's release owner**, I want zero risk to the shipped path: the default kernel stays
   byte-for-byte identical, only `docs/CASCADE3.md` changes in the diff.

## Acceptance criteria (the ticket's "Done when")

- [AC1] **Four register rows recorded**: `ptxas --resource-usage` lines for the kernels whose names
  contain `tiled_kernelILi4E` and `tiled_kernelILi8E`, from builds at `sm_89` and `sm_120`
  (CUDA 13.0.2). The `sm_120` build is compile-only — its binary is never executed.
- [AC2] **Two profiles recorded** (nsight Compute, `-k c3_gpu_attn_prefill_tiled_kernel`):
  launch index 31 (pos 4,096, 512 tokens) and launch 39 (pos 16,384, 512 tokens), each with: time,
  SM/memory clocks, registers/thread, blocks & warps per SM and the named limiter, issue-slots-busy
  %, warps resident & eligible per scheduler, the three largest stall reasons with shares, DRAM
  GB/s and % of peak, L2 hit rate. **Or**, if counters are refused (`ERR_NVGPUCTRPERM`): the exact
  message written down (host/driver/permissions unchanged, fix requested in the report) plus the
  fallback results — source-metric run (`inst_executed`, `thread_inst_executed`,
  `memory_l2_theoretical_sectors_global`, sector=32 B, checking the 0.57/2.18 GB) and the
  throwaway twin-kernel timing (10 launches each, `cudaStreamSynchronize` before and after, every
  value given).
- [AC3] **One recommendation** per the ticket's decision table (DRAM ≥60% of peak → taller tile;
  DRAM <30% + issue ≥70% → fewer instructions; DRAM <30% + idle + few warps → more warps), or an
  explicit "the numbers do not decide" with the next measurement named if the numbers fall between
  rows.
- [AC4] **Docs**: one new section in `docs/CASCADE3.md` after "Is part of the gap architecture-forced?
  Yes — attention" (currently `docs/CASCADE3.md:981`; insert before `## Serving prefill in
  1,024-token chunks, opt-in` at :1008), holding the register table, the profile table, which
  reading holds on this card, the recommendation, and the exact commands. The diff against `main`
  contains `docs/CASCADE3.md` and nothing else.
- [AC5] **Sanity checks**: `c3_gpu_attn_prefill_cuda_test` passes (same printed maximum difference
  as an unmodified build), and the pos-16,384 launch takes 3–5× the pos-4,096 one (≈3.8× by
  arithmetic) — otherwise the wrong launch was profiled (check grid size).
- [AC6] `python3 tools/check_no_ggml.py --sources` passes (cleanroom).

## Non-goals (from the ticket)

Any kernel change; the Q8/FP8 cache kernels (`c3_gpu_engine.cu:1359+`); a served model or any pack
download; any speedup promise; profiling on the RTX 5060 Ti (`chudmax`) — an `sm_89` profile says
nothing certain about `sm_120`; Metal; KL/top-1 quality gates (no output changes — but the docs
note that the recommended follow-up change will need them).

## Report

The PR (coordinator opens it), the tool's version, what ran and what did not, and the raw `ncu`
text as attachments — **not committed** (kept under `.scratch/`, deleted at the end).

## Open Questions

1. **Raw ncu text delivery**: the branch must not commit the `.txt` reports and the coordinator
   opens the PR. Proposed: key numbers pasted into the PR body, raw files attached to the spec task
   via helix-files before the sandbox cleans up. Confirm this is the intended route.
2. If `ncu` is present in the image but cannot attach to any process at all (not just
   `ERR_NVGPUCTRPERM` on counters — e.g. injection failures under the sandbox), is silently falling
   to the step-5 fallback acceptable, with both messages recorded? Proposed: yes.
