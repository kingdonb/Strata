# Requirements: Cascade-3 CUDA Graph Capture for Decode Dense Subgraphs

## Problem

One `decode_step` on the CUDA engine enqueues roughly 300 kernels/memcpys/cuBLAS calls
per token (52 blocks: 23 Mamba-2, 23 MoE, 6 attention, plus the tail). On a modern card
the GEMVs are small and the GPU finishes each launch faster than the host can enqueue
the next one, so the decode loop is host-launch-bound. The 23 MoE routing syncs per
token stay (the host needs the expert ids to drive the LRU cache); everything BETWEEN
two consecutive syncs is a fixed launch sequence whose only per-token variation is a
handful of scalars (token id, kv_pos) — exactly the shape CUDA Graphs remove.

## Goal

Capture the static dense/Mamba-2/attention/tail segments between the MoE routing syncs
as CUDA Graphs and replay them with `cudaGraphLaunch`, keeping every dynamic decision
(expert cache, miss copies, CPU-miss dispatch) outside the graphs. Opt-out via
`STRATA_C3_CUDA_GRAPHS=0` restores today's exact path for debugging and parity.

Baseline: fork `main` at `03e62b8a9` — Waves 1-3 (on-GPU sampling #141, float4 Mamba-2
#142, fused dual-RMSNorm + batched Q4G32 #147) are already landed.

## User stories

1. **Interactive user (GPU serve):** my token stream arrives faster — the per-token
   host launch overhead between the (unchanged) routing syncs collapses into ~24 graph
   launches — with byte-identical outputs to today.
2. **Developer / debugger:** I set `STRATA_C3_CUDA_GRAPHS=0` and get exactly today's
   launch-by-launch path (bitwise), so any misbehaviour can be bisected to graphs vs
   kernels.
3. **Engine maintainer:** the change adds no meaningful VRAM (graph metadata + a small
   cuBLAS capture workspace only), touches only the decode path, degrades gracefully
   (any capture failure logs once and falls back to the uncaptured path for the run —
   a request never fails because of graphs), and ships with a parity mode that proves
   graphs-on ≡ graphs-off.

## Acceptance criteria

- **AC1 — segmentation:** with graphs enabled, one greedy decode step issues ~1 scalar
  H2D + ≤24 `cudaGraphLaunch` calls (23 segments + tail) plus the unchanged dynamic
  expert section between syncs; the number of syncs per token is unchanged (23 MoE + 1
  tail).
- **AC2 — opt-out is exact:** `STRATA_C3_CUDA_GRAPHS=0` produces today's launch
  sequence unchanged (same kernels, same grids, same args — bitwise-identical outputs).
  The env parses like `c3_parse_cpu_experts_env` (unset/'' → on, `0/off/false/no` →
  off, `1/on` → on, garbage → on); the serve startup logs the state once.
- **AC3 — parity:** a new `--graphs-parity N` mode in `strata-cascade3` runs the same
  N-token greedy decode twice (graphs forced on, then forced off) and reports the token
  streams, final hidden state and logits comparison; expected bitwise-identical (the
  captured kernels are the same kernels with the same arguments). Any tolerance-level
  difference found must be reported in the PR, never papered over.
- **AC4 — no recapture as kv_pos advances:** the per-token scalars (token id, pos,
  cache_pos) live in one small device block updated by a single tiny H2D
  `cudaMemcpyAsync` before the first segment launch. Recapture happens only on: a
  slot's first use, a KV-tier growth (device pointers/capacity change), or
  destroy/re-init. The attention split kernel is captured once with the max split grid
  (32) and reads `n_splits` from the device block (idle blocks exit early; the reduce
  reads only the valid splits), so the captured reduction matches the uncaptured path
  bit for bit.
- **AC5 — graceful fallback:** any capture/instantiate failure logs once
  (`[c3] graphs: ...`) and permanently falls back to the uncaptured path for that
  engine run, mid-step if needed (the failing segment re-runs uncaptured). Requests
  never fail and outputs never change because of graphs.
- **AC6 — nothing else changes:** `prefill_chunk`, snapshot save/restore,
  `debug_read_hidden` (d_x_ contract), the LRU/miss semantics, the sampled path's -1
  fallback to the exact host sampler, and CPU-miss mode (the x_norm piggyback becomes a
  static memcpy node inside the segment graphs) all behave as today.
- **AC7 — VRAM:** the only new device memory is graph metadata, one 16-byte scalar
  block (+ pinned twin), and a pre-allocated cuBLAS capture workspace ≤ 4 MiB.
- **AC8 — validation on the sandbox GPU (RTX 4000 SFF Ada, sm_89):** cascade3 ctest
  suite green (GPU tests run on the host with the documented LD_LIBRARY_PATH pattern,
  every GPU command wrapped in `timeout`), `python3 tools/check_no_ggml.py --sources`
  clean, Docker CUDA compile clean for `sm_89` (and `sm_120` release-shape check), one
  `--graphs-parity` run and ONE smoke tok/s comparison (graphs on vs off) with the
  measured numbers reported in the PR. Official benchmarks stay on `chudmax` (out of
  scope here).
- **AC9 — docs:** `docs/CASCADE3.md` gains a short "Serving it: CUDA Graphs on the
  decode loop" section (what is captured, what stays outside, the env var, the parity
  mode) in the repo's plain-words style.

## Non-goals

- No changes to `prefill_chunk` (chunks amortize launches already), the Metal path, the
  CPU references, or the serve protocol.
- No new tunables beyond the one env var; no benchmark-sweep tooling.

## Open Questions

1. **Default-on rollout:** the request says opt-out (`STRATA_C3_CUDA_GRAPHS=0`), so the
   plan lands graphs **default-on**. Given the fork's release-cadence policy
   (perf features only ship broadly after live verification), should this PR instead
   land **default-off** with a documented follow-up flip after `chudmax` verification?
   The spec assumes default-on as written.
2. **Split-kernel handling:** the design keeps the 6 attention layers inside the graphs
   by capturing the split kernel with the max grid (32 splits, idle blocks exit early)
   and reading `n_splits` from device memory — this preserves the uncaptured path's
   exact reduction order (bitwise parity) and avoids up to 32 graph variants per
   attention segment. The original note offered bucketing `{1,4,16,32}` (which changes
   the reduction order) or `cudaGraphExecKernelNodeSetParams` updates as alternatives.
   Confirm the max-grid approach is acceptable.
3. **Sampled tail placement:** the three on-GPU sampler kernels take `params`/`u` by
   value, so the plan launches them OUTSIDE the tail graph (3 extra launches per
   sampled token, after the lm_head node, before the existing sync) instead of adding
   device-side u/params kernel variants. Acceptable, or should device-side sampling
   params be in scope now?
