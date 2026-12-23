# Design: Cascade-3 CUDA prefill time by block kind (measure only)

## Code map (what gets measured)

All in `engine/src/cascade3/gpu/c3_gpu_engine.cu` unless noted. `prefill_chunk` (L3920) loops
over the 52 blocks (`hybrid_override_pattern`: 23 M, 23 E, 6 `*`), each block: `rmsnorm_batch`
→ kind work → `residual_add` (L4417). Per kind:

- **Mamba-2** (L3986-4013): f32→bf16, `in_proj` cuBLAS GEMM, `conv_chunk` kernel, `dt_decay`
  kernel, **`ssm_chunk_kernel` (L1091, L4000)**, gated-norm kernel, bf16, `out_proj` GEMM.
  The SSM kernel is grid `kDInner=4096` × `kDState=128` threads with a
  `for (t = 0; t < n_tokens; ++t)` loop inside (L1102): **the recurrence is sequential in time
  within a chunk** — candidate (i) of the plain answer.
- **Attention** (L4015-4050): q/k/v GEMMs, KV append, chunked **full** causal attention over
  `[0, pos+t+1)` (`c3_gpu_launch_attn_prefill`), wo GEMM — candidate (ii). NemoChonk's
  counterpart is sparse: `nc_config.hpp:57` `dsa_topk = 2048`, `ncx_dsa_prefill.cuh:461`
  `kv_len = Sparse ? top : (pos + tok + 1)`.
- **MoE** (L4052-4414): gate GEMM + sigmoid + `moe_route_topk_kernel` → **one D2H id readback +
  `cudaStreamSynchronize`** (L4069-4072) → host buckets (t,k) slots → gather rows →
  warm-fill/res/cold split (LRU, L4144-4185) →
  (a) **router+top-k** = gate GEMM through the readback;
  (b) **expert streaming H2D** = `cudaMemcpyAsync` of `expert_bytes_` (~5.3 MiB) per cold
      expert on `h2d_stream_`, double-buffered ping-pong with `ev_copy_done_`/`ev_comp_done_`
      (L4319-4327, L4351-4368) — overlaps compute, so copy time is *not additive*;
  (c) **resident-expert GEMMs** = per group dequant (`c3_q4g32_cuda_dequant_bf16`) + 2 cuBLAS
      BF16 GEMMs (L4248-4314) — note resident experts **re-dequant every chunk**;
  plus shared-expert GEMM pair + combine (L4369-4413).

Counters already in the engine: `perf_.expert_hits / expert_misses / h2d_bytes`
(`c3_gpu_engine.hpp:287-289`), cleared per request; per-chunk deltas give traffic + hit rate.
Per-chunk wall time: the serve's `PP` lines (`c3_main.cpp:4923-4930`) give cumulative ms per
chunk → per-chunk tok/s for the curve.

## Key discovery: the chunk knob is compile-time, three constants deep

- `kC3ServePrefillChunk = 512` (`c3_main.cpp:2368`), `kC3GpuPrefillMaxTokens = 512`
  (`c3_gpu_engine.hpp:563`, scratch sized once in init for exactly this many tokens;
  budget 192 MiB / 338,788 B per token would allow 594), and the serve loop clips every chunk
  to the 1,024-token checkpoint grid (`c3_main.cpp:2874`). Effective serve chunk =
  min(512, 512, 1,024) = **512**; no env var or CLI flag exists.
- The Metal engine's serve uses `prefill_chunk = 1024` (`c3_metal_engine.hpp:193`) — 512 is a
  CUDA-side choice, not a law of the arch.
- Testing 1,024 through the serve road needs two local constant patches; 2,048 needs a third
  (the checkpoint grid, `kC3CheckpointGrid = 1024`). All uncommitted, reverted after.

## Instrumentation (uncommitted local patch)

An env-gated CUDA-event profiler in `c3_gpu_engine.cu`, `STRATA_C3_BLOCK_PROF=1`, same status
as the host-sync ticket's `STRATA_C3_SYNC_PROF` patch (~80-120 lines, default off):

- One `cudaEvent_t` pair per measured segment, preallocated per block instance per chunk,
  recorded on the caller's stream; after the chunk's `cudaStreamSynchronize` (the readback
  barrier already syncs; add one at chunk end), walk event pairs and emit one stderr line per
  chunk: `[c3] blkprof chunk=<i> n=<C> mamba_ms=... moe_router_ms=... moe_h2d_ms=...
  moe_resgemm_ms=... moe_shared_ms=... attn_ms=... idle_ms=... hit=... miss=...
  h2d_gib=...` (per-kind ms summed over the chunk's block instances; also one per-chunk line
  is enough — per-block detail stays in memory, only sums print).
- MoE sub-segments: router (gate GEMM → top-k kernel end), post-routing (first post-bucketing
  enqueue → combine end). The host's bucketing gap lands *between* segments; report
  `idle_ms` = chunk wall (first enqueue → last event) − sum of segments, so the
  bucketing/wake gap is visible and attributed, per the host-sync ticket's finding (~23 ms per
  readback, drain not idle).
- H2D streaming: event pairs recorded on `h2d_stream_` around each cold copy; report the sum
  of copy durations separately (`moe_h2d_ms`) with the overlap caveat (it overlaps (c), so
  shares may not add to 100%; also report the compute-stream's wait-on-copy time if wanted).
- Tier-growth marker: the KV tier ladder grows 16K→32K mid-prompt on the 32,768 run; the
  growth happens between chunks, is not block work, and the pool re-pooling after it (PR #180
  shape) re-streams hot experts — print a marker line and exclude it from shares, but report
  it (the curve should show the step; that is real serving behavior, not an anomaly).
- Counter deltas: `perf_.expert_hits/misses/h2d_bytes` read per chunk → GiB streamed and hit
  rate per chunk.

Build/run recipe (policy §5, from the 001116 ticket): compile inside
`docker run --rm -v /home/retro/work/Strata:/w -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04`
with `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja
-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`; copy the binary plus
`libcudart/libcublas/libcublasLt/libstdc++` into `.scratch/cudalibs/`; run on the host with
`LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 ./.scratch/cudalibs/strata-cascade3 ...`.
`docker run --gpus all` fails under rootless Docker; `/dev/nvidia0` is direct on the host.

## Run matrix

Driver + parsers under `.scratch/ppprof/` (reuse the 001116 syncprof driver shape: nvidia-smi
gate per run, watchdog, READY→final-PP window). Pack
`cascade3-q4g32-bf16trunk.c3q` (19.51 GiB, sha256 `7078e81d…d6b09`, HF
`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`) — locate or download; the pinned
store needs ~19.5 GiB RAM. Every run: fresh process (cold pool),
`STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0 STRATA_C3_BLOCK_PROF=1`, stdin
`GEN 1 seed=77 <ids>`, three runs per configuration, all numbers into CSV/JSON under
`.scratch/ppprof/`.

- **A. 4,608-token LCG prompt** (engine's parity-LCG recipe, `c3_main.cpp:3031`, generator in
  `.scratch/ppprof/gen_ids.py`): 9 chunks → tables for chunk 1 and chunk 9.
- **B. 32,768-token LCG prompt**: 64 chunks → last-chunk table + the curve (PP-line parse +
  per-kind sums per chunk; the tier growth at 16K marked).
- **C. Room-limited**: `vram_hog 0 4096 3600` (build `nvcc -O1 vram_hog.cu -o vram_hog`; holds
  ~4 GiB so the 20 GB card plans like 16 GB), repeat A, 3 runs → traffic/hit-rate table; kill
  only the hog we started.
- **D. Knob**: stock 512 vs patched 1,024 (vs 2,048 if pursued): A's prompt, 3 runs each;
  record the plan line's pool size each time (bigger scratch takes pool slots — NemoChonk's
  measured trade-off on this card class); revert all constant patches after.

## The three NemoChonk readings (static analysis — mark as such)

Facts to read and cite in the docs paragraphs (guideline 6a: rewrite for Cascade-3, copy
nothing; the cleanroom rule holds):

1. **Grouped MoE prefill on tensor cores.** The task names `ncx_iq_experts.cuh`; the files
   actually present are `ncx/ncx_expert_grouped.inc` (TF32 mma grouped by expert), 
   `ncx_expert_grouped_i8.inc` (INT8 mma.sync m16n8k32, sm_80+) and `ncx_oldtc_experts.cuh`
   (FP16 wmma, Turing/Volta) — flag the name correction in the docs paragraph. The arch table
   (`ncx_arch.hpp`) sets `grouped_prefill = true` for ADA with measured claims on the class:
   3090 4096-token prefill 745 → 1,192 tok/s (tmax 1024), "PCIe bound after that"; DGX Spark
   181 → 884. Cascade-3's equivalent today: per-group cuBLAS BF16 GEMMs **after a dequant pass
   per resident group per chunk** — the grouped path would replace both; the (c) share plus
   the dequant share sizes the ceiling.
2. **Prefill chunk auto-scaling by VRAM headroom.** NemoChonk: per-class `default_tmax`
   (ADA 2,048; BW-small 2,048 with "prefill 32K +15%, decode -2%" on the 5060 Ti; ≤12 GiB
   1,024) plus a plan-time clamp ladder when the plan is tight (`ncx_main.cu:1529-1553`:
   auto Q8_0 KV → Tmax→512 → auto Q4_0 KV → Tmax→256) and the pp path default
   `NCX_PP_CHUNK=4096` on NVIDIA pool cards. Cascade-3: one fixed 512 with no headroom
   coupling; the knob result (D) plus the curve sizes what a bigger/auto chunk could recover.
3. **Borrowing hot expert slots for prefill staging ("[pp-pool]").** `ncx_main.cu:522-545`,
   `2697`, `2886-2957`: for a prefill, NemoChonk evicts the coldest hot slots and carves the
   big-chunk row scratch from their VRAM, so every streamed expert serves pp_max (4,096) rows
   not Tmax; the first decode step restores the same slots. Cascade-3's row scratch is
   allocated once at init (86.7 MiB) and its pool never shrinks for it — the equivalent is
   absent; the room-limited run (C) shows how much prefill time sits in the small-scratch/
   many-chunks shape on a 16 GB-like pool.

## The plain answer, and how the numbers decide it

- **Mamba-2 sequential scan**: share of prefill + flat-with-position behavior from the curve
  decide it. If Mamba-2 is a large share and its per-chunk ms is ~linear in chunk length with
  poor per-token throughput at 512, the *kernel* (not the architecture) is the gap — the
  reference formulation (`mamba_chunk_scan_combined`, chunk 128, `docs/CASCADE3.md` L67)
  parallelizes over time, and NemoChonk's recurrence prefill uses the same trick in its own
  dialect (`gdp_wy`: chunked WY prefill via strided GEMM, `ncx_arch.hpp:94`), so "forced" is
  expected to be **rejected** — the write-up says so with the share as the ceiling.
- **Full attention vs sparse top-2048**: the attention share's growth with position (chunk 9
  vs last chunk) sizes it. If it is a large share at 32,768, that part **is** architecture
  (the model has 6 full-attention blocks, no DSA indexer; making it sparse changes outputs,
  i.e. a different model) — say so plainly; if small, say the gap is not there.
- The MoE shares (router/H2D/resident-GEMM) plus `idle_ms` carry the rest; rank follow-ups by
  measured share.

## Deliverable shape

`docs/CASCADE3.md`, new section "Where prefill time goes" after "Host syncs in prefill",
before "Status", ≤120 changed lines total: machine + commands (~10), table 1 per-kind shares
for chunk 1 / chunk 9 / last chunk (~12), table 2 traffic per chunk stock vs room-limited
(~8), curve table (selected chunks) + which-kind-grows line (~12), knob result (~8), three
paragraphs (~18), plain answer (~8), ranked ≤3 follow-ups each with attacked share, no speed
promise (~8), not-run list (~3). Keep the fork's docs style: plain words, measured numbers
with their machine, no claims without a measurement.

## Notes for future agents (learnings)

- The engine clears `perf_` per request; per-chunk deltas must be read inside the patched
  `prefill_chunk`, not from the serve's `[c3] perf` line (that one is per request).
- Host timers measure drain, not GPU work — that is why this ticket uses CUDA events; the
  host-sync ticket's numbers (94% blocked, GPU 98-99% busy) are the calibration point.
- `.scratch/` is gitignored and gets cleaned between sessions: every recipe a ticket needs
  (LCG generator, driver, patch) must be recreated from the repo or the spec, and the
  generator's command recorded in the docs so the next ticket can reproduce it.
- The parity-LCG recipe is in the engine (`c3_main.cpp:3031`); uniform ids over the vocab
  route experts near-uniformly — label the prompt shape when reporting hit rates.
- Rebase onto `main` before the PR and name the commit; the KV fix (#180) is the reason
  32,768-token runs work at all.

## Implementation results (2026-12-23)

Everything measured; headline numbers (medians of 3, sandbox Ada, pack sha256 7078e81d…d6b09):

- Profiler overhead: unset 5,072/5,103/5,082 ms vs set 5,173/5,144/5,155 ms on the 4,608 prompt
  = **+1.4%** (under the reviewer's 2% gate — no caveat needed next to tables).
- 4,608 (chunk 512): 5,082 ms ≈ 907 tok/s. Whole-prompt shares: resident GEMMs 57%
  (chunk 1 alone is 90% — the pool cold fill, 12.33 GiB at a 5.5% hit rate), attention 18%,
  Mamba-2 15%. Idle (routing wake + bucketing) 7.6-10 ms/chunk (1-2%).
- 32,768: 69,656 ms ≈ 470 tok/s; **attention 64% of the whole prefill** (80% of the last chunk,
  linear in position: 35 ms/chunk at pos 1,024 → 1,376 at 32,768); Mamba-2 flat 85-91 ms/chunk.
- Room-limited (`vram_hog 0 4096 3600`, 15,369 of 20,475 MiB free, pool 1,784 slots vs 2,592):
  654-671 tok/s (−28%), steady hit rate 70% vs 92-95%, 41.7 GiB streamed vs 18.1.
- Knob (constants patched locally, reverted): chunk 1,024 → 980 tok/s at 4,608 (+9.6%) and
  528.7 at 32,768 (+12.4%), pool 2,510 slots (−82). Timeouts: 300 s (4,608), 600 s (32,768),
  sized from smoke runs (20 s / 83 s wall incl. load).
- Plain answer: attention is the architecture-forced part (no DSA in the model; NemoChonk's is
  sparse top-2048). The Mamba-2 sequential scan is a kernel-design gap, not forced (reference
  chunk-128 scan / NemoChonk `gdp_wy` parallelize over time); its ceiling is 8-15%.

Patch shape that worked: static function-locals + a `bp_flush` lambda inside `prefill_chunk`
(178 added lines, env-gated `STRATA_C3_BLOCK_PROF=1`, events per segment, flush at next chunk's
start + at the tail syncs). Watch out: `cudaEventElapsedTime` takes `float*` (not double);
venv cmake inside the container must be the real ELF at
`.venv/lib/python3.13/site-packages/cmake/data/bin/cmake` (the bin shim's shebang does not
resolve there); `docker run` twice can silently double-launch background jobs — check
`nvidia-smi --query-compute-apps` before assuming.
