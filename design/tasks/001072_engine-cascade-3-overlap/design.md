# Design: Overlap Decode MoE Miss H2D With Hits and Shared Expert

## Current flow (`engine/src/cascade3/gpu/c3_gpu_engine.cu`, `decode_step()` `BlockKind::MOE`, L1435-1504)

1. `d_x_bf16_` staging, gate GEMV, sigmoid, `c3_moe_route_topk_kernel` (biased top-6; the
   kernel's `chosen` bitmask guarantees **6 distinct ids** — `moe/c3_moe_cuda.cuh` L127-151).
2. One D2H readback of the ids into `h_stage_[0..5]` + `cudaStreamSynchronize(stream)` — the
   block's only sync (L1448-1451). After it, the main stream is empty: every prior block's
   compute is complete.
3. `for k in 0..5` in selection order: `lru_.acquire(gid)` (hit: bump recency; miss: take an
   empty-then-LRU slot), and **on a miss a `cudaMemcpyAsync` onto the main compute stream
   right before that expert's up/relu2/down chain** (L1462-1464). A miss's copy is
   stream-ordered ahead of every later GEMV, so hits and the shared expert idle behind PCIe.
4. Shared expert GEMV pair, then `c3_gpu_launch_moe_combine` (sums the six per-k rows in
   fixed order + shared, unchanged by any reorder of *when* rows are written).

## Target flow

After the (unchanged) readback + sync, split by pool size:

- **`lru_.capacity() < E::kTopK` (6) → today's sequential loop verbatim.** Rationale: with
  capacity ≥ 6 every upfront acquire provably succeeds (pinned slots during the pass are only
  this token's — hits by gid, earlier misses by slot — so unpinned slots
  `capacity − h − j ≥ 6 − h − j ≥ 1` remain for every remaining miss). With capacity < 6 some
  acquire can fail, and an acquired-but-not-copied slot is a lie in the LRU (`slot_of` says
  resident, bytes are still the evicted expert's) with no undo — so no partial overlap is
  attempted there. Pool = 0 keeps erroring exactly as today (AC6).

- **Overlap path (capacity ≥ 6):**
  1. **Partition**: `gids[k] = expert_gid(e_i − 1, h_stage_[k])`; classify each k by
     `lru_.slot_of(gid) >= 0` (pre-step residency; `slot_of` does not bump recency). Ids are
     distinct, so no dedupe logic is needed.
  2. **Upfront acquisition**: pin every hit gid (`lru_.pin`), then acquire every miss in k
     order and pin its acquired slot (`lru_.pin_slot`); keep the existing
     `if (acq.slot < 0) return cudaErrorInvalidValue;` guard (unreachable here, same as
     today's). Then unpin everything pinned in this pass — pins only guard the acquisition
     pass; the next LRU mutation happens only after the *next* MoE block's routing sync,
     which transitively drains every copy and compute enqueued here (see safety below).
  3. **Counters**: per k, hit → `++perf_.expert_hits`; miss → `++perf_.expert_misses`,
     `perf_.h2d_bytes += expert_bytes_`. Totals equal today's (6 acquires' worth, hit/miss by
     pre-step residency, one copy per missed gid).
  4. **Kick PCIe**: for the first `min(M, 2)` misses (k order), `cudaMemcpyAsync` into each
     miss's acquired pool slot on `h2d_stream_`, then `cudaEventRecord(ev_copy_done_[m & 1],
     h2d_stream_)`.
  5. **Hits + shared on the main stream**: run every hit's per-k chain (the existing per-k
     body verbatim — BF16 cuBLAS GEMV pair or Q4G32 warp-per-row GEMV pair, reading the same
     `d_x_bf16_`/`d_x_norm_` staged before the loop) writing `d_moe_obuf_ + k * d_model`,
     then the shared expert GEMV pair (unchanged). PCIe moves the first misses underneath.
  6. **Miss loop** (m = 0..M−1 in k order): `cudaStreamWaitEvent(stream, ev_copy_done_[m & 1])`,
     run the same per-k body for that k (same original obuf row), then if `m + 2 < M`, kick
     miss m+2's copy on `h2d_stream_` and `cudaEventRecord(ev_copy_done_[m & 1], h2d_stream_)`.
     The record is enqueued after this iteration's wait — host enqueue order pins each wait
     to its own copy's record (`cudaStreamWaitEvent` binds to the most recent record at call
     time). This is `prefill_chunk`'s cold-group pattern (L1851-1902) minus the
     `ev_comp_done_` scratch-reuse wait, because pool slots are disjoint.
  7. **Combine** (unchanged).

Zero misses → step 4/6 are no-ops, behavior identical to today. One or two misses (the warm
steady state) are fully hidden under the hits + shared compute.

### Key decisions

- **D1 — Misses land in pool slots, not `d_prefill_scratch_`.** Preserves today's LRU
  dynamics (a decoded miss stays resident for later tokens; prefill's scratch path
  deliberately never installs, which would thrash a multi-turn decode workload) and keeps
  "zero extra VRAM" trivially true. `d_prefill_scratch_` stays prefill-only.
- **D2 — Pins make the upfront pass airtight.** `pin`/`unpin` already exist and are covered
  by `c3_gpu_lru_test` (pinned slots are skipped by both the empty-slot choice and eviction).
  Hit pins implement "never evict this token's hits"; miss-slot pins implement "never
  relabel a slot an in-flight copy targets". All host-side vector writes, dropped before any
  device work reads them.
- **D3 — Wholesale regime split instead of per-miss fallback.** A per-miss scratch fallback
  would share the `ev_copy_done_` ping-pong with pooled copies, and unwinding into the
  legacy loop after a failed acquire is unsafe (acquired-but-uncopied slots). The capacity ≥ 6
  precondition makes failure unreachable; below it, today's code runs unchanged.
- **D4 — No new events/syncs.** Two `ev_copy_done_` events suffice for any M ≤ 6 with the
  wait-before-re-record order; no `ev_comp_done_` use in decode (no shared scratch).

### Bitwise-identity argument (AC2)

Each (k, expert) chain — copy bytes → up GEMV → squ-relu → down GEMV into obuf row k — runs
on the same weight bytes (pool slot content is identical to what today's copy would leave),
the same inputs (`d_x_bf16_` / `d_x_norm_`, written before the loop and untouched by the
reorder; phase 2 writes only `d_moe_h_*`, `d_moe_obuf_` rows, `d_moe_shared_`), and the same
kernels in the same order. `d_moe_h_`/`d_moe_h_bf16_` scratch reuse is serialized on the main
stream exactly as today. The combine kernel reads all six rows + shared after all writes
(stream-ordered), in its fixed order → identical bits.

### Cross-step safety (why no extra syncs)

Every H2D copy into a pool slot is paired with a main-stream event-wait before the compute
that reads it, and the next host-side LRU mutation can only run after a routing/logits sync
that waits for all main-stream work — hence transitively for every prior copy. Within the
step, each miss owns a distinct slot (distinct acquisitions never alias; pins prevent
relabeling). Prefill→decode handoff is safe for the same reason: prefill's last cold copies
all have paired computes that the next decode routing sync drains.

## Learnings (for the implementing agent)

- The route kernel (`moe/c3_moe_cuda.cuh` L118-162) picks 6 distinct ids via a `chosen`
  bitmask — no duplicate-gid handling is needed anywhere in the partition.
- `C3GpuExpertLru` (`gpu/c3_gpu_engine.hpp` L144-260): `acquire` = hit (bump) or
  empty-then-LRU miss install (pushed to MRU); `pin`/`pin_slot` are skipped by eviction and
  by the empty-slot choice; `slot_of` is a non-bumping lookup; `pin` on a non-resident gid is
  a no-op — so pin hits *before* acquiring misses, and pin miss *slots* right after acquire.
- The prefill overlap pattern to mirror is `prefill_chunk` L1759-1902 (classify → kick ≤2 →
  hits → ping-pong loop with interleaved copy kicks + `ev_comp_done_` scratch guard). Decode
  needs the same shape minus the scratch guard.
- `h_stage_` is `int[top_k + 1]`: ids at [0..5], the argmax tail reuses only [6] — the
  partition can read `h_stage_` freely before the tail.
- Every MoE block syncs at its id readback, which empties the main stream — that property is
  what makes the upfront-acquire + async-copy scheme safe without new events. Keep it intact.
- Validation commands (from task 001066's run): standalone build
  `cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest
  --test-dir build-cascade3 --output-on-failure`; CUDA build
  `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<arch>` (release script
  `tools/fork/cascade3_release.sh` uses the `nvidia/cuda:13.0.2-devel-ubuntu24.04` podman
  image, archs `75;80;86;89;120`; local RTX 4000 Ada = 89). `tools/check` builds the *main*
  engine, not this tree — validate cascade3 with its own cmake invocation.
- Sandbox facts: driver 590.48.01 + RTX 4000 SFF Ada (20 GB) present, **no nvcc**
  (`/usr/local` has no cuda toolkit) as of 2026-12-21; `/tmp` is scratch that may vanish;
  `python3` is 3.13 without pip (venv bootstrap per `docs/ENVIRONMENT.md`).
- This repo's rules that bite: whole `python tools/check` before the merge run; PR title
  prefixed `[Engine]`; PR template `.github/pull_request_template.md` filled verbatim and in
  order; never claim hardware tests without verifiable output tied to commit SHAs; keep the
  PR Draft if a touched backend was not built/run; `python tools/check_no_ggml.py --sources`
  for cleanliness. This fork targets `kingdonb/Strata` only — never upstream `Niko1221/Strata`.

## File Change Set

1. `engine/src/cascade3/gpu/c3_gpu_engine.cu` — `decode_step()` `BlockKind::MOE` branch:
   partition + upfront pinned acquisition + counters; regime split at
   `lru_.capacity() < E::kTopK`; overlap choreography (kick ≤2 → hits + shared → miss loop
   with interleaved copy kicks); legacy loop preserved verbatim below the threshold.
2. Same file — top comment block (the `'E'` bullet, L17-27; the "every memcpy names the
   caller's stream" sentence, L31-34) updated to describe the two-stream decode flow.

Nothing else. No `.hpp`, no CMake, no tests files, no docs, no serve changes.
