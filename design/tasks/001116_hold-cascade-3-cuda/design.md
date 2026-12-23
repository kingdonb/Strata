# Design: Cascade-3 CUDA: measure and remove prefill host sync stalls

## What the code does today (static audit)

All paths here are `engine/src/cascade3/gpu/c3_gpu_engine.cu` at fork `main` (`78b1b5539`).
The arch is 52 blocks (23 Mamba-2, 23 MoE, 6 attention, `c3_config.hpp:187`); 128 routed
experts × top-6 per MoE block; serve prefill chunk = 512 tokens (`c3_main.cpp`
`kC3ServePrefillChunk`), engine cap also 512 (`kC3GpuPrefillMaxTokens`).

The 20 real sync call sites (grep's 22 hits include two comment lines at L63 and L4128):

| Line | Function | Fires during the measured prefill? |
|---|---|---|
| 2718 | `preload_expert_vram` | no (load-time preloads) |
| 2751 | `save_slot_states` | yes ×1 (interior checkpoint at grid 4096) |
| 2769 | `restore_slot_states` | no (ring/host-snap restore only) |
| 2801 | `save_slot_states_host` | no (host-snapshot path) |
| 2820 | `restore_slot_states_host` | no |
| 2918 | `ensure_kv_capacity_` | yes ×1 (first chunk's cold KV growth) |
| 3004 | `save_slot_kv_prefix` | yes ×1 (interior checkpoint) |
| 3041 | `restore_slot_kv_prefix` | no |
| 3716 | `decode_step_impl_` expert-ids readback | no (decode) |
| 3754/3760/3765 | `decode_step_impl_` tail readbacks | no (decode) |
| **3980** | **`prefill_chunk` MoE routing-ids readback** | **yes ×207 (23 blocks × 9 chunks)** |
| 4296 | `prefill_chunk` light-group `ev_cpu_xn_` wait | no (hybrid disabled by `STRATA_CPU_PREFILL_MAX_TOKENS=0`) |
| 4358/4364 | `prefill_chunk` sampled tail (+ rare −1 fallback) | no (greedy run; 1 if the request samples) |
| **4372** | **`prefill_chunk` greedy tail argmax readback** | **yes ×1 (last chunk only)** |
| 4405 | `prefill_chunk_rows` tail (parity/logits-dump road) | no (not the serve road) |
| 4416/4434 | `debug_read_hidden` / `debug_read_states` | no (debug) |

Key structural facts found while reading (verified, not guessed):

- Intermediate chunks never run the tail: the serve passes `need_logits = last`
  (`c3_main.cpp:4614`), and `prefill_chunk` returns at the `!need_logits` early-out (L4332)
  before the final-norm/lm_head/argmax tail. So there is exactly **one tail sync per prefill**,
  not one per chunk.
- Expected in-window count for one cold greedy 4,608-token serve prefill:
  207 routing + 1 tail + 1 KV growth + 2 checkpoint = **211 syncs** (the end-of-prompt
  checkpoint save adds 2 more after the last PP line — out of window).
- Upstream fix (b) (argmax piggyback) is already the shape here: the tail does copy + sync in one
  round trip (L4370-4372), and `read_argmax_one`-style second round trips do not exist in prefill.
- The heavy-cold expert streaming is already event-ordered (`cudaStreamWaitEvent` /
  `cudaEventRecord` ping-pong on `h2d_stream_`, L4264-4274) — no host syncs there.
- The dominant suspect is the **207 routing readbacks**: each sync is the minimal wait (gate GEMM →
  sigmoid → top-k → 12 KB D2H for this block), but after the copy the GPU idles while the host
  wakes, buckets 3,072 (t,k) slots into expert groups, builds `h_perm`/`h_perm_inv`, makes the
  LRU/admission decisions, and re-enqueues the MoE work. `docs/CASCADE3.md` (CUDA-graphs section)
  already records that these routing syncs are structural to the host-side expert-cache decisions.
- "The pool off" in the Done-when means the CPU-miss pool (`STRATA_CPU_EXPERTS=0`), **not**
  `--vram-experts-mb 0`: prefill refuses to run with an empty VRAM expert pool
  (`resident_slots_ <= 0` returns `cudaErrorInvalidValue`, L4038).

## Part 1 measured outcome (2026-12-23, sandbox RTX 4000 SFF Ada)

Full write-up with commands, pack hash and per-run tables: `Strata/.scratch/syncprof/results.md`.
Five cold runs of the 4,608-token LCG prompt (`STRATA_CPU_EXPERTS=0
STRATA_CPU_PREFILL_MAX_TOKENS=0`, fresh process per run): prefill 5133-5149 ms, blocked in
syncs 4808-4851 ms (93.7-94.2%). The 207 routing readbacks are 99.6% of the blocked time
(~23.2 ms each); the tail argmax is one 14-15 ms sync; one interior-checkpoint save (11.3-11.6
ms) sits in-window; the end-checkpoint save (0.35 ms) lands after the final PP line.

Static-audit corrections the measurement produced:
- `ensure_kv_capacity_` never fires for this prompt (the KV tier is sized at load) — 0 syncs,
  not 1-3.
- The serve's checkpoints save states only (`save_slot_states` ×2 per prefill: interior at the
  4096 grid + end-of-prompt); `save_slot_kv_prefix` does not fire on the serve road.
- The engine runs one warmup decode step at boot (23 `decode_expert_ids` + 1 tail sync) —
  before `READY`, excluded from the window.

Gate reading: the raw ratio (94%) formally opens Part 2, but `nvidia-smi` at 200 ms resolution
shows 98-99% SM utilization for the whole window — the blocked time is productive drain
(compute + 17.5 GiB of cold-expert streaming at 85.1% hit rate). The removable fraction is
bounded at ~1-2%, under the 3% gate. Recommended outcome: close with the numbers, no code
change; the maintainer reading the gate on the raw ratio instead would find Part 2's realistic
removals already gone (upstream's two tricks have no target here — see the upstream section).

## Upstream diff read (`git show 421e3dc85`)

Upstream's (a) — host syncs between chunks replaced by cross-device stream events — maps here only
to the interior-checkpoint saves (2 syncs per prefill, tiny). Upstream's (b) — argmax piggyback —
is already present. So the directly transferable part is small; the Cascade-3-specific stall is the
per-block routing readback, and that one cannot simply be deleted (the host needs the ids to
bucket). The realistic shape is to **keep the GPU fed across the sync**.

## Part 1 design (measurement)

- **Instrumentation.** An env-gated sync profiler in `c3_gpu_engine.cu`:
  `STRATA_C3_SYNC_PROF=1` wraps each of the 20 sites with `clock_gettime(CLOCK_MONOTONIC)`,
  accumulates per-site call counts and blocked nanoseconds, and writes one stderr line per sync
  (`[c3] syncprof site=<id> us=<n>`), post-processed between the PP-line markers. ~50-70 lines,
  kept as an **uncommitted local patch** (Part 1 makes no engine change); if Part 2 happens the
  profiler rides that PR as its harness. Default off = zero behavior change.
  - Why not `nsys`: not installed on the sandbox host, and the CUDA container cannot reach the GPU
    (rootless Docker, policy §5). Why not an `LD_PRELOAD` shim: it cannot attribute syncs to call
    sites, which is the deliverable.
- **Binary.** Build `strata-cascade3` with `-DSTRATA_CASCADE3_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=89` inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`; run it on the host
  with `LD_LIBRARY_PATH` pointing at copied `libcudart/libcublas/libstdc++` (policy §5).
- **Pack.** Download the published Q4G32 pack (19.51 GiB; sandbox has 165 GB disk, ~53 GB RAM —
  the pinned store needs ~19.5 GiB). Fallback: a synthetic real-shaped pack (synthetic BF16
  safetensors → `c3_quantize --keep-bf16-trunk`), labeled as synthetic in the PR.
- **Run.** `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0 STRATA_C3_SYNC_PROF=1
  strata-cascade3 --serve --pack <pack> --ctx 65536`, then on stdin
  `GEN 1 seed=77 <4,608 LCG ids>` (no temperature → greedy on-card argmax tail). Fresh process per
  run → cold pool each time. Total prefill ms = the final PP line's cumulative ms; blocked ms =
  the per-site sums inside the window. Three runs. `nvidia-smi` check first (GPU is shared:
  wait 5 min, up to 6 times, never kill a foreign process).

## Part 2 design (only if the gate opens)

**Blocked (scope change 2026-12-23):** not started until the KV-ladder out-of-memory ticket
`spt_01mahrfc5phcmmd304wqadpwxv` has merged; this ticket runs Part 1 only until then.

- **P2a — hoist the shared-expert chain across the routing sync (~10-20 lines).** The shared
  expert's three GEMMs + SiLU + convert (L4279-4287) depend only on `d_x_bf16_chunk_`, which
  exists before the sync. Enqueue them right after the ids D2H copy (L3977), before
  `cudaStreamSynchronize`. The GPU then crunches ~1-3 ms of queued work while the host wakes,
  buckets and re-enqueues — hiding most of the post-sync idle window. Numerically a no-op by
  construction (same kernels, one stream, independent work reordered): the shared chain's `h`
  head-region write is consumed by its own SiLU+convert before the routed groups' `h` writes
  begin, preserving the "dead by the time it runs" invariant the current ordering exploits
  (comment at L4277). Stream order still delivers both `obuf` and shared rows before the combine.
- **P2b — nothing else fits the cap.** The routing-sync *count* is structural (host-side
  bucketing + LRU decisions); removing it means device-side routing (new kernel class, way over
  300 lines) or prefill CUDA graphs (kernel-signature changes across the chunk launchers — same).
  Both are recorded as future tickets, not attempted here.
- **Honest escape hatch.** If the gate opens but the numbers show the blocked time is mostly the
  gate-chain drain (productive GPU work, not idle), and P2a's A/B shows no measurable gain, close
  the ticket with the split (productive vs idle ms) and the analysis, changing nothing. That is
  the ticket's no-change close path, argued from measurement instead of the 3% threshold.

## Verification plan (Part 2)

- `--path-parity` (same pack, same token file) run on main's build and the PR build; the
  per-position report must be byte-identical.
- `--logits-dump` with `STRATA_CPU_EXPERTS=0`: rows byte-identical to main's.
- Cold prefill ms before/after: 3 fresh-process runs each on the same 4,608-token prompt,
  decode and prefill reported together, spread included.
- `ctest` green: CPU suite (11 tests, `-S engine/src/cascade3`) + GPU suite (6 tests,
  `-S engine/src/cascade3/gpu`); `python3 tools/check_no_ggml.py --sources` = 0 problems.
  Per policy §3, skip the full `tools/check`.

## Notes for future agents (learnings)

- The serve protocol takes **raw token ids** (`GEN <max_new> seed=N id,id,...` on stdin), so exact
  prompt lengths need no tokenizer. PP lines (stdout protocol + `[c3]` stderr twin) carry
  cumulative prefill ms — the natural window markers.
- `prefill_chunk` shapes: chunk cap 512, checkpoint grid 1024 — a 4,608-token prompt is 9 chunks
  with one interior checkpoint at 4096.
- The decode graphs precedent (`docs/CASCADE3.md`, "CUDA Graphs on the decode loop") explains the
  segment-between-routing-syncs structure and why the routing syncs stay outside graphs.
- Fork build recipes and the GPU-run pattern live in the project rules (§2, §5): Docker compile
  with `sm_89`, host-run with copied CUDA libs, `--gpus all` never works here.
