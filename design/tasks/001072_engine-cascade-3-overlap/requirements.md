# Requirements: Overlap Decode MoE Miss H2D With Hits and Shared Expert

## Problem

On a PCIe-bandwidth-limited card (Gen3 x8, ≈7.9 GB/s effective), one token's decode through a
Cascade-3 MoE block copies each missed routed expert (≈5.2 MiB Q4G32, ≈19 MiB BF16) over PCIe
on the main compute stream, immediately before that expert's GEMV. A miss at k=0 stalls the
GPU for the whole transfer while the token's resident hits and the shared expert sit idle.
`C3GpuEngine` already owns `h2d_stream_` and `ev_copy_done_[0..1]` — the chunked prefill
(`prefill_chunk`, same file) overlaps exactly this way — but `decode_step()` does not use them.

## User Stories

- As a user serving Cascade-3 on a PCIe-limited card with a cold or small expert pool, my
  tokens/s improve because missed-expert H2D copies overlap the resident hits' and shared
  expert's compute instead of serializing ahead of it.
- As a user with a warm pool (all six hits resident), nothing changes: same tokens, same
  speed, same perf counters.
- As a maintainer, I get a change confined to one branch of one file with byte-identical
  numerics, zero new memory, and the same LRU cache dynamics as today.

## Scope

- ONLY `engine/src/cascade3/gpu/c3_gpu_engine.cu`: the `decode_step()` `BlockKind::MOE`
  branch, plus the file's top comment block that documents this exact flow.
- No `.hpp` changes, no new kernels, no new buffers/events/streams, no bridge/serve/docs
  changes. All required machinery (`h2d_stream_`, `ev_copy_done_[0..1]`, `ev_comp_done_[0..1]`,
  `d_expert_pool_` slots, LRU `pin`/`unpin`/`slot_of`, `perf_`) already exists.

## Acceptance Criteria

- **AC1 — File/allocations**: the change touches only `c3_gpu_engine.cu`; zero extra VRAM or
  pinned allocation (`init()`/`destroy()` untouched; misses land in existing pool slots).
- **AC2 — Byte-identical output**: a fixed prompt produces byte-identical greedy tokens and
  hidden states before vs after the change. Each of the 6 experts still writes its own
  original `d_moe_obuf_ + k * d_model` row; only the enqueue order on the stream changes.
- **AC3 — Routing safety**: misses never evict this token's hit experts (hit gids pinned
  during the upfront LRU acquisition pass), and a pool slot is never overwritten by a copy
  while this step's compute may still read it (every copy is paired with an
  `ev_copy_done_` wait enqueued before its reader; miss slots pinned through the pass).
- **AC4 — Event reuse with >2 misses**: the two existing events are reused in the prefill
  ping-pong order — each miss compute's wait is enqueued before the same event's next
  record — so each miss's GEMV waits only its own copy and PCIe stays saturated.
- **AC5 — Counters**: `perf_.expert_hits` / `expert_misses` / `h2d_bytes` totals for the
  same routing match the old path exactly (top-6 ids are distinct — the route kernel's
  chosen-mask guarantees it — so one copy per missed gid, same as today).
- **AC6 — Small-pool regime**: pool capacity < kTopK (6) keeps today's sequential
  inline-copy loop verbatim; pool = 0 still fails the step exactly as today
  (`cudaErrorInvalidValue`, the existing "leaves no slot" caller error).
- **AC7 — Tests**: the standalone cascade3 CPU build + ctest stays green
  (`c3_gpu_lru_test`, `c3_config_test`, `c3_e2e_test`, `c3_gpu_sampling_test`); the CUDA
  compile is attempted when a toolkit is available and otherwise explicitly marked
  unconfirmed (this sandbox has a driver + RTX 4000 Ada but no nvcc today); per
  CONTRIBUTING, the PR stays Draft until the touched backend is built and run on a card.
- **AC8 — Measurement**: when hardware allows, A/B tokens/s (pre-change vs post-change
  binary) on a miss-heavy workload (small `--vram-experts-mb`) and on a warm pool, both
  reported with the hardware and PCIe link named. No performance claim without a measurement.

## Open Questions

Resolved during implementation (2026-12-21):

1. ~~CUDA toolkit~~ — installed via the docker image `nvidia/cuda:13.0.2-devel-ubuntu24.04`
   (docker + nvidia-container-runtime work unprivileged in this sandbox); the change was
   compiled **and** run on the sandbox's RTX 4000 SFF Ada. No unconfirmed marks needed.
2. ~~Benchmark hardware~~ — A/B measured on the sandbox card (PCIe Gen4-class): miss-heavy
   +13.4%, warm no-change, all counters/sequences identical. The motivating PCIe **Gen3 x8**
   claim remains unconfirmed — no such host here; the maintainer's hardware can run the same
   one-line A/B (`--vram-experts-mb 200` vs default).
3. ~~docs/CASCADE3.md~~ — left untouched per the "only the .cu" scope (the .cu's own header
   comment now documents the new flow).
4. ~~Sub-6-expert pools~~ — verified behavior-preserving (2-slot pool: identical counters
   and greedy sequences via the legacy path; pool=0 still rejects at startup as today).

Original questions (kept for the record):

1. The sandbox has an RTX 4000 SFF Ada (20 GB) but no CUDA toolkit. Should the implementing
   agent install nvcc (network grant for the NVIDIA apt repo, or the
   `nvidia/cuda:13.0.2-devel-ubuntu24.04` podman image that `tools/fork/cascade3_release.sh`
   uses) so the change can be compiled and benchmarked here — or keep compile/benchmark
   unconfirmed and the PR Draft?
2. The motivating latency is PCIe Gen3 x8; the sandbox card is Gen4-class, where the same
   overlap win is proportionally smaller. Are sandbox A/B numbers acceptable for the PR with
   the Gen3 x8 claim left unconfirmed, or should benchmarking wait for matching hardware?
3. `docs/CASCADE3.md` documents the decode flow but is outside the stated "only the .cu"
   scope. Add a one-line note there anyway, or leave docs untouched? (Default: untouched.)
4. Is a pool smaller than 6 experts (`--vram-experts-mb` below ≈32 MB for Q4G32) a real
   deployment shape that must stay fast, or is the legacy sequential fallback for that
   regime acceptable?
