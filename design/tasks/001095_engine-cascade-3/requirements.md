# Requirements: Cascade-3 Parallel Pread Pack Loader With Overlapped Trunk Upload

## Background

Cold `--pack serve` startup spends ~30-35 s (measured on both the RTX 4000 SFF Ada sandbox and
`chudmax`) almost entirely on weight loading: the 19.51 GiB `.c3q` pack (4.11 GiB trunk + 2,944
routed experts × 5.35 MiB ≈ 15.4 GiB) is read strictly sequentially by one thread through
`std::ifstream` (`PackSource`, `c3_main.cpp`), then the 4.11 GiB trunk uploads through a 16 MiB
pinned stage with a `cudaStreamSynchronize` per chunk — disk and PCIe DMA never overlap, and
nothing overlaps the single-stream file reads.

## User Stories

1. As an engine operator serving from a `.c3q` pack, I want cold start to drop from ~35 s to
   ~4 s, so restarting the server after a config change does not stall every session.
2. As a developer, I want the loading change confined to the pack path and byte-for-byte
   identical tensor placement, so the loaded engine is provably the same engine it was before.
3. As a benchmark owner, I want the same strict header/table/pad validation and clean
   short-read/corrupt-pack errors as today, so a broken pack fails exactly as it does now,
   only faster when it is good.

## Requirements

- **R1 — Parallel chunked pread into pinned memory.** The pack file is opened once (one POSIX
  fd); a transient reader pool of `min(hardware_concurrency, 8)` threads (≥ 1, same
  0-guard as `c3_gpu_engine.hpp`) fills the pinned expert store `h_expert_store_` via `pread()`
  on 16-64 MiB-sized work chunks (default target 32 MiB). Threads join cleanly before
  `load_pack()` returns. On Windows the existing sequential `std::ifstream` path stays.
- **R2 — Overlapped trunk H2D.** While the reader pool populates the pinned expert store, the
  trunk uploads H2D on the serve stream: whole-row slices through a small double-buffered
  pinned ring (2 slots) with `cudaMemcpyAsync` per slice, a `cudaEvent` guarding each slot's
  reuse, and one `cudaStreamSynchronize` + error check at the end — no per-slice sync.
- **R3 — Byte-for-byte identical loading.** Tensor placement, dtype conversion rules
  (BF16 as stored; FP32 → BF16 round-to-nearest-even; a Q-quant-stored trunk dequantized on
  the host exactly as `bf16_bytes()` does today) and the `trunk_dequant_` report flag are
  unchanged. The warmup token after load is identical to today's.
- **R4 — Validation preserved.** The strict header/table/pad parse, per-entry bounds checks,
  shape checks and duplicate-name rejection all run before any byte moves, exactly as today.
  (The format has no checksum; "checksum/header validation" here means the existing strict
  parse, preserved verbatim.)
- **R5 — Clean failure.** A short read, EOF mid-tensor, or I/O error fails the load with a
  one-line reason naming the tensor and offset; no partial state leaks past the failed
  `load_pack()` (the existing teardown path handles it).
- **R6 — Format-agnostic.** The loader consumes only the pack's table entries and the engine's
  byte-size contracts (`pinned_expert_bytes(gid)`, expert bytes math); it must work unchanged
  for the v1 BF16-trunk Q4G32-expert packs and for future v2 Q8G32-trunk packs (Wave 4).
  `c3_gpu_engine.{hpp,cu}` is untouched.
- **R7 — Scope.** The `--model-dir` checkpoint path (`WeightSource`, `gpu_load_*`) is not
  changed. The sequential fallback is the Windows path plus any non-POSIX environment.
- **R8 — Observability.** The existing `gpu: trunk uploaded: ... GiB in ...s` line keeps
  measuring the whole load; one added line reports the expert read's parallel width and time.

## Acceptance Criteria

- **A1** Standalone CMake + CTest for `engine/src/cascade3` passes 100%, including a new
  `c3_parallel_read_test` that verifies the parallel pread loader produces byte-identical
  buffers vs a sequential read on a synthetic pack-shaped file, covers the short-read error
  path and chunk-split invariants, and passes 10× back-to-back under `timeout 30`.
- **A2** `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- **A3** CUDA 13.0.2 Docker compile (`sm_89` and `sm_120`) with `-Wall -Wextra` is clean
  (`c3_main.cpp` compiles into the CUDA binary; no new CUDA code).
- **A4** ONE quick startup load test on the RTX 4000 SFF Ada: the warmup token is identical to
  the pre-change build's on the same pack, and the load time is measured before/after with the
  machine and pack named in the PR (both numbers reported honestly; no hard 4 s claim without
  the measurement).
- **A5** No regression in the checkpoint (`--model-dir`) path: its code paths are untouched.

## Open Questions

- The ~19.5 GB `.c3q` pack was not present in the sandbox during the prefill task (that
  task's open question). Is it available here now for the A4 one-shot startup test, or will
  you run that measurement on `chudmax` and record the numbers (PR stays Draft until then)?
- On Windows, keeping today's sequential `ifstream` path means Windows cold start does not
  improve. Is that acceptable for this PR, or do you want a Windows parallel path (e.g.
  overlapped `ReadFile`) as follow-up rather than in-scope?
