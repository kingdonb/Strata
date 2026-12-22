# Implementation Tasks: Cascade-3 Parallel Pread Pack Loader With Overlapped Trunk Upload

- [x] Add `engine/src/cascade3/loader/c3_parallel_read.hpp`: `C3ReadSegment`,
      `c3_split_segments` (32 MiB default target), `c3_parallel_pread` (transient pool
      `min(hardware_concurrency, 8)`, ≥ 1 clamp, atomic-index dispatch, join before return,
      short-read errors), `c3_sequential_pread` fallback
- [x] Add `engine/src/cascade3/loader/c3_parallel_read_test.cpp` + register the target in
      `loader/CMakeLists.txt` (standalone) and `engine/src/cascade3/CMakeLists.txt` (the
      root CPU-only build, like `c3_gpu_sampling_test`): synthetic file, parallel vs
      sequential byte-identical, permuted segment layout, chunk invariants, truncated-file
      short-read failure, 10× back-to-back run
- [x] Extend `PackSource` (`c3_main.cpp`): POSIX fd opened in `open()`, all reads
      (`bytes`, `read_into`, header/table) via `pread` with explicit offsets; Windows keeps
      the `ifstream` sequential path; error wording preserved
- [x] Split `load_trunk_pack` into `alloc_trunk_pack()` (table-derived sizes + shape checks,
      no data read) and the upload tail; keep `compute_resident_slots`/`init_engine`
      ordering and the `trunk_dequant_` flag semantics identical
- [x] Implement the overlapped load tail in `load_pack`: main-thread trunk slice-stream
      upload (2-slot pinned ring, whole-row ~32 MiB slices, per-slice `cudaMemcpyAsync`
      with event-guarded slot reuse, one final sync + error check) concurrent with the
      parallel reader pool filling `h_expert_store_` from table-driven segments; join +
      first-error reporting through the existing `err` path
- [x] Replace `fill_pinned_experts_pack`'s per-tensor ifstream reads with segment building
      (gid order, up then down, byte sizes from the engine's contracts) + parallel pread
- [x] Add the one-line load log (parallel width + expert read seconds); keep the existing
      `gpu: trunk uploaded` line's meaning
- [ ] Validate: standalone CMake + CTest (`engine/src/cascade3`) 100% pass;
      `python3 tools/check_no_ggml.py --sources` = 0 problems
- [ ] Validate: CUDA 13.0.2 Docker compile sm_89 + sm_120 with `-Wall -Wextra`
      (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DCMAKE_CUDA_ARCHITECTURES=89/120`)
- [ ] Validate: ONE quick GPU startup load test on the RTX 4000 SFF Ada (`timeout 120`):
      identical warmup token vs the pre-change build, before/after load seconds recorded
      with machine + pack named
- [ ] Clean `.scratch/`, push the branch to `kingdonb/Strata` (never upstream), open the PR
      titled `[Engine] Cascade-3: parallel chunked pread pack loader + overlapped trunk
      upload (~35s -> ~4s cold start)` filling `.github/pull_request_template.md` verbatim
