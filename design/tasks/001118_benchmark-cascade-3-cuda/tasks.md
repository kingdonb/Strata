# Implementation Tasks: Cascade-3 CUDA prefill time by block kind (measure only)

## Preflight

- [x] Read `docs/CASCADE3.md` ("Host syncs in prefill", "Prefill path vs decode path") and the
      merged KV fix (`94d5514bf`); fetch only what is needed from the fork (no tags); note the
      rebase target commit.
- [x] `nvidia-smi` gate (shared GPU: if busy, wait 5 min ×6; never kill a foreign process).
- [x] Locate or download the Q4G32 pack (`cascade3-q4g32-bf16trunk.c3q`, 19.51 GiB, sha256
      `7078e81d…d6b09`); record RAM/disk headroom.
- [x] Build the stock engine in the CUDA container
      (`.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja
      -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`), stage binary + libs in
      `.scratch/cudalibs/`, one smoke run of the 4,608 prompt (timeout sized from the smoke:
      ~20 s wall for 4,608 incl. load → timeout 300; 32,768 measured ~83 s → timeout 600).

## Harness

- [x] Write `.scratch/ppprof/gen_ids.py` (engine's parity-LCG recipe, `c3_main.cpp:3031`) →
      `lcg-4608.ids`, `lcg-32768.ids`; record the generator command for the docs.
- [x] Write the driver: GEN stdin feed, nvidia-smi gate per run, timeout wrapper, PP parse
      under `.scratch/ppprof/`.
- [x] Write the uncommitted `STRATA_C3_BLOCK_PROF=1` event profiler in `c3_gpu_engine.cu`
      (178 lines added; per-chunk per-kind sums, MoE router/H2D/resident-GEMM split,
      copy-stream events, `idle_ms`, counter deltas, tier-growth marker); rebuilt; overhead
      check: unset 5,072/5,103/5,082 ms vs set 5,173/5,144/5,155 ms = **+1.4%**, under 2%.

## Measurements (3 fresh-process runs each; results to `.scratch/ppprof/` as they land)

- [x] A: 4,608-token prompt → chunk 1 and chunk 9 per-kind tables (ms + share).
- [x] B: 32,768-token prompt → last-chunk table + the 64-chunk curve; the 16K→32K tier
      growth at chunk 33 marked (between-chunks, excluded from block shares).
- [x] C: build `tools/release_grid/vram_hog.cu`, run `vram_hog 0 4096 3600`, repeat A →
      room-limited GiB-streamed + hit-rate table; hog stopped after.
- [x] D: knob — stock 512 vs local-patched 1,024 (raise `kC3ServePrefillChunk`,
      `kC3GpuPrefillMaxTokens`, scratch budget, `kGpuScratchBytes`); record the plan line's
      pool size per size; all constant patches reverted.

## Reading + write-up

- [x] Read (do not copy): `ncx_expert_grouped.inc` / `ncx_expert_grouped_i8.inc` + the ADA
      arch-table claims; the Tmax clamp ladder (`ncx_main.cu:1529-1553`) + `default_tmax`
      table; the `[pp-pool]` borrow path (`ncx_main.cu:522-545`, `2886-2957`). Note the
      `ncx_iq_experts.cuh` name correction.
- [x] Write the three paragraphs (equivalent? worth-at-most from the measured share), the
      plain answer on the two forced-architecture candidates (with numbers), and rank ≤3
      follow-up tickets by attacked share (no speed promise).
- [x] Add the "Where prefill time goes" section to `docs/CASCADE3.md` (119 lines added, under
      the 120-line budget); every number with its machine and command; timeouts stated
      (300 s / 600 s); profiler-overhead check stated (+1.4%, under 2%); room-limited free
      VRAM + pool slots stated (15,369 of 20,475 MiB free, 1,784 slots).

## Close-out

- [x] Revert every engine patch; verify `git status` shows no changes outside `docs/`; run
      `python3 tools/check_no_ggml.py --sources` (0 problems) and the docs check (passed);
      scratch holds only results/logs + the reusable pack and binaries.
- [x] Branch cut from and up to date with `main` `0f6fb4ce5` (mergeable); pushed
      `feature/001118-cascade-3-cuda-prefill`; PR: title
      `[Benchmark] Cascade-3 CUDA: where prefill time goes, by block kind`, body with
      the run list (command + machine + count each) and the Not-run list (RTX 5060 Ti, Metal).
