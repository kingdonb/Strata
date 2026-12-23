# Implementation Tasks: Cascade-3 CUDA prefill time by block kind (measure only)

## Preflight

- [~] Read `docs/CASCADE3.md` ("Host syncs in prefill", "Prefill path vs decode path") and the
      merged KV fix (`94d5514bf`); fetch only what is needed from the fork (no tags); note the
      rebase target commit.
- [ ] `nvidia-smi` gate (shared GPU: if busy, wait 5 min ×6; never kill a foreign process).
- [ ] Locate or download the Q4G32 pack (`cascade3-q4g32-bf16trunk.c3q`, 19.51 GiB, sha256
      `7078e81d…d6b09`); record RAM/disk headroom.
- [ ] Build the stock engine in the CUDA container
      (`.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja
      -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`), stage binary + libs in
      `.scratch/cudalibs/`, one smoke run of the 4,608 prompt (timeout sized from the smoke).

## Harness

- [ ] Write `.scratch/ppprof/gen_ids.py` (engine's parity-LCG recipe, `c3_main.cpp:3031`) →
      `lcg-4608.ids`, `lcg-32768.ids`; record the generator command for the docs.
- [ ] Write the driver: GEN stdin feed, READY→final-PP window, nvidia-smi gate per run,
      `timeout 120` wrapper, PP-line parser → per-chunk ms/tok/s CSV under `.scratch/ppprof/`.
- [ ] Write the uncommitted `STRATA_C3_BLOCK_PROF=1` event profiler in `c3_gpu_engine.cu`
      (per-chunk per-kind sums, MoE router/H2D/resident-GEMM split, copy-stream events,
      `idle_ms`, counter deltas, tier-growth marker); rebuild in the container; verify one run.

## Measurements (3 fresh-process runs each; results to `.scratch/ppprof/` as they land)

- [ ] A: 4,608-token prompt → chunk 1 and chunk 9 per-kind tables (ms + share).
- [ ] B: 32,768-token prompt → last-chunk table + the 64-chunk curve; note the 16K→32K tier
      growth step and the pool re-pooling after it.
- [ ] C: build `tools/release_grid/vram_hog.cu`, run `vram_hog 0 4096 3600`, repeat A →
      room-limited GiB-streamed + hit-rate table; stop the hog afterwards.
- [ ] D: knob — stock 512 vs local-patched 1,024 (raise `kC3ServePrefillChunk`,
      `kC3GpuPrefillMaxTokens`, scratch budget; grid already 1,024); optionally 2,048 (+grid);
      record the plan line's pool size per size; revert all constant patches.

## Reading + write-up

- [ ] Read (do not copy): `ncx_expert_grouped.inc` / `ncx_expert_grouped_i8.inc` + the ADA
      arch-table claims; the Tmax clamp ladder (`ncx_main.cu:1529-1553`) + `default_tmax`
      table; the `[pp-pool]` borrow path (`ncx_main.cu:522-545`, `2886-2957`). Note the
      `ncx_iq_experts.cuh` name correction.
- [ ] Write the three paragraphs (equivalent? worth-at-most from the measured share), the
      plain answer on the two forced-architecture candidates (with numbers), and rank ≤3
      follow-up tickets by attacked share (no speed promise).
- [ ] Add the "Where prefill time goes" section to `docs/CASCADE3.md` (≤120 lines, per the
      deliverable shape in design.md); keep every number with its machine and command.

## Close-out

- [ ] Revert every engine patch; verify `git status` shows no changes outside `docs/`; run
      `python3 tools/check_no_ggml.py --sources` and the docs check; clean `.scratch/` of
      large artifacts (keep the small results files).
- [ ] Rebase onto `main` (name the commit), push to kingdonb/Strata, open the PR:
      title `[Benchmark] Cascade-3 CUDA: where prefill time goes, by block kind`, body with
      the run list (command + machine + count each) and the Not-run list (RTX 5060 Ti, Metal).
