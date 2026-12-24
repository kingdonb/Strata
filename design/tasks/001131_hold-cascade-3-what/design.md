# Design: Measure What Limits the Cascade-3 Prefill Attention Kernel

Everything below was verified on fork `main` `8c5f01d65` (2026-12-24). The ticket's line references
were written at `16501a405`; the moved ones are corrected here. Look functions up by name, not line.

## What is measured, and why these two launches

- Kernel: `c3_gpu_attn_prefill_tiled_kernel<kQTile>` (`engine/src/cascade3/gpu/c3_gpu_engine.cu`,
  template at :1203, body to :1318). Shipped height `kC3GpuAttnPrefillBr = 4` (:1324); both heights
  4 and 8 are always compiled (launcher dispatch at :1352-1356), so both `ptxas` resource lines
  appear in every build log. One block = 512 threads (16 warps = all 16 Q heads of the KV group),
  8 KiB shared memory, walks keys in tiles of 16.
- Test: `c3_gpu_attn_prefill_cuda_test` (`engine/src/cascade3/gpu/c3_gpu_attn_prefill_cuda_test.cu`)
  launches the shipped kernel through the production launcher once per case over
  pos {0, 63, 256, 4096, 16384} × n_tokens {1, 4, 5, 7, 8, 128, 511, 512} (loop at :209-210;
  `run_case` at :124 confirms exactly one tiled launch per case — the parity ref kernel
  `c3_attn_prefill_ref_kernel` has a different name and is excluded by ncu's `-k`). Counting
  matching launches from 0: **launch 31 = pos 4,096 / 512 tokens, launch 39 = pos 16,384 / 512
  tokens**. No model, no pack: the test runs on a synthetic BF16 cache (capacity 17,408, ~107 MB).
- Traffic arithmetic (height 4, 512 tokens, per launch = per layer): each of the 128 query tiles
  walks its own prefix; summed request volume ≈ 0.57 GB at pos 4,096 and ≈ 2.18 GB at pos 16,384
  (2 KV heads × 2 planes × 128 dim × 2 B = 1,024 B/token/tile-walk). At the docs' ~31 ms and ~117 ms
  per launch both give ≈ 19 GB/s — far under the card's ~280 GB/s. That 19 GB/s is request volume
  over time, not proven DRAM traffic: the *unique* bytes per launch are only ~4 MB (pos 4,096) and
  ~16 MB (pos 16,384) — both fit in the AD104's L2 (datasheet 48 MB; the profile's L2 section is
  the ground truth). So the profile is expected to separate three cases: requests served from L2
  (DRAM % of peak low) with the limit then being L2 bandwidth or core issue/occupancy. Reading 1's
  "bandwidth-bound" claim came from the pre-tiling kernel's redundant global reads
  (`~49 GiB per 512-token chunk at 16K`, kernel comment at :1195); whether the tiled kernel still
  stresses DRAM is exactly what the profile decides.

## Steps (ticket's commands, verified against the tree)

**Preconditions:** shared-card policy — `nvidia-smi` first; if another process holds memory, wait
5 min and re-check (up to 6×); never kill a foreign process; keep the test loaded only while
measuring. Shell is `/bin/sh` — no bashisms. Everything scratch goes under `.scratch/`.

1. **Build both arches, capture register rows.** Ticket's `docker run` loop over `A in 89 120`
   (image `nvidia/cuda:13.0.2-devel-ubuntu24.04`; first run pulls it, ~5–6 GB). Configure
   `cmake -S engine/src/cascade3/gpu -B .scratch/attn-$A -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_ARCHITECTURES=$A -DCMAKE_CUDA_FLAGS=--resource-usage`, build target
   `c3_gpu_attn_prefill_cuda_test` (exists at `engine/src/cascade3/gpu/CMakeLists.txt:66`; the
   standalone dir builds the engine static lib `c3_gpu_engine` + tests, linking only
   cudart/cublas), copy `libcudart/libcublas/libcublasLt.so.13*` + `libstdc++.so.6*` into
   `.scratch/cudalibs/`. Logs → `.scratch/attn-89.log`, `.scratch/attn-120.log`; extract the four
   resource-usage rows for `tiled_kernelILi4E` / `ILi8E` from both. **`sm_120` binary is never
   run.** Prior report for reference: sm_120 Br=4: 64 regs, Br=8: 96; sm_80: 80 / 128
   (`001088_engine-cascade-3-q-tiled/tasks.md:37`) — sm_89 was never recorded; expect it near the
   sm_80 shape.
2. **Get the profiler.** No `ncu` on the host (checked). In the container
   `find / -name ncu 2>/dev/null` (devel images ship nsight-compute under `/opt/nvidia/nsight-compute/`);
   copy the whole folder (with `target/`, `sections/`) to `.scratch/ncu/`, record
   `.scratch/ncu/ncu --version`. If the image has none, note it and go to step 5's fallback.
3. **Run and profile.** Check `nvidia-smi` shows a free card. Run the test alone
   (`LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 .scratch/attn-89/c3_gpu_attn_prefill_cuda_test`)
   — it must pass (it also prints the max diff that AC5 re-checks). Then, with
   `--clock-control none` (fixed clocks would distort the core-vs-memory balance; a real server
   runs unlocked):
   - `timeout 600 .scratch/ncu/ncu -k c3_gpu_attn_prefill_tiled_kernel -s 31 -c 1 ... --log-file
     .scratch/attn-4096.txt .scratch/attn-89/c3_gpu_attn_prefill_cuda_test`
   - same with `-s 39` → `.scratch/attn-16384.txt`
   Sections: LaunchStats, Occupancy, SpeedOfLight, SchedulerStats, WarpStateStats,
   InstructionStats, MemoryWorkloadAnalysis, MemoryWorkloadAnalysis_Tables. `-s` counts only
   `-k`-matching launches; `-c 1` profiles one. One profile per launch, no sweep.
4. **Record per launch** (both files): time; SM & memory clocks; registers/thread; blocks & warps
   per SM and which limit ncu names; issue slots busy %; warps resident & eligible per scheduler;
   top-3 stall reasons with shares; DRAM GB/s and % of peak; L2 hit rate.
5. **Fallback if counters are refused** (`ERR_NVGPUCTRPERM`): record the exact message; change
   nothing on the host/driver/permissions (fix needs an administrator —
   https://developer.nvidia.com/ERR_NVGPUCTRPERM — request it in the report). Then:
   - **Source metrics** (no profiling permission needed per NVIDIA's Profiling Guide): rerun with
     `--metrics inst_executed,thread_inst_executed,memory_l2_theoretical_sectors_global` instead of
     `--section`s. Sector = 32 B; the L2 sector total must come out near the 0.57 / 2.18 GB
     request volumes above (that check validates the launch indexing too).
   - **Twin kernel** (throwaway, in a scratch copy of the test under `.scratch/`, never committed):
     identical instructions, but the K/V address wraps to the first 1,024 positions (~1 MiB per
     layer, arithmetic — so all reads sit in L2). Time shipped vs twin with
     `cudaStreamSynchronize` before and after, 10 launches each, report every value. Twin within
     5% → memory is not the limit; twin much faster → it is.
6. **Recommend one change**, by the ticket's table (DRAM ≥60% → taller tile; DRAM <30% & issue
   ≥70% → fewer instructions per key — key loop outside the row loop or one softmax update per
   tile; DRAM <30% & idle & few warps → more warps — smaller blocks or fewer registers).
   Thresholds are the writer's proposals, not measured: if the numbers fall between rows, say so
   and recommend the next measurement instead. Whatever the answer, note in the docs that the
   recommended change will need the full parity gates (Golden-36 KLD/top-1, greedy parity) later.
7. **Docs.** New `###` section in `docs/CASCADE3.md` inside "Where prefill time goes, by block kind"
   — after the "Is part of the gap architecture-forced?" section ends (its last lines are the
   "Not ranked … needs its own measurement first" paragraph at :1003-1004 and "Not run: RTX 5060 Ti,
   Metal." at :1006), before `## Serving prefill in 1,024-token chunks, opt-in` (:1008). Content:
   register table (4 rows), profile table (2 launches), which reading holds, the one
   recommendation (or "the numbers do not decide"), exact commands, machine (RTX 4000 SFF Ada,
   `sm_89`, driver 590.48.01, ncu version, CUDA 13.0.2). House style: plain words, measured numbers
   with what they were measured on, no claim without its measurement, "not measured" where true.

## Key decisions

- **No kernel file is touched, so no engine build gate applies** beyond what the profile run itself
  exercises. The `sm_120` build exists only so `ptxas` prints its register rows (compile-only —
  running it on the sandbox card would profile the wrong arch and is forbidden).
- **Counters may be refused on this sandbox** (rootless container host): both fallback layers are
  planned up front, so one failed attempt never blocks the ticket. The twin kernel is the only
  throwaway code and lives (transiently) only under `.scratch/`.
- **Deliverable shape**: numbers + recommendation in docs; the PR is docs-only (well under 600
  lines, one file), satisfying the fork's scope rules trivially.

## Constraints & gotchas (verified)

- Repo rules: `[Engine]` title; `.github/pull_request_template.md` filled verbatim, in order, with
  per-check commands/counts and a "Not run" list; rebase onto `main` before the PR and name the
  commit; `python3 tools/check_no_ggml.py --sources` must pass; **do not regenerate
  `terminal/data/settings-register.json`**; skip the 10–13 min `tools/check --only py-tests` (no
  Python is touched); fork-check workflow runs the cleanroom check + fork py-tests + Cascade-3 CPU
  CTest on every PR.
- The card is shared between concurrent tasks — follow the wait-and-recheck policy; keep GPU time
  to the two profiled launches plus the one full test pass (plus the fallback runs if needed).
- Delete `.scratch/ncu/`, `.scratch/attn-89*`, `.scratch/attn-120*`, `.scratch/cudalibs/` and any
  twin-kernel scratch at the end (the profiler and build trees are the only big files here).
- Turns are short (~25 tool calls): write results to `.scratch/` as they land.

## Learnings (for future agents)

- **Launch indexing into the parity test is stable and checkable**: the case loop is
  pos-major × token-minor, one tiled launch per case, so `ncu -k <name> -s N` indexes are pure
  arithmetic — always re-derive them from the loop at `c3_gpu_attn_prefill_cuda_test.cu:209-210`
  rather than trusting stale numbers.
- **"Read volume ≠ DRAM traffic" for this kernel**: per-launch request volume (0.57/2.18 GB) dwarfs
  unique bytes (4/16 MB) because 128 query tiles re-walk the prefix and L2 can hold the whole
  per-layer plane pair. Any bandwidth claim about this kernel must come from the profile's DRAM/L2
  counters, never from volume ÷ time.
- **Per-layer vs per-chunk numbers**: docs tables quote all-6-layers attention time per chunk
  (e.g. 185 ms at chunk 9 ≈ ~31 ms per launch); the test drives one launch = one layer. Divide
  before comparing.
- **`sm_89` register shape was never recorded before this ticket** — the earlier report
  (`001088_engine-cascade-3-q-tiled/tasks.md:37`) covered sm_120/sm_80 only; this ticket closes it.
- **Sandbox specifics**: no `nvcc`/`ncu` on the host; build inside
  `nvidia/cuda:13.0.2-devel-ubuntu24.04`, run binaries on the host with
  `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs` (copied `libcudart/libcublas/libcublasLt.so.13*` +
  `libstdc++.so.6*`); `docker run --gpus all` fails under rootless Docker; `/dev/nvidia0` is
  directly accessible.
