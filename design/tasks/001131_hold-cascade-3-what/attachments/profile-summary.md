# 001131 profile summary — what limits the Cascade-3 prefill attention kernel

Machine: Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, AD104, 60 SMs × 4 schedulers — SM count
datasheet), driver 590.48.01, CUDA runtime/toolkit 13.0.2. ncu: **2025.3.1.0 (build 36398880)**,
copied from `nvidia/cuda:13.0.2-devel-ubuntu24.04`. Clocks measured during a twin run:
SM 1,860 MHz (max 3,105), mem 6,801 MHz (max 7,001 → 272 GB/s of the 280 GB/s peak), power 68 W
(the card's ~70 W envelope — the kernel is expf-heavy and the card settles under the power cap).
All `--clock-control none`; a real server runs unlocked too.

## Profiling permission

Full-section profiling is refused on this sandbox (word for word, `.scratch/attn-4096.txt`):

```
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
```

Fixing it needs an administrator (driver setting `NVreg_RestrictProfilingToAdminUsers=0` or
`/proc/driver/nvidia/params`); nothing was changed here — the fallback path ran instead. Source
metrics (`inst_executed`, `thread_inst_executed`, `memory_l2_theoretical_sectors_global`) are
permission-free and worked, per NVIDIA's Profiling Guide.

## Registers (ptxas --resource-usage, CUDA 13.0.2, Release)

| arch | kQTile (Br) | regs/thread | spill | smem | regs/block (×512 thr) | blocks/SM by regs (65,536) |
| --- | --- | --- | --- | --- | --- | --- |
| sm_89 | 4 | 72 | 0 B | 8,192 B | 36,864 | 1 |
| sm_89 | 8 | 128 | 0 B | 8,192 B | 65,536 | 1 (exactly full) |
| sm_120 | 4 | 64 | 0 B | 8,192 B | 32,768 | 2 (exactly on the edge) |
| sm_120 | 8 | 96 | 0 B | 8,192 B | 49,152 | 1 |

sm_120 rows reproduce the earlier report (001088 tasks.md:37); sm_89 was never recorded before.
At the shipped height 4 on sm_89: 72 regs → **1 block/SM = 16 warps resident of 48** (33%
occupancy, 4 warps/scheduler). Logs: `.scratch/attn-89.log`, `.scratch/attn-120.log`.

## Source metrics, the two launches (parity test binary, one profile each, `-s 31` / `-s 39`)

| launch | case | grid | warp inst (inst_executed) | thread inst | L2 sectors ×32 B | volume | predicted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31 | pos 4,096, 512 tok | (2, 128) × 512 thr | 4,883,833,856 | 156.3 G | 18,358,272 | 0.587 GB | 0.57 GB ✓ |
| 39 | pos 16,384, 512 tok | (2, 128) × 512 thr | 18,668,413,952 | 597.4 G | 68,689,920 | 2.198 GB | 2.18 GB ✓ |

The launch indexing is validated by the sector counts: they match the per-position traffic
arithmetic (0.57 / 2.18 GB) to ~3% — a wrong launch would be off by miles. Grid (2, 128) =
2 KV heads × 128 query tiles (512/4), by the launcher's construction (`c3_gpu_launch_attn_prefill_br`).
Instruction ratio 16,384/4,096 = **3.82×** — the ticket's predicted 3.8×.

## Twin timing (fallback, `.scratch/twin-times.txt`, every value in the file)

Throwaway harness (never committed): the shipped kernel body verbatim except the K/V token index
is wrapped — twin-L2-1024 wraps to 1,024 positions (~1 MiB used, L2-resident), twin-L1-16 to 16
positions (~8 KB per block, L1-resident). Same grid (2, 128), 512 threads, height 4.
cudaStreamSynchronize before and after every launch. 10 launches per variant per position per
pass, 2 passes, every value printed; summary (n=20 each):

| pos | variant | mean | min | max | vs shipped |
| --- | --- | --- | --- | --- | --- |
| 16,384 | shipped | 114.8 | 110.7 | 119.0 | — |
| 16,384 | twin-L2-1024 | 113.7 | 111.1 | 116.1 | −1.0% |
| 16,384 | twin-L1-16 | 111.7 | 110.3 | 113.3 | −2.7% |
| 4,096 | shipped | 30.6 | 28.0 | 34.5 | — |
| 4,096 | twin-L2-1024 | 29.5 | 28.6 | 30.3 | −3.6% |
| 4,096 | twin-L1-16 | 29.3 | 28.2 | 30.9 | −4.2% |

Sanity: shipped 16,384/4,096 = **3.75×** (predicted 3.8×; AC5's 3–5× band ✓).

Reads-not-dropped check (reviewer's): twin instruction counts vs shipped at the same case —
twin-L2-1024 18,685,443,072 (+0.09%), twin-L1-16 18,549,196,800 (−0.64%); L2 sectors identical
(68,689,920). The compiler did not drop the reads; the twins are instruction-equivalent to ~1%.

## Reading

- **Memory is not the limit.** Wrapping every K/V read into L1 (8 KB, the strongest possible
  memory fix) saves only ~3%. DRAM: the launch's unique bytes are ~16 MB over ~115 ms ≈ 0.14 GB/s
  (≈0.05% of peak); even counting every L2 request (2.198 GB) it is 19.1 GB/s = 7% of the
  measured 272 GB/s. DRAM ≪ 30%. The reviewer's middle case (in-chip memory traffic) does not
  fire either: twin-L1 ≈ twin-L2 ≈ shipped.
- **Issue is not saturated.** 18.668G warp-instructions over 114.8 ms against 60 SM × 4
  schedulers × 1.86 GHz (measured) = 51.2G slots → **~36% issue busy** (derived from measured
  time and clock — the SpeedOfLight section was refused). Under the 70% row-2 gate.
- **Warps are few.** 72 regs/thread → 1 block/SM → 16 warps of 48 (33% occupancy, 4 warps per
  scheduler). With 4 warps per scheduler and dependent per-key chains (expf, 5-step shuffle
  reduction), latency cannot be hidden.

Decision table at pos 16,384: DRAM <30% ✓, issue <70% ✗(row 2 out), few warps resident ✓ →
**row 3: waiting — more warps at work: smaller blocks or fewer registers.** The one change to
recommend is an occupancy-raising shape (e.g. fewer registers per thread or a smaller block) —
NOT a taller tile (row 1's premise, "DRAM at 60%+", is measured false on this card) and not a
per-key instruction diet (row 2's premise, "issue 70%+", is measured false). Caveat kept honest:
issue-busy is derived arithmetic, not a profiled counter; the profiled launch-identity evidence
is the sector match. Any future change still needs the full gates (Golden-36 KLD/top-1, greedy
parity) — outputs would change if the math moves.

## Commands (machine = the Helix sandbox RTX 4000 SFF Ada, driver 590.48.01)

- Build (×2, A ∈ {89, 120}; 120 compile-only): `docker run --rm -v "$PWD:/w" -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04 sh -c "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build >/dev/null && cmake -S engine/src/cascade3/gpu -B .scratch/attn-$A -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$A -DCMAKE_CUDA_FLAGS=--resource-usage && cmake --build .scratch/attn-$A --target c3_gpu_attn_prefill_cuda_test"`
- Test alone: `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 .scratch/attn-89/c3_gpu_attn_prefill_cuda_test` → 83 check(s), all passed, worst diff 0
- Source metrics: `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 600 .scratch/ncu/ncu -k c3_gpu_attn_prefill_tiled_kernel -s 31 -c 1 --clock-control none --metrics inst_executed,thread_inst_executed,memory_l2_theoretical_sectors_global --log-file .scratch/fallback-4096.txt .scratch/attn-89/c3_gpu_attn_prefill_cuda_test` (and `-s 39` → `fallback-16384.txt`)
- Twin harness: `.scratch/twin_attn_prefill.cu` (throwaway) built with `nvcc -O3 -std=c++17 -arch=sm_89 -Iengine/src/cascade3/gpu … -lcublas`, run `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 300 .scratch/twin_attn_prefill`
- Clocks: `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw --format=csv,noheader` sampled mid-run

## Not run

- Full-section ncu profile (Occupancy, SpeedOfLight, SchedulerStats, WarpStateStats, InstructionStats,
  MemoryWorkloadAnalysis + Tables): refused by ERR_NVGPUCTRPERM — needs an administrator. The
  fallback covers the memory-vs-core question; per-scheduler stall shares are NOT available.
- sm_120 execution (compile-only by design), Metal, the real 30B pack (no model downloaded),
  the RTX 5060 Ti (`chudmax`), height 8 execution (only height 4 is shipped), KV-quant kernels.
