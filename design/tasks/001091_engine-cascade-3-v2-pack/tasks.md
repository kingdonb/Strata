# Implementation Tasks: Cascade-3 Q8G32 Trunk Quantization, Pack Side Only

- [x] Rebase the work branch onto today's `main` (`feature/001091-cascade-3-q8g32-trunk` is at `27721b6ee`, mergeable); spike fetched for reference
- [~] Bring over `quant/c3_q8g32.hpp`
- [x] Bring over `quant/c3_q8g32.hpp`: duplicate dtype constant dropped, header comment = format + byte arithmetic only, AVX2 GEMV kept (lambda → attributed helper, GCC 15), `static_assert` vs the container
- [x] Extend `quant/c3_q4g32.hpp`: `kC3Q4DtypeQ8G32 = 3`, the Q8 footprint case, `kC3Q4Q8GroupBytes`, append accepts 3, strict parse unchanged + `c3_q4g32_pack_entry_parse_q8` beside it (both refuse dtype ≥ 4; `c3_q4g32_test.cpp` untouched and green)
- [x] Extend `quant/c3_q8g32_test.cpp`: spike's four cases + mixed-pack container cases (65 checks, 0 failures)
- [x] Register `c3_q8g32_test` (standalone `quant/` CMakeLists + the cascade3 top level, Fork check's ctest); standalone ctest 4/4
- [x] `quant/c3_quantize.cpp`: `--q8-trunk` (+ `--q8-trunk-no-embed` per reviewer), Q8G32 data-bytes case, 4th stats bucket + embeddings-bytes line, `dtype_name` + summary cases, per-tensor relative-RMS worst-10 with the embedding row, help text; synthetic end-to-end check green
- [x] `c3_main.cpp`: `PackSource::open` on the Q8G32-aware parse; Q8G32 case in `f32_plan`; dequant branch in `f32_vec_entry`; explicit refusals in `bf16_plan`/`bf16_bytes_entry`; `dtype_name` case; `want_fp` opens for the pack's Q8G32 view; embed branch dequantizes a Q8G32 table to FP32 at load
- [x] Full CPU build + CTest green: `ctest 16/16` (the new test included) on the sandbox
- [x] Cleanroom + compile checks: `check_no_ggml --sources` = 0 problems; `check_no_mmq` on the built engine = clean; Docker CUDA compile (CUDA 13.0.2, sm_89 + sm_120, `-Wall -Wextra`) = 57/57 targets, 0 errors
- [x] Download the BF16 shards (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, 13 shards + index + tokenizer) and the public v1 pack; v1 pack is 20,948,321,024 bytes with sha256 `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09` — matches the docs pin exactly
- [~] Quantize with `--q8-trunk` (detached, `.scratch/quantize-q8.log`, binary from branch HEAD `3cbbc900f` after the rebase onto `7880dc79b`); record pack size in bytes beside the v1 pack's 20,948,321,024, the per-dtype buckets (trunk + lm_head bytes in each, embeddings bytes alone), and the worst-10 relative-RMS list
- [ ] Dump both packs on the CPU backend over the six `-short` prompt files (6 × 64 ids = 384 positions per pack, ~1 h/pack; detached, up to 4 in parallel) plus `.scratch/france.ids` (ids `1 1784 8961 1307 5498 1395`, made with the repo's tokenizer path, round-trip verified); paste one load log line as the mixed-pack-loads-on-the-CPU-path proof
- [ ] Compare per pair with `tools/cascade3_pack_compare.py --json` (6 runs) + the overall aggregation + the "The capital of France is" -> " Paris" argmax check on both packs; paste the table and JSON; say in the PR that the table is 384 positions
- [ ] Write the short Q8G32 section in `docs/CASCADE3.md` (format, dtype 3, flag, measured sizes and quality numbers, "CUDA loader is the next ticket"; no speed or VRAM-fit claims anywhere)
- [ ] Rebase onto `main` (say which commit), fill the PR template in order with the run/not-run lists (exact command, machine, count per check; Not run: Metal build, GPU run of any kind, `tools/check`), open the `[Engine]` PR against kingdonb/Strata only
- [~] PR 1 proposed (slice 1: format + container dtype + tests, branch `feature/001091-cascade-3-q8g32-trunk` @ `2bdebee46`, awaiting approval); PR 2 (slice 2) proposed after the measurements land
