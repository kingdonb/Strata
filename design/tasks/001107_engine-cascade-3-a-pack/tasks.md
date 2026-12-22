# Implementation Tasks: Cascade-3 Pack-vs-Pack Quality Harness (Logits Dump + KL / Top-1 Compare)

> Scope cut by review (2026-12-22): this ticket is **slice 1 only** — the dump writer, the CPU
> pack road, the flag, the ctest and the real-pack validation. Slice 2 (the compare tool, its
> pytest, the prompt files, the docs section and the fork-check line) is ticket
> spt_01maff0dpvpcjwyp7v85bdvk48. The header format stays exactly as design.md Decision 2 says,
> because slice 2 builds to it.

## Engine: the dump writer (slice 1)

- [x] Add `engine/src/cascade3/c3_logits_dump.hpp`: format constants, the 256-byte header write/parse, a
      self-contained SHA-256, FP32->FP16 round-to-nearest-even encode, a buffered row writer, and a minimal
      reader with the magic/version/dtype/size checks and one-line refusal reasons. (602 lines; the header's
      field 80 became a reserved 0 - no timestamp - so two runs of the same weights + token file produce
      byte-identical files, which is what the ticket's cmp/sha256 pass wants.)
- [x] Extend `WeightSource` in `c3_main.cpp` with the pack branch: `open_pack` (wrapping `PackSource`),
      `info()`/`f32()`/`bytes()` dispatch, the trunk FP32/BF16 gate, Q4G32 routed experts allowed through
      `ExpertCache::ensure`'s existing `f32()` reads. Serve paths unchanged. LEARNING: `PackSource` lived inside
      `#if defined(STRATA_CASCADE3_HAS_GPU_ENGINE)` - a CPU-only build had no pack reader at all. Hoisted it
      (with the quant include) out of the guard so every build compiles the pack road; that relocation is ~400
      lines of pure motion, net c3_main change is ~+245.
- [x] Add `--logits-dump FILE` to args/usage/validation: its own mode, exclusive with `--serve`/`--plan-only`/
      `--prefill-parity`/`--graphs-parity`, requires a weight source and `--parity-tokens-file`; add
      `CpuEngine::run_dump_tokens` (fresh slot-0 state, teacher forcing, per-row sink) and `run_dump`
      (load -> run -> close, the `[c3] dump: ... (T tok/s, token sha256 ...)` line, exit 2 on errors).
- [x] Add `engine/src/cascade3/c3_logits_dump_test.cpp` on the e2e's synthetic model (real config, width 2688,
      vocab 256, seeded weights): SHA-256 known vectors, FP16 RNE cases, header fields, row round-trip vs the
      live FP32 logits, byte-identical rerun, truncated-file refusal; registered in CMakeLists with TIMEOUT 300.
- [x] Green locally: build + full ctest 15/15 (including the new test); `python3 tools/check_no_ggml.py
      --sources` reports 0 problems.

## Validation on the sandbox (slice 1's Done-when, per review)

- [x] Fetch the real pack to `.scratch/` (HF `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` /
      `cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes) - sha256 verified
      `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`.
- [x] Measure the dump run with `--expert-cache-mb 4096` and `--expert-cache-mb 32768` over a 20-id token file
      (one expert pair is ~38 MiB FP32, a token wants up to 138, so 4096 thrashes); report tok/s for both,
      put the faster command in the PR. Do not change the default. — RESULT: 0.11 tok/s at 4096 (176.5 s),
      0.07 at 32768 (293.4 s): the default wins on this sandbox (a spread-id 20-token dump barely reuses
      experts; the 32 GB LRU fights the 20 GB pack's page cache). The faster command is the default one —
      no flag needed.
- [x] Build the CPU-only binary, then dump a 64-id token file twice with `--backend cpu` at the faster cache
      size (timeout-wrapped) and compare the two dump files byte for byte (`cmp` / `sha256sum`): byte-identical
      is the pass — if not, the CPU path is not deterministic; report and stop. — RESULT: PASS. `cmp` clean;
      both files sha256 `1029ea61a53d3ad5ee30e4fc8cd14a5884fdc4a372cfedf6ed9c9c251c8078f3`; 0.12 tok/s per run
      (550.5 s / 546.4 s), weights load ~19 s.
- [x] Report the top-1 id of the last row for "The capital of France is" if its ids are at hand from an earlier
      parity run (they are not in this fresh sandbox — say so in the PR if not). — Not run; no ids on hand.
- [x] Docker CUDA compile check of the changed shared code
      (`docker run --rm -v /home/retro/work/Strata:/w -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04`, CMake with
      `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall -Wextra`) — compile only, no GPU run.
      — RESULT: exit 0; the one warning is pre-existing in untouched `runtime/c3_forward.hpp:168`.

## Ship

- [x] Run the fork-check steps locally: cleanroom (`tools/check_no_ggml.py --sources` → 0 problems), the fork's
      pytest line (292 passed, 1 skipped, 369 subtests in 2:38 — the line's files are untouched by this slice),
      the CPU build + ctest (15/15 including the new dump test).
- [x] Rebase onto `main` at 86e486657 (the branch is one commit on top of it; `git merge-base --is-ancestor
      origin/main HEAD` → mergeable), pushed `feature/001107-engine-cascade-3-quality`, PR proposed:
      "[Engine] Cascade-3: --logits-dump, the pack-quality harness's writer (slice 1)", template filled in order
      with the Passed / Failed / Not run lists.

## Not in this ticket (slice 2, spt_01maff0dpvpcjwyp7v85bdvk48)

- `tools/cascade3_pack_compare.py` + `tools/test_cascade3_pack_compare.py` + the fork-check pytest line.
- `tools/cascade3_prompts/` (2 prose, 2 code, 2 JSON/tool-call, ~300 ids, BOS 1 prepended) + README.
- `docs/CASCADE3.md` "Comparing two packs" section.
