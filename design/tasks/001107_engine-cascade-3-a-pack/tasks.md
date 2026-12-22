# Implementation Tasks: Cascade-3 Pack-vs-Pack Quality Harness (Logits Dump + KL / Top-1 Compare)

## Engine: the dump writer (slice 1)

- [ ] Add `engine/src/cascade3/c3_logits_dump.hpp`: format constants, the 256-byte header write/parse, a
      self-contained SHA-256, FP32->FP16 round-to-nearest-even encode, a buffered row writer, and a minimal
      reader with the magic/version/dtype/size checks and one-line refusal reasons.
- [ ] Extend `WeightSource` in `c3_main.cpp` with the pack branch: `open_pack` (wrapping `PackSource`),
      `info()`/`f32()`/`bytes()` dispatch, the trunk FP32/BF16 gate, Q4G32 routed experts allowed through
      `ExpertCache::ensure`'s existing `f32()` reads. Serve paths unchanged.
- [ ] Add `--logits-dump FILE` to args/usage/validation: its own mode, exclusive with `--serve`/`--plan-only`/
      `--prefill-parity`/`--graphs-parity`, requires a weight source and `--parity-tokens-file`; add
      `CpuEngine::run_dump_tokens` (fresh slot-0 state, teacher forcing, per-row sink) and `run_dump_cpu`
      (load -> run -> close, the `[c3] dump: N tokens in S s (T tok/s)` line, exit 2 on errors).
- [ ] Add `engine/src/cascade3/c3_logits_dump_test.cpp` on the e2e's synthetic model (real config, width 2688,
      vocab 256, seeded weights): SHA-256 known vectors, FP16 RNE cases, header fields, row round-trip vs the
      live FP32 logits, byte-identical rerun, truncated-file refusal; register it in
      `engine/src/cascade3/CMakeLists.txt` with a timeout.
- [ ] Green locally: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja
      -DSTRATA_CASCADE3_MAIN=ON` + build + `.venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure`;
      `python3 tools/check_no_ggml.py --sources` reports 0 problems.

## Tool, prompts, docs, CI (slice 2)

- [ ] Add `tools/cascade3_pack_compare.py`: header validation + refusals (exit 1), streaming float64 metrics
      (mean/p99/max KL baseline->candidate, top-1 agreement %, 5 worst positions), fixed-width table by default,
      `--json` for machine output, exit codes 0/1/2.
- [ ] Add `tools/test_cascade3_pack_compare.py`: synthetic small-vocab dumps with an analytically known KL matched
      to 1e-5; identical dumps -> KL 0 and 100% top-1; mismatched token files refused; table and JSON agree; a
      sanity block on the committed prompt files (parse, 250-350 ids, in [0, 131072), text exists).
- [ ] Author `tools/cascade3_prompts/`: prose-01/02, code-01/02, json-01/02, each `.txt` + `.ids` (~300 ids,
      250-350, BOS id 1 prepended, decode round-trip verified, ids wrapped 16 per line), plus a README recording
      the exact authoring commands and the tokenizer.json's sha256.
- [ ] Add the pytest file to `.github/workflows/fork-check.yml`'s pytest line; add the short "Comparing two
      packs" section to `docs/CASCADE3.md`: the two commands, what the metrics mean, and the size math
      (256 KiB/row, 2,000 rows ≈ 500 MiB).

## Validation on the sandbox (the ticket's Done-when)

- [ ] Fetch the real pack to `.scratch/` (Helix filestore, or HF
      `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` / `cascade3-q4g32-bf16trunk.c3q`) and verify its
      sha256 `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`.
- [ ] Build the CPU-only binary (`-DSTRATA_CASCADE3_MAIN=ON`), then dump one prompt file (e.g.
      `tools/cascade3_prompts/prose-01.ids`) twice with `--backend cpu` (timeout-wrapped) and compare the two
      dumps: expect KL exactly 0 and 100% top-1 — if not, report the CPU path is not deterministic and stop.
- [ ] Record the dump tok/s and the `lscpu` model line for the PR body (the next tickets' prompt-set sizing
      input), plus the dump duration and RAM high-water if easy to capture.
- [ ] Docker CUDA compile check of the changed shared code
      (`docker run --rm -v /home/retro/work/Strata:/w -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04`, CMake with
      `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall -Wextra`) — compile only, no GPU run.

## Ship

- [ ] Size checkpoint: `git diff --stat` on code+tests; if over ~600 lines, split per design.md "Size and
      slicing" (engine slice first) and say so in the task notes.
- [ ] Run the fork-check steps locally: cleanroom, the pytest line including the new test, the CPU build + ctest.
- [ ] Rebase onto `main` (record which commit), push to kingdonb/Strata, open the `[Engine]` PR with the fork's
      template filled in order: what was run (exact commands, machine, counts — e.g. ctest N/N, pytest N passed)
      and the Not run list (Metal build, sm_120 on hardware, GPU dumps, the real HF reference, real-card
      benchmarks).
