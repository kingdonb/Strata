# Implementation Tasks: Cascade-3 CUDA: complete the OOM recovery

## Setup

- [ ] Branch off the latest `main` and record the rebase-point SHA
- [ ] Baseline CPU build + ctest (`.scratch/build-c3`); record the green count
- [ ] Docker CUDA compiles sm_89 and sm_120 on the unmodified tree; record the warning baseline
- [ ] Pack present or downloaded (see requirements Open Question 1); `vram_hog` holder binary built; prompts tiled past 32,768 and 65,536 into `.scratch/`

## Reproduce first (record each in `.scratch/evidence-001126.md`; name non-reproducers in the PR)

- [ ] R1a/R1b: forced OOM at the shrinking retry / the pool rebuild leaves the sticky error; the next healthy launch reports the stale error
- [ ] R2: the OOM fallback frees the pool while the previous no-logits chunk's expert kernels are still in flight
- [ ] R3: an injected prefix-copy failure leaks the new buffers and leaves the engine pool-less after an early release
- [ ] R4: a sampled request's error line lacks the note; the note says "released 0 pool slots" when there was no pool; a stale note rides a later unrelated error
- [ ] R5: a refused start (bad flag) exits 2 with an empty log and the server's transient path retries 3× with the reason lost
- [ ] R6: the workspace drop (NVIDIA doc citation; reproduce only if cheap — cuBLAS has no workspace getter)

## Fixes

- [ ] F1 `alloc_dev_clean_` helper; use it in both alloc loops (G ~3038, `rebuild_pool` G ~2922); consume in `take_ckpt_pair_` (C ~4422) and `graphs_fail_` (G ~3743)
- [ ] F2 synchronize the caller's stream and `h2d_stream_` before the fallback pool free (G ~2938); correct the comment at G ~2833
- [ ] F3 prefix-copy failure exit: unwind + rebuild + consume + return (the three memcpy checks, G ~2985/2998/3002)
- [ ] F4 note appended in `sample_next_` (C ~3026); honest note text (released vs no pool); clear the note before `ensure_kv_capacity_`'s early returns
- [ ] F5 `die()` writes the reason to stderr too (C 241); refused-start ctest (unknown flag → stderr reason + non-zero exit), gated on `STRATA_CASCADE3_MAIN` and `NOT WIN32`
- [ ] F6 (stretch) workspace re-set in the three wrappers after each `cublasSetStream`; fail-open clears `blas_.ws/ws_bytes`; bail out with the reason if it exceeds a few lines

## Tests (each new test red without the fix, green with it; paste both)

- [ ] `c3_gpu_oom_fallback_cuda_test.cu` with the `test_fail_next_allocs` hook: the three cases (fits-after-failure + same tokens; fails-for-good + note + next request; rebuild fails once then fits); registered in `gpu/CMakeLists.txt`
- [ ] Refused-start ctest red before the F5 change, green after
- [ ] Existing suites stay green (CPU ctest count unchanged)

## Validation + PR

- [ ] Real pack before/after: prompts past 32,768 and 65,536 at `--ctx 131072 --slots 1`; `[c3] kv tier` lines and `nvidia-smi` free bytes captured both ways; the holder used if the card does not run short alone
- [ ] `nvidia-smi` checked before every GPU run; the wait protocol (5 minutes × up to 6) if another task holds memory; nothing killed
- [ ] Both CUDA compiles clean; CPU ctest green; cleanroom check 0 problems
- [ ] Rebase onto the latest `main` (state the commit); PR titled `[Engine] …`, filling the template verbatim, with per-check commands/machines/counts and a "Not run" list
- [ ] `.scratch/` build junk cleaned; the evidence file stays out of the commit
