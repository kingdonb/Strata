# Implementation Tasks: Cascade-3 CUDA: complete the OOM recovery

Reviewer-corrected plan (2026-12-24): the hook fails by 1-based alloc call numbers (a bit
mask), not a count; the test uses a BF16 cache and says so; cases 0-4 with the red parts
named; fixes 1-5 with the on-card tests open for review first, then the real-pack runs.

## Setup

- [ ] Feature branch `feature/001126-cascade-3-cuda-complete` off `main` (5f1ad3902 or newer); record the SHA
- [ ] Baseline CPU build + ctest (`.scratch/build-c3`); record the green count in `.scratch/evidence-001126.md`
- [ ] Docker CUDA compiles sm_89 + sm_120 on the unmodified tree (warning baseline)

## Tests first (hooks, then red evidence)

- [ ] Test-only hooks in C3GpuEngine: `test_fail_alloc_calls(mask)` (1-based alloc call numbers; each trigger plants a real impossible cudaMalloc and records its rc + cudaPeekAtLastError) and `test_fail_prefix_copy()`; the test asserts the plant really failed and really left an error
- [ ] On-card test `gpu/c3_gpu_oom_fallback_cuda_test.cu` (BF16 cache, small block pattern ending in an expert block, >=1 attention + >=1 Mamba), driven through `restore_slot_kv_prefix` + one launch that reads the last error:
  - [ ] Case 0: growth fits at once, only the pool alloc fails once (mask {2}) — RED without fix 1 (stale error on the next launch)
  - [ ] Case 1: fail call 1, pass call 2, fail call 3 (mask {1,3}) — RED without fix 1 (the pool alloc's leftover at step 4)
  - [ ] Case 2: fail calls 1,2 (mask {1,2}) — guard (green both ways: this exit already clears); RED parts: the note's text with no pool (a resident_expert_slots = 0 engine) and the stale note riding a later gate entry
  - [ ] Case 3: fail calls 1,2,3 (mask {1,2,3}) — guard (rebuild fails once then fits; green both ways)
  - [ ] Case 4: `test_fail_prefix_copy()` after an early release — RED without fix 3 (error comes back, pool_slots() back, vram_bytes_ back, next request succeeds)
- [ ] Reds recorded against the hook-only build; greens after the fixes; both pasted in the PR

## Code: fixes 1-5

- [ ] F1 `alloc_dev_clean_` used for EVERY allocation in `ensure_kv_capacity_` (new KV buffers included); remove the two loose `cudaGetLastError()` calls (after the retry, on the failure exit); consume in `take_ckpt_pair_` (C 4422); `graphs_fail_` reads the pending error and logs it when it is not the rc already logged
- [ ] F2 sync the caller's stream + `h2d_stream_` before the fallback pool free (G 2938); on a failed sync: return that error, pool intact, no free, no retry; correct the comment at G 2833 (no red test — say "from reading the code and NVIDIA's reference" in the PR)
- [ ] F3 prefix-copy failure exit: unwind_new_buffers + rebuild_pool + return rc (G 2985/2998/3002)
- [ ] F4 note appended in `sample_next_` (C 3026); note text says what happened (released vs no pool); clear the note at the top of `ensure_kv_capacity_`, before the early returns
- [ ] F5 `die()` prints the reason to stderr only (no double print), exit 2; refused-start ctest (unknown flag → stderr reason + non-zero exit), gated `STRATA_CASCADE3_MAIN` + `NOT WIN32`, red before the change
- [ ] F6 cuBLAS workspace: decide at the end — leave out with the reason if more than a few lines

## Validation + PR

- [ ] Both CUDA compiles clean (sm_89, sm_120); CPU ctest green; cleanroom check 0 problems
- [ ] Pack: reuse an earlier copy (verify 20,948,321,024 bytes + sha256 7078e81d…) or download from kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata after checking free disk
- [ ] Real-pack before/after: prompts past 32,768 and 65,536 at `--ctx 131072 --slots 1`; `[c3] kv tier` lines + nvidia-smi free bytes; holder process if the card does not run short alone (after the PR opens; results pushed to it)
- [ ] nvidia-smi wait protocol before GPU runs; nothing killed
- [ ] Rebase onto the latest main; PR text (template headings in order, Passed / Failed / Not run) written into the task; propose the PR
