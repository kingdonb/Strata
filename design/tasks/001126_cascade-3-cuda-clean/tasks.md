# Implementation Tasks: Cascade-3 CUDA: complete the OOM recovery

Reviewer-corrected plan (2026-12-24): the hook fails by 1-based alloc call numbers (a bit
mask), not a count; the test uses a BF16 cache and says so; cases 0-4 with the red parts
named; fixes 1-5 with the on-card tests open for review first, then the real-pack runs.

## Setup

- [x] Feature branch `feature/001126-cascade-3-cuda-complete` off `main` (5f1ad3902 or newer); record the SHA — branched at 5f1ad3902 (pre-created), fast-forward merged to origin/main 49ef84e16
- [x] Baseline CPU build + ctest (`.scratch/build-c3`); record the green count in `.scratch/evidence-001126.md` — ctest 18/18, 22.14 s
- [x] Docker CUDA compiles sm_89 + sm_120 on the unmodified tree (warning baseline) — sm_89 red-build clean, 0 warnings; sm_120 runs with the fixes

## Tests first (hooks, then red evidence)

- [x] Test-only hooks in C3GpuEngine: `test_fail_alloc_calls(mask)` (1-based alloc call numbers; each trigger plants a real impossible cudaMalloc and records its rc + cudaPeekAtLastError) and `test_fail_prefix_copy()`; the test asserts the plant really failed and really left an error
- [x] On-card test `gpu/c3_gpu_oom_fallback_cuda_test.cu` (BF16 cache, small block pattern ending in an expert block, >=1 attention + >=1 Mamba), driven through `restore_slot_kv_prefix` + one launch that reads the last error:
  - [x] Case 0: growth fits at once, only the pool alloc fails once (mask {2}) — RED without fix 1 (stale error on the next launch)
  - [x] Case 1: fail call 1, pass call 2, fail call 3 (mask {1,3}) — RED without fix 1 (the pool alloc's leftover at step 4)
  - [x] Case 2: fail calls 1,2 (mask {1,2}) — guard (green both ways: this exit already clears); RED parts: the note's text with no pool (a resident_expert_slots = 0 engine) and the stale note riding a later gate entry
  - [x] Case 3: fail calls 1,2,3 (mask {1,2,3}) — guard (rebuild fails once then fits; green both ways)
  - [x] Case 4: `test_fail_prefix_copy()` after an early release — RED without fix 3 (error comes back, pool_slots() back, vram_bytes_ back, next request succeeds)
- [x] Reds recorded against the hook-only build; greens after the fixes; both pasted in the PR — reds recorded (56 checks, 8 failures, all expected); greens pending the fixes

The probe: `cudaPeekAtLastError()` after each armed growth (the exact invariant the launch helpers read) plus `preload_expert_vram` as the still-works stream op; no weightless kernel launch is public, so the trunk (prefill_chunk/decode_step with synthetic weights) was NOT driven — said in the PR per the reviewer's fallback.

Test-vector lesson (cost one red-run iteration): a shorter save (10K) after a longer restore (20K) is NOT a byte prefix of the 10K snapshot — plane chunks live at p * chunk(kv_pos) offsets. The byte-identity asserts compare the FULL 20K prefix; the fixture self-checks the 10K round-trip before the growth.

## Code: fixes 1-5

- [x] F1 `alloc_dev_clean_` used for EVERY allocation in `ensure_kv_capacity_` (new KV buffers included); remove the two loose `cudaGetLastError()` calls (after the retry, on the failure exit); consume in `take_ckpt_pair_` (C 4422); `graphs_fail_` reads the pending error and logs it when it is not the rc already logged
- [x] F2 sync the caller's stream + `h2d_stream_` before the fallback pool free (G 2938); on a failed sync: return that error, pool intact, no free, no retry; correct the comment at G 2833 (no red test — say "from reading the code and NVIDIA's reference" in the PR)
- [x] F3 prefix-copy failure exit: unwind_new_buffers + rebuild_pool + return rc (G 2985/2998/3002) — the walk moved verbatim into `run_copy_walk_` (the macros keep their return-from-walk semantics), the call site takes the shared exit
- [x] F4 note appended in `sample_next_` (C 3026); note text says what happened (released vs no pool); clear the note at the top of `ensure_kv_capacity_`, before the early returns
- [x] F5 `die()` prints the reason to stderr only (no double print), exit 2; refused-start ctest (unknown flag → stderr reason + non-zero exit), gated `STRATA_CASCADE3_MAIN` + `NOT WIN32`, red before the change
- [x] F6 cuBLAS workspace: LEFT OUT with the reason — it is more than a few lines (C3GpuBlas members + three wrappers + the fail-open state) and it can shift cuBLAS algorithm choices (numerics-evidence territory: Golden-36 KLD would be needed; not in this ticket). The next ticket can take it with parity runs.

## Validation + PR

- [x] Both CUDA compiles clean (sm_89, sm_120); CPU ctest green; cleanroom check 0 problems — sm_89: 0 warnings; sm_120: 0 warnings; ctest 20/20 after the merge (main's quantize-align test included); cleanroom 0 problems
- [x] On-card green: the OOM-fallback test 56 checks all passed; the kvq regression 98 checks all passed
- [x] Pack: verified copy downloaded — 20,948,321,024 bytes exact, sha256 7078e81d36ad…d6b09 matches; 200 GB disk was free
- [x] Real-pack before/after: prompts past 32,768 (40k) and 65,536 (70k) at `--ctx 131072 --slots 1`; `[c3] kv tier` lines + nvidia-smi traces captured for all four; before/after behaviorally identical on the required runs (the 70k third rung OOM'd and recovered in both); the pressure pair (a working 200-MiB mid-flight holder) additionally shows the fix's effect: before's GEN1 dies mid-prefill on the stale error (no note), after's GEN1 completes the prefill and its follow-up runs clean — all in `.scratch/evidence-001126.md`
- [x] nvidia-smi wait protocol before GPU runs; nothing killed (the other process's 85 MiB holder untouched)
- [x] Rebase onto the latest main — merged origin/main 590ce8ca7 (newer than the named 71464e8ac) as merge commit 551faaa8a, no conflicts, no edits to .github/workflows/ or terminal/data/settings-register.json; branch pushed; PR #205 open, CI green
- [x] Reviewer round 2: the three exit/note edits (the copy-failure exit syncs the stream before unwinding, the settle exit reads the last error like every exit, the no-pool note says "0 slots") — commit 00dee66e0, sm_89 + sm_120 0 warnings, the on-card test 56/56, kvq 98/98, ctest 20/20, pushed
- [x] The 16-GB-shape runs: greedy tokens identical across after/before × held/unheld (all four cells); the forced-failure pair reported including the failed runs (the fatal boundary checkpoint — shared unchanged code, the next ticket's scope; the holder now descends its ask until it fits)
