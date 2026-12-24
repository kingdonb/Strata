# Design: Cascade-3 CUDA: complete the OOM recovery

## Where things stand

`ensure_kv_capacity_` (G 2843-3063) is the engine's one runtime VRAM dance: (1) allocate the new tier's buffers while everything old is live — on `cudaErrorMemoryAllocation` with a pool present, release the pool, retry once, else rebuild the pool at its old size; (2) copy every slot's written prefixes plane-by-plane D2D and synchronize; (3) free the old pool (skipped when released early) and old KV; (4) reallocate the pool minus the tier delta; (5) swap pointers, log the rung. A failed growth sets `growth_note_`, read back through `c3_gpu_bridge_last_note` (`c3_gpu_bridge.cu:226`).

The sticky-error mechanism the fixes lean on: every launch helper ends in `return cudaGetLastError()` (e.g. `c3_gpu_launch_embed_gather`, G 302-311). A CUDA error stays "last" until someone reads it — `cudaGetLastError` returns it and resets it — so one unhandled `cudaMalloc` failure makes the next healthy launch report it.

## The six fixes

### 1. No leftover CUDA errors (findings a-d)

New private helper beside `alloc_dev_` (G 2062):

```cpp
// alloc_dev_ plus the sticky last-error consumed on failure: the error is this call's own
// and its code is returned to the caller, who handles it (every caller checks rc).  Without
// the consume, the NEXT healthy launch reports it (the launch helpers end in
// return cudaGetLastError()).
cudaError_t alloc_dev_clean_(void** dst, size_t bytes);
```

Used by both alloc loops, where each failed attempt is handled by shrinking one slot:

- the shrinking retry after a successful growth (G 3038-3040) — today a failed attempt leaves the error set and the next `prefill_chunk` dies in `c3_gpu_launch_embed_gather` with "out of memory" and no note;
- `rebuild_pool()`'s loop (G 2921-2923) — today its failures are consumed on the alloc-failure exit (G 2956) but NOT on the sync-failure exit (G 3009-3012), and would not be on the new copy-failure exit either; consuming inside the loop covers every exit.

The two existing consumes (G 2942, 2956) stay: they consume the first failed attempt's error, whose code `alloc_rc` carries — a looked-at error.

- `take_ckpt_pair_` (C 4422-4461): after a failed `cudaMalloc` pair and its cleanup `cudaFree`s (C 4441-4446), consume the pending error before returning false — the caller (`save_interior_checkpoint_`, C 4509) logs and skips, so the error was handled and must not poison the next launch. (The sibling `take_ckpt_pair_` at C 1739 is the CPU-path class — host vectors, no `cudaMalloc` — out of scope.)
- `graphs_fail_` (G 3735-3746): after logging `rc`, consume the pending last-error with a comment — the normal case is the capture error itself, just logged, so the direct re-run this fail-open exists for starts clean.

Rule applied everywhere: clear only an error this code caused and handled; never clear one it did not look at.

### 2. Free the pool only after the work has ended

The fallback (G 2933-2941) frees `d_expert_pool_` with no wait first. But the gate runs FIRST in every entry point, and the previous step's work can still be running:

- `prefill_chunk` returns without a synchronize when it needs no logits (verified: `if (!need_logits) return cudaSuccess;`, G 4425); the model's last block is a MoE block (`DEFAULT_PATTERN` ends in `E`), so the previous chunk's expert kernels can still be reading the pool. The per-block id readback sync (~G 4079) is mid-chunk; everything after it — the last block's expert GEMMs and combine — is unsynchronized.
- `decode_step_impl_`'s miss fills copy into the pool on `h2d_stream_` (G 3294-3299, 3344-3348): event-ordered before the reads on the caller's stream, but the copy itself can still be mid-flight on `h2d_stream_` after the caller's stream has drained.

Fix: in the fallback, before `free_dev_(&d_expert_pool_ ...)`:

1. `cudaStreamSynchronize(stream)` — the caller's stream (the previous chunk's/step's kernels);
2. `cudaStreamSynchronize(h2d_stream_)` when non-null — an in-flight pool fill.

If either synchronize fails, take the no-free road: return the synchronize's error with the pool intact (the request errors, serving continues at the old tier — the growth's own contract).

Also correct the comment at G 2833-2835: growth does NOT run "where the stream holds nothing else" — the gate runs at the start of a step, while the stream may still hold the previous step's kernels; that is exactly why the free synchronizes first. (`cudaFree` only "may perform implicit synchronization" per the CUDA docs; the caller must ensure accesses have completed.)

Note: the success path's frees (G 3019-3029) sit behind the copy + `cudaStreamSynchronize(stream)` at G 3008, and every pool fill on `h2d_stream_` is event-ordered before a read on the caller's stream — they are already safe. The implementer re-verifies that ordering claim at the prefill/decode fill sites and says so in the PR.

### 3. The prefix copy's failure exit

The three `C3_GPU_CUDA_CHECK(cudaMemcpyAsync(...))` checks in the copy walk (G 2985, 2998, 3002) return straight out on failure: the new buffers leak and, after an early release, the engine is left with no pool. Replace the three bare checks with a small local exit that does what the failed synchronize a few lines below (G 3009-3012) does: `unwind_new_buffers(); if (pool_freed_early) rebuild_pool();` consume the pending last-error; return the copy's rc.

### 4. The growth note

- `sample_next_` (C 3026-3058): append the note exactly as `decode_tok_` (C 4707) and `prefill_chunk_` (C 4743) do — `err += " (" + note + ")"` when non-empty. Today a sampled request shows no numbers when a growth fails.
- The note text (G 2957-2965) always says "released %d pool slots … and retried", also when `pool_before == 0` (nothing existed to release — `--vram-experts-mb 0`). Two honest variants: one when a pool was released, one when there was none.
- Move `growth_note_.clear()` (today G 2861) to the top of `ensure_kv_capacity_`, before the early returns (G 2846-2848), so a failed growth's note cannot ride a later, unrelated error.

### 5. A refused start says why

- `die()` (C 241-245): write the reason to stderr as well (`std::fprintf(stderr, …)`, flushed); keep the stdout line. Grep found no reader of the stdout line in `terminal/`, `tools/`, the ctests or the docs, so keeping it changes nothing anywhere; the exit code stays 2.
- Effect (no `server.py` change, per the ticket): the engine's stdout is the protocol pipe and stderr is the log (`stdout=PIPE, stderr=self.log`, server.py ~1118). `transient_start_failure` (server.py 649-670) treats "no engine lines in the log + rc != 1" as a transient GPU-runtime failure and retries 3×; with the reason on stderr the log is non-empty, so the start fails once with its real reason.
- Shape reference: `ds4_main.cpp` prints usage/errors to stderr (lines 116, 2638).
- New ctest: run the built `strata-cascade3` binary with `--no-such-flag`, assert a non-zero exit and a non-empty stderr containing `error:`; register it only when `STRATA_CASCADE3_MAIN` is on (the binary's own gate, CMakeLists ~224), POSIX only (`if(NOT WIN32)`), stderr captured via the shell's `2>` redirection.

### 6. The cuBLAS workspace (stretch — bail out allowed)

- Defect: `init` sets a 4 MiB workspace once (G 2475-2481); each wrapper (`gemv_bf16`/`gemv_f32`/`gemm_bf16`, G 2021/2035/2047) calls `cublasSetStream` first, which per NVIDIA "unconditionally resets the cuBLAS library workspace back to the default workspace pool" — the explicit workspace has been dead since the first call. Upstream `engine/src/prefill/gemm.cu` `set_stream()` (~1181) re-sets it after every `cublasSetStream` ("cublasSetStream resets the workspace on both entry and return") — copy that shape.
- Shape: store `void* ws = nullptr; size_t ws_bytes = 0;` in `C3GpuBlas` (hpp 723); init fills them after the workspace alloc; each wrapper, after a successful `cublasSetStream`, calls `cublasSetWorkspace(handle, ws, ws_bytes)` when `ws_bytes > 0`. `graphs_fail_` (G 3742-3743) additionally clears `blas_.ws/ws_bytes` to 0 beside its `cublasSetWorkspace(handle, nullptr, 0)` — that makes the fail-open deliberate: from then on every call keeps cuBLAS's default pool, which is the direct road's "today" configuration the comment describes.
- Bail-out: if this lands past a few lines (more than ~30 changed), leave it out of the PR and say so in the ticket and the PR.

## The tests

### Test-only hook

Public, test-only — no env var, no flag:

```cpp
// hpp, beside the engine's public API:
// Test-only: fail the next N alloc_dev_ calls.  Each trigger performs a REAL impossible
// cudaMalloc first (so the sticky last-error is planted exactly as a real OOM leaves it),
// then returns cudaErrorMemoryAllocation.  0 = never fail.
void test_fail_next_allocs(int n) { test_fail_alloc_next_ = n; }
int test_fail_alloc_next_ = 0;
```

In `alloc_dev_` (the single choke point — every growth and pool alloc goes through it):

```cpp
if (test_fail_alloc_next_ > 0) {
    --test_fail_alloc_next_;
    void* p = nullptr;
    (void)cudaMalloc(&p, (size_t)-1);   // plants the sticky last-error a real OOM leaves
    return cudaErrorMemoryAllocation;
}
```

The planted sticky error is what makes the tests honest: a synthetic "return an error" without it leaves no last-error to leak, and the leftover-error cases would pass even without the fix.

### On-card test: `engine/src/cascade3/gpu/c3_gpu_oom_fallback_cuda_test.cu`

Modeled on `c3_gpu_kvq_cuda_test.cu` case 4: a real `C3GpuEngine` from a tweaked `C3GpuConfig::cascade3_default()`, `init(cfg, resident_slots, g_stream, err)`, growths forced through `restore_slot_kv_prefix` with deterministic splitmix fills, the `check()` helper, skips cleanly without a card; registered in `gpu/CMakeLists.txt` like its siblings. A small custom `block_kinds` pattern (a few M/A/E blocks) keeps the pinned expert store small; synthetic device weights attached through the public `attach_weights` (hpp 797) drive real `prefill_chunk`/`decode_step`. Trace the bridge's attach path (`c3_gpu_bridge_attach_weights`) for how `h_expert_store_` is filled from the attached MoE weights and mirror it.

Cases:

1. **Growth fails once, then fits.** Hook = 1 before a growth-forcing step. The step succeeds through the fallback; the next two `prefill_chunk` calls and one `decode_step` return the same tokens as a no-failure run of the same steps (greedy argmax, exact compare). Without the fix: the shrinking retry leaves the sticky error and the next chunk fails "out of memory" — red.
2. **Growth fails for good.** Hook = large. The growth returns OOM; `last_growth_note()` is non-empty and its text says what happened; the pool is rebuilt at its old size (`pool_slots()` back to the pre-growth count); the next request-shaped call (`restore_slot_kv_prefix`) succeeds with a clean last-error. Without the fix: the next request dies on the stale error — red.
3. **Pool rebuild fails once, then fits.** Hook = 2 (first alloc fails, retry fails → failure exit → the rebuild's first alloc fails → shrinks → fits one slot down). Assert the returned error carries the note, `pool_slots()` matches the expected shrunk count, and the next request succeeds. Without the fix: the rebuild's failed alloc poisons the next request — red.

### CPU test: refused start

The ctest of fix 5 is the no-card test — it needs only the `strata-cascade3` binary, which the CPU preset already builds. Existing suites stay green (record the ctest count before and after). Red-without-fix for it: before the `die()` change, stderr is empty and the assertion fails.

## Validation recipe

Per the project rules (sections 2-6), reusing ticket 001117's recipe:

- CPU build + ctest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure`. Skip `tools/check --only py-tests` and full `tools/check` (sandbox policy).
- Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- CUDA compiles (the host has no nvcc): `docker run --rm -v /home/retro/work/Strata:/w -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04 …`, once `-DCMAKE_CUDA_ARCHITECTURES=89` and once `=120`, `-Wall -Wextra`, no new warnings.
- On-card runs: copy the test binary plus `/usr/local/cuda/lib64/lib{cudart,cublas,cublasLt}.so.13*` and `/usr/lib/x86_64-linux-gnu/libstdc++.so.6*` into `.scratch/cudalibs/`, then `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 30 ./.scratch/cudalibs/<binary>` on the host (`/dev/nvidia0` is reachable; `docker run --gpus` fails under rootless Docker).
- Real pack before/after: `strata-cascade3 --serve --pack <pack> --backend cuda --ctx 131072 --slots 1`; one prompt past 32,768 and one past 65,536 tokens (tile `prose-02.ids` as 001117 did); capture the `[c3] kv tier` lines and `nvidia-smi` free memory before and after the fix. `--vram-experts-mb` alone is the wrong direction (it shrinks the pool, which RAISES post-startup free VRAM); pair it with a holder process — the ~20-line `vram_hog` cudaMalloc-and-sleep binary from 001117, started at ~2 GiB — so the card actually runs short.
- GPU shared: check `nvidia-smi` before every GPU run; if another process holds memory, wait 5 minutes and re-check, up to 6 times; never kill a process we did not start; keep the model loaded only while measuring. The `c3-quantize-align-experts` ticket may be running.

## Learnings for the next agent

- The `nvidia/cuda:13.0.2-devel-ubuntu24.04` image ships NO cmake/ninja: `apt-get update -qq && apt-get install -y -qq cmake ninja-build` inside the container run first (each `docker run` starts fresh; ~40 s).
- A shorter save after a longer restore is NOT a byte prefix of the shorter snapshot: the snapshot's plane chunks sit at `p * chunk(kv_pos)` offsets, so a 10K save after a 20K restore differs from the 10K snapshot past plane 0 even though everything is correct. Compare full prefixes at the same kv_pos. (Cost one red-run iteration here.)
- `decode_step` runs the KV gate BEFORE the weights check, so a weightless decode_step reaches the gate's tier-holds early return - the cleanest stale-note probe from a test that attaches no weights.
- The engine has no public weightless kernel launch: the on-card test's probe for "the next launch is clean" is `cudaPeekAtLastError()` (the invariant the launch helpers' tail reads) plus `preload_expert_vram` (a real stream op).
- The engine's error contract: the returned error code IS the handled error; whoever caused a CUDA error consumes the sticky last-error. Launch helpers ending in `return cudaGetLastError()` make any unhandled alloc failure surface on the NEXT healthy launch — which is why leftover-error bugs look like unrelated OOM failures.
- `alloc_dev_`/`free_dev_` (G 2062-2079) are the tracked alloc/free pair (`vram_bytes_` bookkeeping); any new alloc path belongs behind them.
- The gate (`ensure_kv_capacity_`) is the first thing every entry point runs, so "between steps" is not a quiet point for the stream — the previous step's tail (last block = MoE; no-logits chunks return unsynchronized at G 4425) is usually still in flight.
- The server reads engine stdout as the protocol pipe (INFO/READY) and keeps stderr as the log; anything an operator must see goes to stderr. `transient_start_failure` keys on the log's emptiness and the exit code (rc == 1 means "the engine said why"; anything non-zero with an empty log reads as transient).
- `take_ckpt_pair_` exists twice in `c3_main.cpp` — C 1739 is the CPU-path class, C 4422 the GPU serve class. Check which class a line number belongs to before editing.
- References for shape: upstream `engine/src/prefill/gemm.cu` (cuBLAS stream/workspace discipline), `engine/src/dsv41/ds4_main.cpp` (fatal-error channel discipline), `gpu/c3_gpu_kvq_cuda_test.cu` case 4 (a real engine on card).
- A synthetic test failure must plant the real side effect (here: the sticky last-error), or the test cannot be shown red without the fix.

## Implementation learnings (added during the build + runs)

- The `nvidia/cuda:13.0.2-devel-ubuntu24.04` image ships no cmake/ninja (see below) AND the plan's post-startup slack on the 20 GB card is ~500-550 MiB with the pool always room-limited (2,379-2,402 of 2,944 slots). The growth's step-4 pool rebuild ALWAYS fits here: the freed old KV exactly equals the tier delta, so the shrink-loop leftover cannot be forced with holders or `--vram-experts-mb` (capping the pool only RAISES the slack). What does force OOMs: nothing for rungs 1-2, the 70k prompt's third rung (asks 768 MiB > slack) deterministically, and — with a mid-flight 200-MiB holder (free ~130 MiB) — all three rungs PLUS the interior checkpoint pair allocs (~48 MB), which is the finding-1c site.
- A VRAM-holder process's CUDA context alone costs ~160-460 MiB before its allocation; a 512+ MiB holder cannot start into a ~550 MiB slack (both failed silently — capture the hog's output and check its rc). A 200-MiB holder holds; start it mid-flight (after READY, before the GEN) via the driver.
- The full strata-cascade3 binary links cudart STATIC — only libcublas/Lt + libstdc++ need copying to run it on the host. The check point's `-DSTRATA_CASCADE3_CUDA=ON` is the flag that links the GPU engine into the binary.
- The engine's serve protocol: `GEN <max_new> [key=value ...] <ids,csv,...>` on one line (c3_serve_proto.hpp c3_parse_gen); `[c3]` growth lines go to stderr, the protocol to stdout; `DONE <gen> <prompt> <ms> <tok/s> finish-reason`.
- The boundary checkpoint save is FATAL to the request when its pair alloc fails (unlike the interior saves' skip); that fatal path is the NEXT ticket's scope ("the state left behind by a failed request"). Under the 200-MiB holder both before and after error there — after only after completing the whole prefill, and its next request runs clean (the fix's real-pack effect).

## Risks

- The synthetic-trunk on-card test is the largest piece. If the synthetic weights/attach path fights back, the three fallback cases can still be driven request-shaped (`restore_slot_kv_prefix`); the trunk comparison is added as far as it goes, and the PR says what was and was not driven through the trunk.
- Finding 6 is the bail-out item; findings 1-5 are the contract.
- All findings are static analysis: one or more may not reproduce. Record every attempt in `.scratch/evidence-001126.md` (command + result) and name the non-reproducing ones in the PR — the ticket asks for exactly that.
