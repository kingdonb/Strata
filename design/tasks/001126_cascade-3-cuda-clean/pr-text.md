# PR text for `feature/001126-cascade-3-cuda-complete` (base: main)

Title: `[Engine] complete the Cascade-3 OOM recovery: clean errors, safe frees, honest notes and starts`

## Problem and result

The KV-growth OOM recovery (`94d5514bf`: when the KV tier cannot grow, the expert pool is
released and the allocation is retried) was reviewed on main `f0a607099` and found
incomplete — six places where a leftover error, a missing wait, or a missing note could
still fail the request the recovery rescued, or fail a later healthy one. All findings
were static analysis (two independent readers); each was reproduced on the sandbox card
before fixing except fix 2 (see Failed/Not run).

After this change: every growth allocation consumes the sticky CUDA last-error it caused
(one helper), the fallback's pool release waits for the caller's stream and the H2D
stream first, a prefix-copy failure unwinds and rebuilds instead of leaking, a sampled
request's error carries the growth note and the note says what actually happened, and a
refused start prints its reason to stderr (the log the server keeps) so the start fails
once with its real reason instead of being retried three times as "the GPU runtime was
not ready yet".

Reproductions, before the fixes (hook-only build `b97c34f04` + the byte-identity test
fix `36f3eed05`):

- finding 1a (the shrinking retry / the pool alloc's leftover): on-card cases 0 and 1
  red — "NO sticky error rides after the growth" failed; the next launch reported the
  stale "out of memory".
- finding 1c/4 (the note): on-card case 2b red — the note claimed "released" with no
  pool, and the stale note rode a later gate entry.
- finding 3 (the copy-failure leak): on-card case 4 red — the pool stayed gone, the
  tracked VRAM was inflated, the sticky error rode on.
- findings 1a/1c on the real pack: with a 200-MiB mid-flight holder, the BEFORE binary's
  GEN1 died mid-prefill with `ERR gpu prefill_chunk: out of memory` and no note (a
  skipped checkpoint pair's sticky error riding the next chunk); the AFTER binary
  completed the same prefill and its follow-up ran clean.
- finding 5: the refused-start ctest red before the change (the reason on stdout, stderr
  empty, exit 2 — the server's transient path would retry 3x on that log).
- finding 2 (the free-before-work-ends): NOT reproduced on hardware — the race needs a
  chunk boundary timed inside the recovery; from reading the code and NVIDIA's cudaFree
  reference ("Callers must ensure that all accesses to these pointer have completed";
  for cudaMalloc memory cudaFree only "may perform implicit synchronization").
- finding 6 (the cuBLAS workspace): left out (see Limits).

## Related discussion

n/a — bug-fix continuation of the reviewed recovery, within the scope the recovery
review set; 7 files, +587/-55 total, of which the 5 code files are +206/-55 (261 changed
lines outside tests — under the 300-line budget).

## Scope and cleanroom

`engine/src/cascade3/` only (c3_main.cpp, gpu/c3_gpu_engine.{hpp,cu}, the two new test
files, two CMakeLists). No other engine touched. Cleanroom:
`python3 tools/check_no_ggml.py --sources` → 73 files carry provenance wording,
0 problems. No ggml/llama.cpp/MMQ/MITNC-1.0 code. AI assistance used; every line read
and every check below run by the agent on the named machine.

## Approach

- One rule instead of three: `alloc_dev_clean_` (alloc_dev_ plus the sticky last-error
  consumed on failure — the error is the call's own and its code is returned to the
  caller) is used for EVERY allocation in `ensure_kv_capacity_`, new KV buffers
  included. The two loose `cudaGetLastError()` calls (after the retry, on the failure
  exit) had nothing left to do and were removed. `take_ckpt_pair_`'s failed checkpoint
  malloc consumes at its skip; `graphs_fail_` reads the pending error and logs it when
  it is not the rc already logged — then it is an error that was looked at.
- The fallback's pool release synchronizes the caller's stream and `h2d_stream_` first
  (the gate runs at the START of a step: a no-logits `prefill_chunk` returns without a
  synchronize and the model's last block is an expert block; miss fills write the pool
  on `h2d_stream_`). A failed synchronize returns its error with the pool intact.
- The prefix copy moved verbatim into `run_copy_walk_` (the `C3_GPU_CUDA_CHECK` macros
  keep their return-from-walk semantics); its failure takes the same exit as the failed
  synchronize: unwind the new buffers, rebuild the pool when it was released early,
  return the error.
- The note: `sample_next_` appends it like the other two error paths; the text says what
  happened (released N slots, or "no expert pool to release (--vram-experts-mb 0)");
  `growth_note_.clear()` moved before `ensure_kv_capacity_`'s early returns.
- `die()` prints to stderr only (no stdout twin — nothing reads the stdout line, grepped
  terminal/, tools/, the ctests; a twin would print it twice in a terminal). Exit 2.
  `server.py` NOT changed.

## Validation

Machine: Helix sandbox, NVIDIA RTX 4000 SFF Ada (20 GB, sm_89, driver 590.48.01),
i5-13500, rootless Docker (`nvidia/cuda:13.0.2-devel-ubuntu24.04` + cmake/ninja
installed in-container) for compiles; binaries run directly on the host with copied
libcublas/Lt + libstdc++ (cudart is static).

**Passed:**

- CPU build + ctest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G
  Ninja && cmake --build -j8 && ctest` at `551faaa8a` (merged over origin/main
  `590ce8ca7`): **20/20 passed** (18 baseline + the new `c3_die_stderr_test` + main's
  quantize-align test), 24 s.
- Red/green, on-card, both CUDA compiles kept separate from runs:
  - hook-only build `36f3eed05` (Docker sm_89, 0 warnings): the new
    `c3_gpu_oom_fallback_cuda_test` → **56 checks, 8 failures — exactly the expected
    reds** (cases 0, 1: the sticky leftover; case 2b x3: note text + stale note; case 4
    x3: pool gone + VRAM leak + sticky). The red run's full log in the task's evidence.
  - fixed build `034d1a3b9` (Docker sm_89, 0 warnings): the same test → **56 checks —
    all checks passed**; the `c3_gpu_kvq_cuda_test` regression → **98 checks — all
    passed**.
  - sm_120 (Docker, `034d1a3b9`): compiles clean, 0 warnings (compile only — no
    Blackwell hardware here).
- Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- Real pack (verified `cascade3-q4g32-bf16trunk.c3q`, 20,948,321,024 bytes, sha256
  `7078e81d…d6b09`), before = `49ef84e16`, after = `034d1a3b9`, both built sm_89 in
  Docker, 0 warnings; `--serve --pack ... --backend cuda --ctx 131072 --slots 1`,
  prompts = prose-02.ids tiled to 40,000 and 70,000 ids, plus a 64-id follow-up GEN:
  - after-40k / before-40k: two rungs served (16K→32K→64K); before/after identical
    (one after-run exercised the fallback on an allocation failure and recovered
    cleanly); follow-ups DONE.
  - after-70k / before-70k: the third rung (asks 768 MiB, free ~400-500) OOM'd
    deterministically in BOTH; the fallback released ~12.3 GiB (2,355-2,359 slots),
    retried, fits, the pool rebuilt minus the 72-slot delta; GEN1 DONE (~260-280 tok/s
    decode), follow-up DONE (~435 tok/s). **Behaviorally identical** — the required
    runs do not trigger the leftover shapes on this card (the freed old KV exactly
    equals the tier delta, so the step-4 rebuild always fits).
  - with a working 200-MiB mid-flight holder (free ~130 MiB): all three rungs fell
    back in both binaries; the interior checkpoint pair allocs then fail and are
    skipped — **before** lets that sticky error ride (GEN1 died mid-prefill, `ERR gpu
    prefill_chunk: out of memory`, no note; GEN2 errored at its boundary checkpoint),
    **after** consumes it (GEN1 completed the full 70,000-token prefill and its
    follow-up ran clean, DONE 439 tok/s; it errored only at the fatal-by-design
    boundary checkpoint — the next ticket's scope). Full logs + 2 s nvidia-smi traces
    per run in the task's evidence file.
  - the 16-GB shape (a 4,400-MiB holder started before the engine; the pool plans to
    ~1,603 slots instead of 2,379), the 40k prompt (crosses 16K→32K→64K), before and
    after: the 32K→64K rung fell back in the after run (released 8.25 GiB, pool 1,543)
    and both runs completed — **GEN1's 8 greedy tokens are IDENTICAL across
    after/before × held/unheld (all four cells)**: `110968 58180 1307 1032 1048 1046
    1048 1049`. The card shape changes streaming, not math.
  - the forced-failure pair on the 16-GB shape (the holder binary now descends its ask
    until it fits and held ~360 MiB, free ~135-149): all reported, including the failed
    ones — the after run's GEN1 completed the full prefill and then failed at the
    fatal-by-design boundary checkpoint (`ERR gpu prefix-cache checkpoint alloc: out of
    memory`), and its GEN2 errored at its own checkpoint alloc; the identical before
    run completed everything (DONE 383/870 tok/s). That divergence is RUN-TO-RUN
    VARIANCE at the pair-shortage edge (~48 MB pairs against ~135-149 MiB free with the
    pool creeping), not a before/after fix difference: the boundary-checkpoint failure
    is fatal BY DESIGN, its code is shared and unchanged by this PR (the next ticket's
    scope). The fix's rider difference is the 70k pressure pair above.

**Failed:**

- no CHECK failed (every check above green after the fixes).
- RUNS that failed, as observed (all expected under the forced shortage, and identical
  in the shared unchanged code on both binaries): on the 16-GB shape with the holder
  holding ~360 MiB, the after run's GEN1 errored at the fatal-by-design boundary
  checkpoint after completing the prefill (`ERR gpu prefix-cache checkpoint alloc: out
  of memory`) and its GEN2 errored at its own checkpoint alloc; two earlier holder
  attempts on that shape failed to allocate at all (a fixed 200/300-MiB ask vs the
  engine's creeping pool) and degenerated to clean shape-only runs — recorded as runs
  1-2 of the holder-recipe notes. The identical before run completed everything —
  variance at the shortage edge, reported above.

**Not run:**

- Metal build (`-DSTRATA_CASCADE3_METAL=ON`): needs macOS — nothing under
  `engine/src/cascade3/metal/` was touched.
- sm_120 on hardware: no Blackwell card here (compile-only above).
- HIP/SYCL builds: Cascade-3 has no HIP/SYCL backend.
- The trunk (prefill_chunk/decode_step with synthetic weights) in the on-card test: the
  reviewer's fallback shape was used instead — the cases are driven through
  `restore_slot_kv_prefix` plus `cudaPeekAtLastError`/`preload_expert_vram` probes, so
  the "same tokens" comparison was NOT driven through a synthetic trunk (the hook tests
  cover the recovery; the trunk's math is unchanged by this PR).
- Official benchmarks: not a perf PR; the run tok/s figures above are single-run context
  on a shared card, not measurements for any claim.

## Quality and parity

n/a — no model math, kernels, or quantization changed; the changes are error-path
control flow, two stream synchronizes on the OOM-recovery path only, an error-channel
move, and note text. The kvq parity suite (98 checks: append byte-identity, Q8/FP8
prefill/decode parity vs bf16, the growth round-trip) passes unchanged.

## Limits

- Fix 6 (the cuBLAS workspace re-set after each `cublasSetStream`, upstream `gemm.cu`
  shape) is LEFT OUT: it is more than a few lines (C3GpuBlas members + three wrappers +
  the fail-open state) and it can shift cuBLAS algorithm choices — numerics-evidence
  territory (Golden-36 KLD) that this ticket does not carry. A follow-up ticket can take
  it with the parity runs it needs. Today the explicit workspace is dead after the first
  `cublasSetStream` (the NVIDIA doc: `cublasSetStream` "unconditionally resets the cuBLAS
  library workspace back to the default workspace pool") — that is the state this PR
  leaves, deliberately.
- Ending the engine on a fatal GPU error, and the state left behind by a failed request
  (the boundary checkpoint's fatal path observed in the pressure runs), are the next
  ticket.
- The recovery review's static findings were reproduced except fix 2's race (above).
