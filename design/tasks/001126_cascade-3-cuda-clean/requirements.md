# Requirements: Cascade-3 CUDA: complete the OOM recovery

## Background

Commit `94d5514bf` (carried for the next release, v0.2.41-mbp.rtx.1) added the Cascade-3 KV-tier OOM fallback: when the KV tier cannot grow, the expert pool is released and the allocation is retried once. A review of `main` (`f0a607099`) found the recovery is not complete — six places where a leftover error, a missing wait, or a missing note can still fail the request the fallback rescued, or fail a later healthy one.

All findings are static analysis (two independent readers each). The implementation must reproduce each one before fixing it, and say which did not reproduce. Line references are for `main f0a607099`; C = `engine/src/cascade3/c3_main.cpp`, G = `engine/src/cascade3/gpu/c3_gpu_engine.cu`.

## User stories

1. **As a requester**, when my prompt forces a KV growth that fails once and then fits after the pool is released, my request completes, and the next two prefill chunks and one decode step produce exactly the tokens a run with no failure produces — no stale "out of memory" from the first failed attempt.
2. **As a requester**, when a growth fails for good, my error line carries the measured note (tier step, ask vs the card's free bytes, what was released) whether the request was greedy or sampled, and the note says what actually happened — a pool was released, or there was no pool to release.
3. **As a requester**, my request after someone else's failed growth must not inherit it: not as a stale CUDA error, not as a stale note, not through an engine left without an expert pool because a mid-growth copy failed.
4. **As an operator**, when the engine refuses to start (bad flag, pack path that does not exist), the reason lands in the log (stderr) and the exit code is non-zero, so the server does not take the empty log for "the GPU runtime was not ready yet" and start the engine three more times.
5. **As a maintainer**, the CUDA contract is honored wherever the recovery touches it: nothing is freed while work that reads it can still be running, and no CUDA error is cleared without being read.

## Acceptance criteria (the "Done when" list)

- [AC-1] The shrinking retry (G ~3038) and `rebuild_pool()` (G ~2919) cannot leave a CUDA last-error behind: after a forced-then-fits growth, the next launches are clean.
- [AC-2] `take_ckpt_pair_` (C ~4422) leaves no CUDA last-error behind when a checkpoint allocation is skipped (the caller only logs).
- [AC-3] `graphs_fail_` (G ~3735) leaves the direct re-run it exists for a clean last-error.
- [AC-4] The OOM fallback's pool release (G ~2938) happens only after the caller's stream — and `h2d_stream_`, when it can still write the pool — has synchronized; the comment at G ~2833 no longer claims the stream holds nothing else.
- [AC-5] A failure inside the prefix copy (G ~2985/2998/3002) exits the way the failed synchronize does: new buffers unwound, pool rebuilt when it was released early — no leak, no pool-less engine.
- [AC-6] `sample_next_` (C ~3026) appends the growth note like `decode_tok_`/`prefill_chunk_` do; the note text states what happened when nothing was released; the note is cleared before `ensure_kv_capacity_`'s early returns, so a stale note cannot ride a later error.
- [AC-7] `die()` (C 241) writes its reason to stderr as well; a refused start (unknown flag, or a pack path that does not exist) writes the reason to stderr and exits non-zero, checked by a new ctest.
- [AC-8] The three cuBLAS wrappers re-set the workspace after each `cublasSetStream` (upstream `gemm.cu` shape) and the fail-open's null workspace is deliberate — **or** this item is left out of the PR with the reason stated (the ticket allows this bail-out).
- [AC-9] A new on-card test with a test-only allocation-failure hook (not an env var, not a flag) covers: growth fails once then fits (same tokens as a clean run); growth fails for good (error carries the note, next request succeeds); the pool rebuild fails once then fits. Shown red without the fix, green with it; both results pasted in the PR.
- [AC-10] The CPU ctest covers what needs no card (the refused-start check); both CUDA compiles (sm_89 and sm_120) are clean; the cleanroom check reports 0 problems; the shipped-pack before/after run is documented (`[c3] kv tier` lines + `nvidia-smi` free memory).
- [AC-11] The PR: title starts `[Engine]`, under 300 changed lines outside tests, body fills the template verbatim with a "Not run" list, rebased onto the latest `main` with the SHA stated.

## Not in this ticket

- Ending the engine on a fatal GPU error, and the state left behind by a failed request — the next ticket.
- Speed work of any kind.
- Anything under `engine/src/cascade3/metal/`.
- No edits to `terminal/data/settings-register.json`, `.github/workflows/`, or `terminal/serve/server.py`.

## Open Questions

1. The real-pack validation needs `cascade3-q4g32-bf16trunk.c3q` (19.51 GiB, sha256 `7078e81d…d6b09`). It is not on this sandbox's disk right now: download from HF (`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`), or is there an existing copy from an earlier task to reuse?
2. The synthetic-trunk on-card test plans a small custom `block_kinds` pattern (a handful of M/A/E blocks) — the full 47-block default would size the pinned expert store in GiB. The ticket says "a small engine", so this looks sanctioned; confirm a small pattern is acceptable for the "same tokens" comparison, which only needs internal consistency, not the real arch shape.
