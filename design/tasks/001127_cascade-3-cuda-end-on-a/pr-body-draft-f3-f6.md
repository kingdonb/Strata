# PR 2 draft — F3–F6 (from `feature/001127-cascade-3-cuda-end-on-a-f3-f6`, based on PR 1's branch)

**Title:** `[Engine] Cascade-3 CUDA: no half state after a failed request (F3-F6)`

Branch: `feature/001127-cascade-3-cuda-end-on-a-f3-f6`, created from PR 1's branch
(`feature/001127-cascade-3-cuda-end-on-a`) and rebased onto `main`. Merge PR 1 first;
this PR carries the ticket's remaining fixes: F3 (the dirty-slot stash refusal), F4 (the
all-or-nothing host-snap restore), F5 (NaN reported, not answered), F6 (the
checkpoint-pair OOM does not fail a finished prompt).

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

## Problem and result

PR 1 gave Cascade-3's CUDA backend the fatal-error road and joined the CPU-miss workers
on early returns. Four half-state holes remained:

- A decode step that fails after some segments leaves the Mamba-2 state moved forward
  while `kv_pos_` and `live_tokens_` stay put - the host-snapshot stash guard compared
  only lengths, so it saved that state and a later conversation restored garbage. Now a
  per-slot dirty flag (TRUE = not clean) is set by every failed step call and cleared
  exactly where the state is known to match again (a successful reset, a successful
  ring-hit restore, a successful host-snap restore, a completed prefill call); the live
  stash refuses a dirty slot with one log line.
- `restore_host_snap_` wrote the Mamba-2 pools first and the KV second; a KV-copy
  failure left the slot neither the snapshot nor the reset state, and the caller's full
  prefill from position 0 built on the snapshot's Mamba-2 state - silently wrong output.
  Now the restore is all-or-nothing at the engine level: on any failure the Mamba-2 pools
  are re-zeroed; if the re-zero itself fails, the caller fails the request and marks the
  slot dirty (a fatal first error ends the engine first).
- The CPU and Metal roads report `non_finite`; the CUDA road answered the best finite
  token (or a degenerate one) with no error. Now every tail readback carries a
  non-finite flag beside the token (the partial kernels read every logit anyway; the
  flag is one extra compare, one extra int write, and 4 more bytes in the same readback
  copy - no new synchronize anywhere), and `decode_tok_` / `sample_next_` /
  `prefill_chunk_` refuse the row with the CPU road's `non_finite_logits` text and mark
  the slot dirty. The staged-row fallback road scans the row it already has on the host;
  the no-logits tail clears the flag so nothing stale can fire.
- `save_slot_checkpoint_` runs after the prompt was read to its end; a ~47.6 MiB
  checkpoint-pair allocation running out of memory failed the whole well-read request
  (seen on the sandbox card with 200 MiB held by another program; reachable by
  arithmetic with 3+ slots). Now the final save's road takes the shared decision
  (`c3_ckpt_pair_failure_decision`, a pure function in `c3_prefix_cache.hpp`, CPU-tested
  for both callers): an out-of-memory allocation reuses the oldest saved state of the
  same slot (the ring's LRU entry gives up its pair, one retry), or - when the ring has
  nothing to give - skips the save with one log line; the request is answered and the
  next turn re-reads more, but correctly. Every other error keeps its road (the request
  fails; a fatal error ends the engine first). The interior save keeps its
  never-evict-a-turn-checkpoint rule (the decision's `final_save=false` road is always
  Skip).

## Related discussion

The same owner-approved spec task 001127 ("Cascade-3 CUDA: End on a Fatal GPU Error, No
Half State"), the reviewer's corrections 1-7 incorporated (the flag's polarity with an
anti-swap test; the clean-after-successful-restore points; the eviction in the final
save's road only, behind the extracted pure decision; the re-zero failure failing the
request; the guard declared after the job array with the buffers named; the NaN flag
marking the slot dirty; fatal decided first at every site).

## Scope and cleanroom

One engine only: `engine/src/cascade3/` - `c3_main.cpp` (the dirty flag's set/clear
points, the stash guard, the restore status roads, the NaN refusals, the checkpoint-pair
OOM road), `c3_host_snap_cache.hpp` (+ test) with the extracted eligibility rule,
`c3_prefix_cache.hpp` (+ test) with the extracted pair decision, `gpu/c3_gpu_engine.cu`
(+ .hpp: the all-or-nothing restore, the F5 kernels/readback, the test hooks),
`c3_gpu_bridge.cu/.hpp` (the new bridge functions beside the old ones, which stay
working), `gpu/c3_gpu_join_guard_cuda_test.cu` (the F4 cases), `gpu/c3_gpu_sample_cuda_test.cu`
(the F5 cases). Nothing under `engine/src/cascade3/metal/`; no `server.py` change; no
`settings-register.json`; no workflow edits; no new env vars. Cleanroom: `python3
tools/check_no_ggml.py --sources` reports 0 problems. Written by a coding agent (Helix
task 001127); every line read and every check below run by the agent in this session.

## Approach

- The dirty flag's polarity is the dangerous part: TRUE = dirty = refuse, FALSE = clean.
  The extracted `c3_host_snap_live_eligible` is tested with an explicit anti-swap check
  (dirty=true must refuse even when the lengths agree - the half-advanced step's exact
  shape).
- F4 lives at the engine level (`C3GpuEngine::restore_host_snap_slot` + the bridge):
  0 = restored; -1 = failed but back at the reset state (the caller logs and the full
  prefill follows); >0 = the re-zero failed too - the caller fails the request and marks
  the slot dirty. The old two-step bridge calls stay working beside it.
- F5's flag: `C3GpuArgmaxPartial` gains `non_finite` (the partial kernel ORs `!isfinite`
  over its share - no extra pass); the two final kernels reduce and write it; the
  per-step pinned stage grows by one int (token at `kTopK`, flag at `kTopK + 1`); each
  tail road leaves exactly one fresh value (the device flag's copy, the host scan on the
  staged-row road, or an explicit clear on the no-logits tail). The graphs road's
  captured tail copies widen with it (captures rebuild per run). The kernels' flag out
  is nullable, so existing callers and tests pass nullptr unchanged.
- F6's contract finding (written into the code comment): the final save's "stays fatal"
  contract existed to surface a deeper GPU problem on the save - but with F1 in place a
  real GPU failure there ends the engine anyway, and the save copy's non-OOM failure
  still fails the request. A skipped save only costs a slower next turn: the slot's live
  state stays the truth, the ring is an optimization. Only the pair-allocation OOM
  changes road.

## Validation

**Passed:**
- `python3 tools/check_no_ggml.py --sources` - "0 problem(s)" (73 files carry provenance
  wording). Machine: the Helix sandbox (Linux x86_64). Commit: the branch tip at
  validation time.
- CPU build + full CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3
  -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest
  --test-dir .scratch/build-c3 --output-on-failure` - 21/21 passed (the new
  `c3_host_snap_live_eligibility` and `c3_ckpt_pair_failure_decision` cases run inside
  their existing test targets). Machine: the Helix sandbox, CPU only.
- CUDA compile sm_89: the same Docker configure/build as PR 1
  (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DSTRATA_CASCADE3_CUDA=ON`,
  `-DCMAKE_CUDA_ARCHITECTURES=89`, `-DCMAKE_CUDA_FLAGS=-Xcompiler=-Wall,-Wextra`) -
  73/73 targets, no warnings. Compile only (no card in the container).
- CUDA compile sm_120: the same with `-DCMAKE_CUDA_ARCHITECTURES=120` - 73/73 targets,
  no warnings. Compile only; no sm_120 hardware ran.
- On the card (Helix sandbox RTX 4000 SFF Ada 20 GB, sm_89, driver 590.48.01; binaries
  built in Docker, run on the host with the copied CUDA libs; ~1.9/20 GiB in use by
  another process, nothing killed, no model download):
  - `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 60
    ./.scratch/build-c3-cuda/gpu/c3_gpu_join_guard_cuda_test` - 93 checks, 0 failures
    (PR 1's F2 cases plus the F4 cases: the RED demonstrates the old two-step hazard -
    the planted KV-copy failure leaves the snapshot's Mamba-2 bytes in the pools while
    kv_pos never moved; the GREEN shows the wrapper reporting the reset-state road with
    the pools re-zeroed and kv_pos untouched; a healthy wrapper call restores the exact
    snapshot bytes and rewinds kv_pos).
  - `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120
    ./.scratch/build-c3-cuda/gpu/c3_gpu_sample_cuda_test` - 237 checks, 0 failures (the
    existing sampler parity plus the F5 cases: finite matrix rows raise no flag on any
    of the ~150 sampled runs; one NaN, an all-NaN row and a poisoned greedy row raise
    it; the poisoned row's greedy argmax equals the finite row's argmax; the null flag
    out is compatible).
  - Regressions on the card, all green: `c3_gpu_attn_prefill_cuda_test` (83 checks,
    worst diff 0), `c3_gpu_moe_batch_cuda_test` (33 checks, 0 failures),
    `c3_gpu_kvq_cuda_test` (98 checks), `c3_gpu_oom_fallback_cuda_test` (56 checks),
    `c3_gpu_cublas_drift_test` (report-only), and the injected fatal road again
    (`c3_fatal_gpu_test`, 41 checks, 0 failures - the F3-F6 changes did not disturb the
    PR 1 road).

**Failed:**
- none observed at the final commits (one test-side mistake found and fixed during
  development: the F5 greedy case first compared the poisoned row's argmax against the
  finite row's sampled draw - the reference is the finite row's greedy argmax).

**Not run:**
- The real 30B pack on the RTX 5060 Ti (`chudmax`) - the reviewer's after-the-PR runs:
  equal tokens before/after and decode/prefill speed before/after (three runs each), and
  the F6 exercise below. Not run here: the sandbox carries no pack and must not download
  one. What stays unverified on real hardware: the dirty flag's and the OOM road's
  behavior under real load, and F5's per-step cost (one extra compare per logit pass,
  one extra int write per step, 4 readback bytes; expected unmeasurable, but not
  measured - the reviewer's three-run speed check covers it).
- The 3+-slot checkpoint-pool arithmetic case (up to 4 pairs per slot, about 500 MiB
  free after the start on a 16 GB card) - by arithmetic only; nobody has run it.
- Metal: `engine/src/cascade3/metal/` untouched and not built (needs macOS).
- The fork's Python suite (`tools/check --only py-tests`) - skipped per the sandbox's
  documented rule; the Fork check on GitHub will run it.

**The reviewer's F6 exercise (RTX 5060 Ti, the real pack):** start the engine with 4
slots and a context that makes each slot's checkpoint ring reachable, then fill every
slot's saved states and squeeze VRAM:

```
strata-cascade3 --serve --pack <the real pack>.c3q --ctx 32768 --slots 4
# a co-resident program holding ~1 GiB of VRAM (the sandbox saw 200 MiB trigger it
# with fewer slots and ~500 MiB free)
# then send 8+ GEN requests cycling four distinct long prompts (each > 4096 tokens,
# longer than the ring's grid) so every slot holds saved states and the pair pool
# is exhausted while VRAM is squeezed
```

What should be in the log when the pair allocation runs out of memory: one
`[c3] prefix_cache: turn checkpoint reuses the oldest saved state of the slot (the pair
alloc ran out of memory)` line, or one `[c3] prefix_cache: turn checkpoint skipped:
gpu prefix-cache checkpoint alloc: out of memory` line, per affected save - and the
client still sees DONE with the right tokens for every request (the save is a
next-turn optimization, never an answer failure). The next turn of the same
conversation re-reads more (a slower prefill, a `hit 0/N` or a shorter RESUME line) and
still answers correctly.

## Quality and parity

n/a — no model math or kernels changed in their answers: F5 adds a flag alongside the
existing argmax/sample reduces (a NaN never won a comparison before or after - the
sampler test's parity cases and the poisoned-row token checks above pin it); F4/F3/F6
are state-management and host-side roads. The on-card parity tests (the sampler's 237
checks, the attention prefill's 83, the batched MoE's 33, the quantized KV's 98) all ran
green with these changes in.

## Limits

- The dirty flag is conservative: any failed step marks the slot dirty, including the
  recoverable-OOM road - the cost is at most one skipped stash on the next request.
- F5's flag rides the readback of the step's LAST token only (the chunked prefill's
  intermediate rows never reach the host); a NaN in an intermediate prefill token's row
  is caught only when it propagates to a row that does reach the host (the CPU road has
  the same per-step shape).
- The F6 reuse road evicts the ring's LRU entry - including an interior checkpoint if
  that is the oldest; the interior save's own road never evicts.
- The injected fatal road's process-level test runs only where a CUDA-enabled binary can
  start (a GPU-less Fork-check runner sees the clean SKIP and the 32 CPU-side checks).
