# PR 1 draft — F1 + F2 (F3–F6 follow on the next PR from this branch)

**Title:** `[Engine] Cascade-3 CUDA: end on a fatal GPU error so the server restarts it (F1+F2)`

Branch: `feature/001127-cascade-3-cuda-end-on-a`, rebased onto `main` `c9ec52f2d`
(= `89d7f2462` plus the merged #216, whose two commits touch `tools/` only — no engine
file). Validation ran at `e92c3e627` (the same engine diff, pre-rebase); the rebase
added no engine change.

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

## Problem and result

When the GPU context is lost (an illegal address, a launch failure, a hardware error),
CUDA answers every later call with the same error. The other fork engines know this:
they print `ERR fatal GPU error: <reason>` and end, and the server starts them again
(`_raise_if_fatal_gpu` in `terminal/serve/server.py`). Cascade-3's CUDA backend printed
an ordinary `ERR` and lived on, so every later request failed until a person restarted
it. Separately, a mid-step failure returned from `run_expert_section_` while the
CPU-miss worker pool was still running a job array that lives on that function's stack —
the workers kept reading the dead array and writing their outputs, and the pool's next
dispatch raced them.

After this PR: a fatal error at any request-path CUDA site ends the engine in the
server's words (the `ERR fatal GPU error: ...` line on stdout, the reason on stderr,
exit 3, no unwind), the server restarts it, and out-of-memory errors still recover in
place (the PR 205 road — OOM is not on the fatal list). Every way out of the overlap
road after a CPU-miss dispatch joins the workers before returning. This PR carries the
ticket's F1 (the fatal road) and F2 (the worker join). F3–F6 (the half-state fixes:
dirty-slot stash refusal, the failed-restore reset, NaN reporting, the checkpoint-pair
OOM road) follow on the next PR from this branch — the reviewer's size rule: this PR is
already 684 changed lines, of which ~520 are the two new test files and their CMake
wiring (~170 production lines), so it ships before the rest.

## Related discussion

The owner-approved spec task 001127 ("Cascade-3 CUDA: End on a Fatal GPU Error, No Half
State") — design docs at `design/tasks/001127_cascade-3-cuda-end-on-a/` on the
`helix-specs` branch (requirements/design/tasks, plus the reviewer's corrections
incorporated: fatal decided first at every site, the guard declared after the job array,
the engine-name stderr prefix, `C3_INJECT_FATAL` kept out of the settings register). The
>600-line rule is covered by that approved ticket and the reviewer's explicit split
instruction ("if the change grows past 600 lines, split it: F1 + F2 first, then F3 to
F6").

## Scope and cleanroom

One engine only: `engine/src/cascade3/` — `c3_main.cpp` (the fatal checks at 12 request-
path sites + the injection at `GpuEngine::step`), the new `c3_fatal_gpu.hpp` (the
classifier + the end + the injection hook), `gpu/c3_gpu_engine.cu` (the join guard +
the planted-failure test site), `gpu/c3_gpu_engine.hpp` (test hooks + the pool probe),
`gpu/c3_cpu_moe_pool.hpp` (the `idle()` probe), the two CMakeLists registrations, and
the two new test files (`c3_fatal_gpu_test.cpp`, `gpu/c3_gpu_join_guard_cuda_test.cu`).
Nothing under `engine/src/cascade3/metal/`; no `server.py` change; no
`settings-register.json`; no workflow edits. Cleanroom: `python3
tools/check_no_ggml.py --sources` reports 0 problems (73 files carry provenance wording;
the check's note about `terminal/tools/strata_tokenizer.py` is pre-existing on main and
unrelated). Written by a coding agent (Helix task 001127); every line read and every
check below run by the agent in this session.

## Approach

- The fatal rule is a faithful port of dsv41's (`ds4_main.cpp` `gpu_fatal_text` /
  `die_gpu_fatal`), rewritten for Cascade-3 per the fork's carry-across rule: the same
  keyword list (OOM deliberately absent), the same stdout line the server looks for,
  the same exit-3 `_Exit` without unwind, the same test-hook shape
  (`C3_INJECT_FATAL=N` / `C3_INJECT_FATAL_ONCE=<file>`, off when unset, not in the
  settings register). The stderr line uses this engine's own name
  (`strata-cascade3: fatal GPU error (...): the GPU context cannot be used again, so
  the engine ends and the server starts it again`).
- At every site the order is: consume nothing, build the error text, decide fatal
  first — only then the recovery or the log line. Sites: the ring-hit restore,
  `restore_host_snap_`, `decode_tok_`, `prefill_chunk_`, `sample_next_`,
  `reset_slot_`, `save_slot_checkpoint_` (pair alloc + save),
  `save_interior_checkpoint_` (alloc + save; still best-effort for ordinary errors,
  but a fatal error ends the engine), `fill_live_snap_`, `fill_pair_snap_`. The
  injection fires at the top of `GpuEngine::step` so a weights-unloaded engine reaches
  the road too (that is what makes the process-level test runnable without a pack).
- The F2 guard (`C3CpuMissJoin`) is declared AFTER the `cpu_jobs` stack array so it is
  destroyed first — a comment says so, because a later reorder would bring the fault
  back silently. The buffers the workers touch are named in the guard's comment: the
  job array (stack), `h_expert_store_`, `h_x_norm_`, `h_cpu_moe_out_` (engine members,
  alive longer than any call). The prefill road's back-to-back `start_async`/`wait` is
  untouched; the `fail_m` return sits before `start_async`. Found while testing, not
  fixed here (pre-existing, adjacent): a non-fatal early return between the seat loop
  and the copies leaves the just-acquired slots marked resident with stale bytes — a
  candidate for a follow-up ticket.
- One test-infrastructure bug found and fixed while validating: the die-helper fork
  test broke under ctest because the parent's fully-buffered stdout is inherited and
  flushed by the child (fork+stdio); the test now flushes before every fork.

## Validation

**Passed:**
- `python3 tools/check_no_ggml.py --sources` — "0 problem(s)" (73 files carry provenance
  wording). Machine: the Helix sandbox (Linux x86_64, no GPU involved). Commit:
  `e92c3e627`.
- CPU build + full CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3
  -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest
  --test-dir .scratch/build-c3 --output-on-failure` — 21/21 passed (includes the new
  `c3_fatal_gpu_test`: 32 checks — the decision table, the die helper under fork, the
  spawned-binary road part skipping cleanly on the CPU-only binary). Machine: the Helix
  sandbox, CPU only. Commit: `e92c3e627`.
- CUDA compile sm_89: `docker run --rm -v /home/retro/work/Strata:/w -w /w
  nvidia/cuda:13.0.2-devel-ubuntu24.04 sh -c '... cmake -S engine/src/cascade3 -B
  .scratch/build-c3-cuda -G Ninja -DSTRATA_CASCADE3_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_FLAGS=-Xcompiler=-Wall,-Wextra && cmake
  --build .scratch/build-c3-cuda -j 8'` — 73/73 targets, no warnings. Machine: the
  Helix sandbox, CUDA 13.0.2 in Docker, compile only (no card in the container).
- CUDA compile sm_120: the same command with `-DCMAKE_CUDA_ARCHITECTURES=120` into
  `.scratch/build-c3-cuda-sm120` — 73/73 targets, no warnings (Blackwell release-build
  shape). Compile only; no sm_120 hardware ran.
- On the card (Helix sandbox RTX 4000 SFF Ada 20 GB, sm_89, driver 590.48.01; binaries
  built in Docker, run on the host with the copied `libcudart/libcublas/libcublasLt
  .so.13*` + `libstdc++.so.6*` in `LD_LIBRARY_PATH`; 1.9/20 GiB in use by another
  process at run time, nothing killed, no model download):
  - `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 60
    ./.scratch/build-c3-cuda/gpu/c3_gpu_join_guard_cuda_test` — 79 checks, 0 failures
    (the healthy CPU-miss road, the healthy promote road, ten planted early returns
    back-to-back: each returns the planted invalid-value, the workers are joined the
    moment the call returns, the stream stays clean, the post-stress call succeeds).
    Red without the guard verified during development: without the join, the workers
    were still running at return and the next dispatch raced them.
  - `LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 150 ./.scratch/build-c3-cuda/
    c3_fatal_gpu_test ./.scratch/build-c3-cuda/strata-cascade3` — 41 checks, 0 failures
    (the whole road on the real engine binary: `--serve` without weights,
    `C3_INJECT_FATAL=1` + one GEN → the engine ends with exit code 3, stdout carries
    `ERR fatal GPU error: injected (C3_INJECT_FATAL): an illegal memory access was
    encountered`, the text after `ERR ` starts with `fatal GPU error` — what the
    server checks — the human line reaches stderr, no DONE; without the env the same
    GEN answers `ERR model_not_loaded` and the session exits 0 on QUIT; the ONCE
    variant fires once across a restart).
  - Regressions on the card, all green: `c3_gpu_sample_cuda_test` (155 checks),
    `c3_gpu_attn_prefill_cuda_test` (83 checks, worst diff 0), `c3_gpu_moe_batch_cuda_test`
    (33 checks, 0 failures), `c3_gpu_kvq_cuda_test` (98 checks),
    `c3_gpu_oom_fallback_cuda_test` (56 checks), `c3_gpu_cublas_drift_test` (report-only).

**Failed:**
- none observed at the final commits (the fork+stdio ctest failure above was found and
  fixed during development, before the final runs).

**Not run:**
- The real 30B pack on the RTX 5060 Ti (`chudmax`): the reviewer's after-the-PR run —
  equal tokens before/after and decode/prefill speed before/after (three runs each).
  Not run here because the sandbox carries no pack and must not download one. What
  stays unverified: real-model behavior of the fatal road and the guard under load, and
  that the added per-call work costs no measurable speed (the guard adds at most one
  extra `wait()` check on early returns only; the hot path is unchanged).
- The F3–F6 fixes (dirty-slot stash refusal, the failed-restore reset, NaN reporting,
  the checkpoint-pair OOM road) — next PR from this branch, per the approved split.
- Metal: `engine/src/cascade3/metal/` untouched and not built (needs macOS).
- The fork's Python suite (`tools/check --only py-tests`) — skipped per the sandbox's
  documented rule (unrelated 10–13 min suite, lingering-thread hangs); the Fork check
  on GitHub will run it.

## Quality and parity

n/a — no model math or kernels changed: the fatal road ends the process, the guard is
host-side synchronization on an early-return path, and the planted test site only runs
when a test hook arms it. The engine's parity checks (the sampler, the attention
prefill, the batched MoE GEMV, the quantized KV) ran unchanged and green on the card
(counts above).

## Limits

- The LRU stale-bytes hazard described under Approach is pre-existing and not fixed
  here (one problem, one PR); it is written down for a follow-up ticket.
- The injected fatal road's process-level test runs only where a CUDA-enabled binary
  can start (a GPU-less Fork-check runner sees the clean SKIP and the 32 CPU-side
  checks).
- `C3_INJECT_FATAL` / `C3_INJECT_FATAL_ONCE` are test hooks, off when unset; they are
  not in the settings register.
- The `ERR fatal GPU error:` line is consumed by the existing
  `_raise_if_fatal_gpu` server machinery; no `server.py` change was needed or made.
