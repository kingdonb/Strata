# Design: Cascade-3 CUDA: End on a Fatal GPU Error, No Half State

## Context (verified on main `8c5f01d65`)

**The server contract already exists** — `terminal/serve/server.py` `_raise_if_fatal_gpu`
(~L2093 ctl, ~L3465 and ~L3652 stream): any `ERR` line whose message starts with
`fatal GPU error` sets `last_err`, marks the engine ended, raises `EngineDied` (503), and
counts the death (3 in 10 min → stay down). The engine needs only the line and the exit.

**The rule to port** — `engine/src/dsv41/ds4_main.cpp`:
- `gpu_fatal_text(e)` (~L505): substring list: `illegal memory access`,
  `unspecified launch failure`, `hardware exception`, `illegal instruction`,
  `misaligned address`, `device-side assert`, `uncorrectable ECC`, `launch timed out`,
  `launch failure`, `device lost`, `ERROR_DEVICE_LOST`. OOM is not in the list.
- `die_gpu_fatal(e)` (~L513): stderr `ds4: fatal GPU error (<e>): the GPU context cannot
  be used again, so the engine ends and the server starts it again` + fflush; stdout
  `ERR fatal GPU error: <e>` + fflush; `std::_Exit(3)` — not a clean unwind, freeing
  device memory on a dead context can hang.
- Test hook `DS4_INJECT_FATAL=N` (the Nth request takes the fatal road with a real fatal
  text) + `DS4_INJECT_FATAL_ONCE=<file>` (fires once across restarts, gated by a marker
  file). Port as `C3_INJECT_FATAL` / `C3_INJECT_FATAL_ONCE`.

Cascade-3's serve session (`serve/c3_serve_proto.hpp` `run_gen` ~L352) prints
`ERR <err>` and stays alive for ordinary failures — the fatal road must fire at the
GpuEngine site, before the session sees the failure (dsv41's shape).

## The six fixes

### F1 — Fatal road (c3_main.cpp + one small header)
New `engine/src/cascade3/c3_fatal_gpu.hpp` (cleanroom, fork code): `c3_gpu_fatal_text()`
with the ported list, `[[noreturn]] c3_die_gpu_fatal()` with dsv41's wording and the
engine's own name (`strata-cascade3:`), and the file-scope injection helpers
(`c3_inject_fatal_now()` reading `C3_INJECT_FATAL` / `C3_INJECT_FATAL_ONCE`).

Each site below calls a one-line check when its bridge call fails:
`if (c3_gpu_fatal_text(err)) c3_die_gpu_fatal(err);` — placed before the ordinary
`err`-setting return. Sites (current line numbers):
| Site | Where |
|---|---|
| ring-hit restore | step() ~L2843-2850 |
| host-snap restore | `restore_host_snap_` ~L4687 |
| decode | `decode_tok_` ~L4716 |
| prefill | `prefill_chunk_` ~L4752 |
| sample | `sample_next_` ~L3046 |
| reset | `reset_slot_` ~L4413 |
| final save (pair alloc + copy) | `save_slot_checkpoint_` ~L4480, ~L4484 |
| interior save | `save_interior_checkpoint_` ~L4529 (best-effort today; fatal still ends) |
| stash fills | `fill_live_snap_` ~L4608, `fill_pair_snap_` ~L4641 |

Notes:
- The sites already build `err` from `cudaGetErrorString(rc)`, so a text classifier
  needs no bridge change. Sticky errors surface at the next call — whichever site sees
  fatal text dies; only one can.
- `ensure_kv_capacity_`'s OOM surfaces through decode/prefill at the same sites; OOM text
  is not fatal → PR 205's road keeps working.
- The injection fires at the top of `GpuEngine::step` (dsv41 fires it at a request
  boundary too) so the process-level test runs on a weights-unloaded engine (no GPU work
  needed to reach the road — see the test table).
- A warmup-time fatal also takes the road (exit 3 before READY). The server's start path
  already handles a pre-READY death with bounded retries. Noted in the PR.

### F2 — Scope guard for the CPU-miss workers (c3_gpu_engine.cu)
`run_expert_section_` decode road: `C3CpuExpertJob cpu_jobs[E::kTopK]` on the stack
(~L3319), `cpu_pool_.start_async(cpu_jobs, ...)` ~L3350, joined only at ~L3434. Every
`C3_GPU_CUDA_CHECK` between (~L3372 miss copies on `h2d_stream_`, the batched Q4G32 GEMV,
the shared expert, the per-miss event waits) returns early while the workers still read
the destroyed stack array and write `h_cpu_moe_out_`, and leave the pool mid-generation
(the next `start_async` would race the gen counters).

Fix: a tiny RAII guard local to the .cu (`armed` flag). Arm right after `start_async`
when `n_cpu > 0`; the destructor calls `cpu_pool_.wait()` when armed; the normal path
disarms after the existing explicit wait (the obuf H2D copies below it must stay after
the join). The prefill road (~L4485) calls `start_async` and `wait` back-to-back with no
checks between — leave it alone. The `fail_m` early return (~L3370) is before
`start_async` — no arming. The pool's own shapes (monotonic `gen_`/`p1_done_`/`p2_done_`,
stores and notifies under the mutex) already meet the project's barrier rules — do not
rework them.

### F3 — Dirty-slot stash refusal (c3_main.cpp + the host-snap header)
Mechanics (verified): `kv_pos_` is a host array in the .cu engine, advanced only at
step end (`decode_step_impl_` L3918/3941/3950/3954); `live_tokens_` is pushed only after
a successful step (step() L3012/L3017). A mid-trunk failure leaves Mamba-2 advanced and
both bookkeeping values unchanged — the stash guard (`stash_host_snaps_` ~L4568:
`kv_pos > 0 && live_tokens_[slot].size() == kv_pos`) passes on lengths alone.

Fix:
- A per-slot `slot_dirty_` flag on GpuEngine. Set false on any failed bridge call in a
  step (`decode_tok_` / `prefill_chunk_` / `sample_next_` failure paths — conservative:
  also the recoverable-OOM road, which costs at most one skipped stash). Cleared by a
  successful `reset_slot_`.
- The live-stash branch refuses a dirty slot with the existing skip log shape
  (`host_snap stash skipped: the slot's state is dirty after a failed step`).
- The ring/pair stash branches (`fill_pair_snap_`) are untouched: their bytes come from
  the entry's own device pair, self-contained.
- Extract the eligibility rule into `c3_host_snap_cache.hpp` beside the existing guards
  (the house pattern for pure decision logic): a small pure function taking
  `(kv_pos, live_size, dirty, budget_bytes, kv_bytes)` so the refusal is CPU-testable
  red/green. The flag itself is GpuEngine wiring.

### F4 — Failed restore leaves the reset state (c3_gpu_engine.cu; caller comment only)
Verified shape: `restore_host_snap_` writes Mamba-2 first
(`c3_gpu_bridge_restore_slot_states_host`), then the KV prefix
(`restore_slot_kv_prefix`); `set_kv_pos` only on success. If the KV copy fails, the
caller (~L2886) logs and falls to a full prefill from 0 — correct for KV, but the
Mamba-2 pools hold the snapshot's `[0, reuse)` state, so the whole request's output is
silently wrong (the ~L4668 comment's "kv_pos is still 0 there" claim covers KV only).

Fix (engine level, per the open question): the engine's restore path guarantees
all-or-nothing — on any failure after the Mamba-2 write, it re-zeroes the slot's Mamba-2
pools (exactly what `reset_slot_` leaves, what the serve flow's full prefill from 0
needs; `kv_pos` never moved on failure). New test hook `test_fail_restore_kv_copy()` in
the style of `test_fail_prefix_copy()`. The caller keeps its fallthrough; its comment is
updated to state the engine guarantee. If the user prefers the ticket's caller-side
reset, the shape is `if (!restore_host_snap_(...)) { reset_slot_(cur_slot_, rerr); }`
instead — same observable behavior.

### F5 — NaN rides the existing readback (c3_gpu_engine.cu + the readback widening)
Verified shape: `c3_gpu_argmax_better` is `v > bv` — NaN never wins, so the CUDA road
silently answers the best finite token (all-NaN leaves `best_i = -1`). No finite check
exists on the CUDA road. What comes back per step: 4 bytes through the pinned stage
`h_stage_ + E::kTopK` + one sync — the greedy tail (~L3944), the sampled tail
(~L3931-3934, `-1` then stages the row), and the prefill's last-token tail share it.

Fix, no new synchronize:
- `C3GpuArgmaxPartial` gains a `non_finite` field; the partial kernel (it reads every
  logit) ORs `!isfinite(v)` into it — no extra pass, no per-step memset (every block
  writes its partial unconditionally).
- The two final kernels (`c3_gpu_argmax_final_kernel`, `c3_gpu_sample_max_final_kernel`)
  reduce the flag and write it beside the token; one device int holds it, overwritten
  every step by the final kernel (no memset needed).
- The existing per-step pinned-stage copy widens 4 → 8 bytes (token + flag); the graphs
  road's captured tail copy widens the same way (captures are rebuilt per run — the
  captured node changes once in code; parity is untouched: the flag is extra bytes, the
  token is not).
- The host checks the flag once per step where the token comes back
  (`decode_tok_`, `sample_next_`, the prefill tail inside `prefill_chunk_`) and answers
  `err = "non_finite_logits"` — the CPU road's text; the server sees a normal
  request-failing `ERR`, engine alive.
- The staged-row fallback road (`tail_idx == 2`): the row is already on the host — an
  `isfinite` scan there is free (no sync), same text.
- If implementation shows a new synchronize is unavoidable on any road, drop that road's
  check and say so in the PR (the ticket allows this).

### F6 — Checkpoint-pair OOM does not fail a finished prompt (c3_main.cpp)
Verified shape: `take_ckpt_pair_` (~L4433) tries the free list, then a fresh
`cudaMalloc` pair (OOM → sticky error consumed, error returned), then — only when the
pool is at capacity — evicts the ring's LRU entry. `save_slot_checkpoint_` (~L4477)
propagates either failure and step() (~L3006) fails the request after the prompt was
fully read. The interior save's comment (~L4497) calls the final save's contract
"stays fatal".

What depends on the contract (the finding the ticket asks to write down):
- A skipped save only means the next request misses the ring hit and re-reads more —
  correctness untouched (the slot's live state stays the truth; the ring is an
  optimization; the interior checkpoint may still serve).
- The contract's real value was surfacing a deeper GPU problem on the save. With F1 in
  place, a fatal error on the save now ends the engine anyway, and the save copy's
  non-OOM failure keeps failing the request. Only the pair-allocation OOM changes road.

Fix in `take_ckpt_pair_` (or its caller): on a fresh-alloc OOM, also try
`c3_ring_evict_lru` (already pure in `c3_prefix_cache.hpp` — it evicts the oldest stamp,
the oldest saved state of the same slot, and its pair is reused for this save), and when
the ring has no entry, return a new "skip" outcome instead of an error;
`save_slot_checkpoint_` logs one line
(`[c3] prefix_cache: turn checkpoint skipped: <reason>`) and returns true — the request
is answered. The full pool's existing evict path is unchanged; the OOM sticky-error
consumption (PR 205) stays.

## Test architecture (red/green at the level available)

| Fix | Test | Vehicle | Red / Green |
|---|---|---|---|
| F1 decision | `c3_fatal_gpu_test.cpp` (new, registered in the cascade3 CMakeLists beside the others) | CPU ctest | every keyword matches; `out of memory` / `invalid` / partial-error texts do not |
| F1 road | spawn `strata-cascade3 --serve` (no weights) with `C3_INJECT_FATAL=1`, send GEN | CPU ctest, subprocess (the `c3_die_stderr_test` shape) | red: plain `ERR`, engine alive · green: stdout `ERR fatal GPU error: ...`, exit 3; the ONCE variant across a restart |
| F1 die helper | fork the helper directly, check both lines + code 3 | same CPU test | helper-level belt and braces |
| F2 guard | new on-card `.cu` test in `gpu/` (the `c3_gpu_oom_fallback_cuda_test` shape: small synthetic engine, `M*E` pattern, real dims, BF16, `STRATA_CPU_EXPERTS` on, attached synthetic weights); a planted failure between `start_async` and `wait`; 10x back-to-back | standalone gpu/CMake ctest | red: hang/corrupt/worker-after-return · green: error returned, workers joined, next step clean |
| F3 rule | the extracted eligibility function | CPU ctest (extend `c3_host_snap_cache_test.cpp`) | red: dirty still stashes · green: refused |
| F3 flag | wiring (failure sites set false; reset clears) | review; covered indirectly by F2's and F4's engine tests | stated in the PR |
| F4 restore | the on-card test plants the KV-copy failure and inspects the Mamba-2 pools (D2H) after | same `.cu` test | red: snapshot bytes still in the pools · green: zeroed |
| F5 NaN | the on-card test attaches weights with a poisoned embed/lm_head row → NaN logits; greedy and sampled roads; plus a finite row for parity | same `.cu` test | red: a token answered, no error · green: `non_finite_logits`, and finite rows keep the same token |
| F5 flag plumbing | the same test asserts the flag is 0 on finite rows (no false positives) | same `.cu` test | — |
| F6 rule | `c3_ring_evict_lru` reuse of the oldest tag | CPU (already covered by `c3_prefix_cache_test`; extend for the OOM-skip outcome if the skip decision is extracted) | — |
| F6 wiring | pair-alloc OOM → skip log → answered request | review; the real-pack reviewer run confirms the 3+ slot case | stated in the PR |

The F3/F6 c3_main wiring lines cannot be driven on this sandbox (GpuEngine needs a real
CUDA context and real-size weights — the config's dims are compile-time constants, so no
small model drives the binary's request path). The PR says so explicitly; the reviewer's
real-pack run is the final confirmation. This matches the recovery ticket's precedent
(engine-level hooks for engine-level fixes, review for the thin wrapper wiring).

## Key decisions

- **Text classifier, not a cudaError_t switch** — faithful port of dsv41's rule (fork
  rule 6a: follow upstream's shape; rewrite, don't paste). The sites already own the
  error text; no bridge or HIP-side change.
- **Exit 3 and `_Exit`** — matches dsv41 and the server's expectations; no unwind on a
  dead context.
- **The fatal check lives at the request-path sites, not in the serve session** — the
  session stays untouched (`serve/` needs no change); dsv41's shape.
- **Dirty flag is conservative** (any failed step, OOM included) — cheap and safe; a
  wrong "clean" verdict is the dangerous one.
- **F4 at engine level** — testable here; same observable contract as the ticket's
  caller-side wording (open question 1).
- **F5 via the partials struct, not a second pass** — the partial kernel already touches
  every logit; one extra compare + 4 bytes in an existing copy, no sync, no extra kernel
  launch on the hot path. This is the only step that could cost speed (one extra write
  and 4 readback bytes per step); the PR says so.
- **No redesign of the pool's barriers, the ring, or the bridge** — surgical per ticket.

## Learnings for the implementer

- `kv_pos_` is host-side in the .cu engine; the trunk is one sync per MoE block
  (`decode_step_impl_` L3895); a mid-step failure leaves Mamba-2 ahead of the bookkeeping.
- `C3CpuMoePool::wait()` is generation-based and safe to call twice; the guard uses that.
- `c3_ring_evict_lru` evicts any entry (interior included) — right tool for F6's reuse;
  `c3_ring_save_interior`'s never-evict rule is a different, separate rule.
- Test hooks live in `c3_gpu_engine.hpp` (`test_fail_alloc_calls`, `test_fail_prefix_copy`,
  planted-impossible-malloc pattern); the on-card tests build via the standalone
  `engine/src/cascade3/gpu` CMake and skip cleanly without a card.
- Running the on-card binary on this sandbox: compile with
  `-DCMAKE_CUDA_ARCHITECTURES=89` inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`, copy
  `libcudart/cublas/cublasLt.so.13*` + `libstdc++.so.6*` into `.scratch/cudalibs/`, run
  on the host with `LD_LIBRARY_PATH` (rootless Docker has no `--gpus`). Clean up
  `.scratch/` at the end (ticket rule).
- The server needs no change for F1; verify by reading `_raise_if_fatal_gpu`, don't edit.

## Out of scope

`engine/src/cascade3/metal/`, `server.py`, `settings-register.json`, workflow files, the
CPU engine's checkpoint code (it has no host snaps and its saves cannot OOM the same
way), any bench sweep (the reviewer runs the real pack on `chudmax`).
