# Requirements: Host-Sim Parity for the Routed-Expert MoE Path

## Background

T10 (batched MoE GEMM for routed experts, `docs/QWEN36_METAL_ROADMAP.md`) will regroup the chunk's
routed-expert products through the `q36_dense.metal` donor (`push_c_gemm`'s dequant-once MMA path)
behind an opt-in knob. Every step of that dev loop currently costs a Metal compile/run on the
owner's M2 — the same round-trip wall T9-r1 worked around with a host-side simulation (the
`sk_rows_parity_sim.cpp` method, following T6's `gqa_parity_sim.cpp`; T6's fold kernels had
bit-identity re-proven on the host sim before any Metal run). The more the sim covers, the more a
kernel candidate validates before anyone touches a Mac.

Today the host sims cover attention only. The routed-expert path has Metal-level proof
(`metal/tests/q36_chunk_parity.cpp`: route, tables, expert gemv, the moe2048 lpr8 chain, the
combine) but no host-side reference a batched-GEMM candidate can be diffed against, and no
rows-per-expert accounting — the mechanism evidence T10's hybrid-dispatch threshold needs
(review §13: "the threshold comes from T13's rows-per-expert histogram").

Model geometry this targets (`docs/QWEN36_METAL.md` §1): 256 routed experts + 1 shared, top-8,
n_embd 2048, routed and shared FFN width 640. On the chunk path (`gu_lpr8`,
`metal/src/engine/q36_metal.cpp:1387`): the gate/up expert products run the decode `k_gemv_lpr8`
per entry (n_in 2048), the down product runs `k_expc` (n_in 640), the router and shared-expert
gate run `push_c_gemv`'s n_in==2048 branch.

This ticket (T10-r0) is the prep. Sandbox-only by design — no Metal compile, no M2 session; the
sim IS the deliverable. Working agreement (2026-10-20 rev. 2): development and verification in this
sandbox; the PR may queue behind T9-r1's per the one-change-per-PR convention.

## Scope

1. Extend the host-sim parity harness to the routed-expert path: `push_c_gemv` / `push_c_lpr8`
   arithmetic, the per-entry gather and routing behavior, and the dequant-once donor path
   (`q36_dense.metal`'s matrix-unit path at the `k_gemv_lpr8` shapes — the 2,048-dim gate/up
   projections across ~16 rows per expert), so a future batched-GEMM candidate is validated
   host-side (bit-identity or a measured rel-bound envelope) before any Metal compile.
2. Add rows-per-expert histogram accounting at the sim level (per chunk size, from the sim's
   routing replay) — the mechanism evidence T10's hybrid-dispatch threshold needs. The
   authoritative on-Metal histogram still comes from T13's instrumentation lineage (the
   `STRATA_Q36M_DISPATCH_LOG` counter landed with T9-r1); the sim's version is the dry-run.
3. Wire the sim's MoE stages into the existing parity harness conventions (the `q36_chunk_parity`
   stage pattern) so T10's candidate plugs in without new infrastructure.

## User Stories

1. **As the T10 implementer**, I want a host-sim that transcribes the routed-expert path's
   production arithmetic (`push_c_gemv` / `push_c_lpr8`, the per-entry gather and routing, the
   `k_expc` grouped form) and exposes a candidate arm at the donor's dispatch shapes, so I validate
   a batched-GEMM candidate host-side before any Metal compile.
2. **As the maintainer setting T10's hybrid-dispatch threshold**, I want rows-per-expert
   histograms per chunk size from the sim's routing replay, so the threshold discussion starts
   from numbers instead of the static ~64-at-2k/~16-at-512 estimate.
3. **As a reviewer of T10's parity evidence**, I want the sim's stages to follow the
   `q36_chunk_parity` conventions (same stage/check/exit semantics), so the sim's verdicts and the
   eventual Metal stages read as one contract, and T10's candidate plugs in as one more arm.

## Acceptance Criteria

All gates are **[S]** (verified in this sandbox). There are **no [M] gates** — this ticket runs no
Metal compile and no M2 session.

1. **[S] Sim builds and runs green**: `metal/tests/moe_sim.cpp` compiles and runs with plain g++
   in the sandbox (with `metal/src/ref_quant.cpp`; exact build line in the file header); every
   stage reports OK per its contract; exit 0.
2. **[S] Routed-expert reference coverage**: stages cover (a) `k_route_chunk` routing (ids + wts,
   bit-identical vs an independent same-order reference), (b) `k_tables` and the entry tables
   (bit-identical; placement rank-order invariance checked — the outputs do not depend on the
   atomic rank order), (c) `k_gather_t` (exact row copies), (d) `push_c_gemv`'s both branches
   (`k_gemv_c` and the n_in==2048 `k_gemv_lpr8`/`zero_ids` form) plus the branch-selection table,
   (e) `push_c_lpr8` per-entry experts vs `push_c_expc` over the same routing — bit-identical
   where the accumulation order matches, otherwise the measured rel envelope printed (the engine's
   documented ~1 ulp / 5e-7 class).
3. **[S] Donor arm at the expert shapes**: the dequant-once donor transcription (`act_f16` +
   `dq_f16` + `gemm_f16`, per-expert batches over the replayed routing) at the gate/up shape
   (n_in 2048 → 640) and the down shape (n_in 640 → 2048): within 1e-5 rel of the fp16-operand
   reference (the `dense_mm_parity` precedent) and within the measured rel envelope of the
   exact-quant GEMV reference (envelope printed and recorded; the ~1e-3 fp16-rounding class is the
   expectation, labeled as expectation).
4. **[S] Full-chain stage**: the transcribed end-to-end MoE chunk chain (router → route →
   tables/gather → gate/up → swiglu → down → shared expert → combine) vs an independent float
   reference — measured envelope recorded; the chain re-run with the donor arms swapped in gives
   the end-to-end donor envelopes at eh/ey/x (the numbers T10's Metal ladder re-measures at the
   moe2048 stages).
5. **[S] Rows-per-expert histogram (the dry-run)**: the routing replay tallies rows per expert for
   chunk sizes {128, 512, 1024, 2048} × router-logit distributions {uniform, skewed, peaked} ×
   ≥3 seeds; tables print entries, distinct experts hit, min/median/mean/p90/max rows, tail counts
   (experts with 0 and ≤2 rows), the entry share above thresholds {4, 8, 16, 32, 64}, and the
   implied GEMV/GEMM dispatch split at each threshold. Summary recorded in the ticket chat and
   docs; labeled dry-run.
6. **[S] Convention wiring**: the sim's stages/checks/exit code mirror `q36_chunk_parity.cpp`'s
   conventions (`check` with NaN tracking, `check_rel`, per-stage one-line verdicts, all-OK
   summary); the file header documents the candidate-arm plug-in (add one arm function, register
   it, re-run — no new infrastructure).
7. **[S] No production-path changes**: no engine, MSL kernel, shared-header or
   `q36_chunk_parity.cpp` edits; the only repo additions are the sim file (+ the docs note). The
   default path stays byte-identical by construction.

## Non-Goals

- Implementing the batched GEMM itself (T10 proper, after T9-r1's histogram data lands) — the sim
  only reserves its plug-in point.
- Any Metal kernel or `q36_chunk_parity.cpp` change (T10 adds the Metal stages when the kernel
  exists).
- M2 sessions, benchmark numbers, benchmark publication.
- The CUDA/HIP engine (its MoE path has its own tests).
- A real-router-logit replay hook (dump-and-replay needs an M2 trace dump — deferred; see Open
  Questions).
- CI wiring for the sim (the metal tests glob builds it on macOS; on Linux the build line in the
  file header is the contract).

## Open Questions

Both resolved at design approval (owner's delegation, 2026-10-21):

1. **Sim placement: in-repo `metal/tests/moe_sim.cpp`.** The drift argument is decisive — sims
   living outside the repo drift from the kernels they transcribe; the macOS tests glob builds it
   next to the parity harness it mirrors, and T10's PR edits the same file so the candidate arm
   lands where the reference lives.
2. **Histogram inputs: synthetic-only** (uniform / skewed / peaked, fixed seeds); the
   dump-and-replay hook is skipped — speculative infrastructure until an M2 trace dump exists (the
   T11-reframe lesson). The authoritative histogram remains T13's on-Metal counter lineage; the
   sim's version is the labeled dry-run.

Reviewer correction carried into tasks: T9-r1's PR (#13) and T8-r1's (#15) are already merged —
this ticket's PR opens directly, no queueing.
