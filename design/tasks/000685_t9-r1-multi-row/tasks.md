# Implementation Tasks: Multi-Row Split-K Attention Blocks for Chunk Prefill

- [x] Host knob: `q36_attn_rows()` (read once per process) beside `q36_gdn_wy` in `metal/src/engine/q36_metal.cpp`, with the startup guard (refuse `B*H > SK_ROWS_MAX` with the numbers) and the one-line engagement print in `run()`
- [x] Host blocking loop: rewrite `push_qsa_attention`'s SK branch to form B-token-row blocks (cap-straddle aware), emitting part (grid `(n_chunk, nb*H)` unfolded) + merge (grid `(nb*H)`) per block; `k_attn` range and all `rows == 1` callers unchanged
- [x] MSL edit: `k_attn_sk_part_gqa` multi-token indexing (`tl = g.z`, `row_base = row0 + tl*H + kvh*HG`, scratch `o = (tl*H + kvh*HG + hh)*n_chunk + c`) + comment update in `metal/kernels/q36.metal`
- [x] Host plumbing for the folded variant: SK branch emits the folded part dispatch with grid `(n_chunk, HKV, nb)` when the GQA fold is on
- [x] Dispatch counter (T13): `STRATA_Q36M_DISPATCH_LOG` read-once tally in `Context::run_graph` (`metal/src/mtl_rt.mm`), bucket classification by pipeline name (attn / gemv / other), `dispatch_tally_reset()/dispatch_tally()` accessors in `metal/src/mtl_rt.h`
- [x] Per-chunk stderr line: reset at `forward_prompt_chunk` entry, print `q36 dispatches: pos0=... nt=... attn=... gemv=... other=... total=...` at both returns
- [x] Host sim: `sk_rows_parity_sim.cpp` in this task folder (transcribe both SK part kernels + merge, both blocking forms, shared reduction primitives; dispatch-record equality for the B=1 arm) — run to ALL BIT-IDENTICAL across the design's shape list (116/116 checks: 16 shapes x 2 part kernels, incl. cap-straddle 8190-8193, partial tails, NaN-poisoned scratch)
- [x] Parity harness: extend `metal/tests/q36_chunk_parity.cpp` past stage 13 with the multi-row stage(s) — n_chunk > 1, pos0 > 0, B-token blocks, partial tails, unfolded + folded part kernels, memcmp vs the per-token form (stage 13b: 6 checks, run on M2)
- [x] Sandbox validation: no cmake/pip in this sandbox → the root cmake build cannot run here; the substitute verification is recorded in design.md (every changed C++ file type-checks with `g++ -fsyntax-only` + the repo include paths; the sim 116/116). The real root build rides with the M2 session / PR environment
- [~] CHAT STOP — hand to owner: exact M2 commands for the compile test, `q36_chunk_parity`, ladder A (SK forced, rows 16 vs unset), ladder B (SK+GQA composition), the counts run (`STRATA_Q36M_DISPATCH_LOG=1` before/after), and the short before/after timing
- [ ] Iterate with the owner on any M2 failure (expected: a few round trips; keep the knob off and the default byte-identical until every ladder passes)
- [ ] Optional deep-context cross-check in production shape (no SK force, read crossing the 8,192 cap), rows off vs on, token-identical
- [ ] Docs: record the measured dispatch counts and the before/after numbers with hardware/date in `docs/QWEN36_METAL.md`; note the rung's status on T9/T13 in `docs/QWEN36_METAL_ROADMAP.md`
- [ ] Promote to a pull request (one PR: engine + MSL edit + harness stage + docs) for full validation
