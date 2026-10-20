# Design: Multi-Row Split-K Attention Blocks for Chunk Prefill

## Where attention dispatches today

`push_qsa_attention` (`metal/src/engine/q36_metal.cpp:480`) is the single shared helper for the
decode step, the chunk path (`forward_prompt_chunk`, `rows = nt`), and the MTP draft/verify rows
(`rows = 1` and `rows = mtp_d + 1` through `forward_prompt_chunk`). Per row `i` it emits, in the
split-K range (`sk_force || n_pos > SK_TG_CAP` = 8,192):

- **part**: `k_attn_sk_part` (or `k_attn_sk_part_gqa` when the GQA fold is on), grid
  `(n_chunk, H)` — unfolded — or `(n_chunk, HKV)` — folded — 256 threads; `row0 = i * H`;
  `n_chunk = ceil(n_pos / SK_CELLS)` of *this row*; partials land at
  `o = (row - row0) * n_chunk + c` in `sk_pacc`/`sk_pm`/`sk_pl`.
- **merge**: `k_attn_sk_merge`, grid `(H)`, 256 threads, same `row0`/`n_chunk`.

The kernel side is already row-blocked: `row = row0 + g.y`, `t = row / H`, `h = row - t*H`, each
threadgroup's own `npos = pos0 + t + 1`, early exit `if (p0 >= npos) return`, and the merge folds
only the row's own `nc` chunks. Scratch is sized once for `SK_ROWS_MAX = 256` rows per dispatch at
the context's max `n_chunk` (`q36_metal.cpp:2037`) — so a block of B token rows (B·H ≤ 256 rows)
fits with **no allocation change**. At H=16 the max B is 16.

Metal-proven so far: harness stage 13 runs row blocks of 16 rows = 4 tokens (test geometry H=4) at
`n_chunk = 1`, `pos0 = 0`, bit-identical to the per-token form. Never run on Metal: n_chunk > 1,
pos0 > 0, B beyond 4 tokens, and any multi-row form of the folded part kernel.

## The change

### 1. The knob

`STRATA_Q36M_ATTN_ROWS` = B, token rows per split-K dispatch on the chunk path. Unset/≤0 → 1
(today). Read once per process beside `q36_gdn_wy`/`q36_dense_mma` (`q36_metal.cpp:173-183`):

```cpp
int q36_attn_rows() {
    static const int v = [] { const char* e = std::getenv("STRATA_Q36M_ATTN_ROWS");
                              int b = e && *e ? std::atoi(e) : 1; return b < 1 ? 1 : b; }();
    return v;
}
```

Startup guard in `run()` beside the GQA fold's guards (`q36_metal.cpp:1917`): refuse (do not clamp)
when `B * H > SK_ROWS_MAX`, printing the numbers and the B max (`SK_ROWS_MAX / H`); print one
engagement line when B > 1. Decode callers (`rows = 1`) produce nb=1 blocks — byte-identical
dispatches to today regardless of B.

### 2. The blocking loop (`push_qsa_attention`, SK branch only)

```cpp
const int B = q36_attn_rows();
int i = 0;
while (i < rows) {
    const int n_pos = pos0 + i + 1;
    if (!(sk_force || n_pos > SK_TG_CAP)) {   // k_attn range stays per-row, exactly as today
        <emit row i's k_attn / folded-pair dispatch(es)>; ++i; continue;
    }
    int nb = 0;                               // the block: stop at B rows, a non-SK row, or the end
    while (i + nb < rows && nb < B && (sk_force || pos0 + i + nb + 1 > SK_TG_CAP)) ++nb;
    const int n_chunk = (pos0 + i + nb + SK_CELLS - 1) / SK_CELLS;   // the LAST row's count
    const int row0 = i * H;
    // part: unfolded grid (n_chunk, nb*H) | folded grid (n_chunk, HKV, nb); args unchanged except
    //       n_chunk/row0/grid; barrier = true (as today)
    // merge: grid (nb*H); args unchanged except n_chunk/row0/grid; barrier = true
    i += nb;
}
```

Both existing kernels run unchanged in the unfolded form — same per-(row, chunk) threadgroup body,
same scratch slot arithmetic (`o = (row - row0) * n_chunk + c` with the *dispatch's* n_chunk as the
stride), same merge. Rows below the cap keep their per-row `k_attn`; blocks form only over
consecutive SK-eligible rows.

### 3. The folded part kernel's one edit (`metal/kernels/q36.metal`, `k_attn_sk_part_gqa`)

```msl
- const int c = (int) g.x, kvh = (int) g.y;
- const int row_base = row0 + kvh * HG;
+ const int c = (int) g.x, kvh = (int) g.y, tl = (int) g.z;   // g.z: the token row inside the block
+ const int row_base = row0 + tl * H + kvh * HG;              // row0 is token-aligned
...
- const ulong o = (ulong)(kvh * HG + hh) * (ulong) n_chunk + (ulong) c;
+ const ulong o = (ulong)(tl * H + kvh * HG + hh) * (ulong) n_chunk + (ulong) c;
```

Backward compatible: `grid.z` defaults to 1 → `tl = 0` → identical to today's 2D form. The comment
"one dispatch never spans tokens" (L787) becomes "one g.z slice never spans tokens". The merge and
the unfolded part kernel take **no MSL change**. Index arithmetic only — the score chain, the
`sk_max`/`sk_sum` trees, the P·V chain and the barriers are untouched.

### 4. The dispatch counter (T13, folded in)

Choke point: `Context::run_graph` (`metal/src/mtl_rt.mm:303`) — every q36 graph dispatch encodes
through its one loop. Env `STRATA_Q36M_DISPATCH_LOG=1`, read once with the `sync_every` static-lambda
pattern (`mtl_rt.mm:309`). When on, each encoded dispatch is classified by `d.p->name` into three
buckets (substring rules, finalized in implementation; the attn bucket is the load-bearing one):

- **attn**: name contains `attn` (`k_attn*`, `k_attn_prep*`, all SK and GQA variants);
- **gemv**: the GEMV/expert family — `gemv`, `lpr8`, `expc`, `moe`, `swiglu`, `gather`, `tables`,
  `route` (the dense projections' `k_gemv_c` also lands here — the bucket is the GEMV family, which
  is what T10 will cite);
- **other**: everything else (norms, add, conv, GDN, embed, sampling).

Tally in `Context` (`mtl_rt.h` accessor pair `dispatch_tally_reset()` / `dispatch_tally()`,
counters in the Impl). `forward_prompt_chunk` resets at entry and prints one line at each of its two
returns (the `trc` early return included):

```
q36 dispatches: pos0=%lld nt=%d rows=%d attn=%llu gemv=%llu other=%llu total=%llu
```

Decode steps between chunks fall outside any reset/read window and are never printed. Off = zero
counting (the branch sits under the flag). No behavior change: the line is diagnostic; the serial
encoder, barriers and commit structure are untouched.

## The bit-parity contract

Blocking cannot reassociate anything: each (row, chunk) partial is computed by a threadgroup whose
body is unchanged, and the merge folds each row's chunks in the same order.

| quantity | contract |
|---|---|
| score | per (row, chunk, cell): the same i-ascending fp chain, `* scale` — unchanged kernel body |
| mx / e / sum | the same `sk_max`/`sk_sum` 256-thread trees per (row, chunk) — unchanged |
| P·V partial | per (row, chunk, dim): the same ascending walk over the chunk's cells — unchanged |
| partial slots | `(row - row0) * n_chunk + c` with the dispatch's n_chunk as stride — same formula, larger row span |
| merge | per row: max over the row's own `nc` chunks, then the same weighted fold — unchanged |
| dispatch records | B=1 with the knob set must equal today's records field-for-field (the sim checks this) |

Bit-identity is the design target and is expected to hold exactly; no rel-bound envelope is
introduced in this rung. If the M2 ladder ever disagrees, the knob stays off and the default stays
byte-identical (the review's §13 non-negotiable) — and the divergence would point at a real bug in
the blocking, not at arithmetic.

## Verification split (the working agreement's loop)

**Sandbox (no Metal toolchain):** the host-sim bit-parity run (`g++ -O2` + run, per the
`gqa_parity_sim.cpp` method); the full non-Metal build; source-level review of the harness stage and
the `.mm` counter (not compilable here). The sim's shape list: pos0 ∈ {0, 1, 255, 256, 257, 8191,
8192, 8193}, nt ∈ {1, 2, 15, 16, 17, 31, 512}, B ∈ {1, 2, 3, 16}, unfolded + folded, with ctx ≥
pos0 + nt so n_chunk reaches 33; the cap-straddle runs (sk_force = 0) exercise the block-splitting
at the 8,192 boundary.

**Stop-and-hand-over points (say so in the ticket chat):** after the sandbox gates pass — the next
steps are a Metal compile and the M2 runtime gates (requirements 4–11). Expected round trips: the
compile test, the parity suite, the two ladders, then the counts and the short before/after.

**M2 commands** (owner-runnable, same-day same-build pairing): the compile test;
`q36_chunk_parity` (all-OK); ladder A/B via `tools/qwen35/q36_solo_gate.py` + `q36_cmp_gate.py` with
the env sets from requirements 6–7; the counts run: `--prefill 512 STRATA_Q36M_ATTN_SK=1
STRATA_Q36M_DISPATCH_LOG=1` with and without `STRATA_Q36M_ATTN_ROWS=16`; the short before/after via
`q36_prefill_bench.py --sizes 2048 --chunks 512 --rounds 3` with the same env pairing.

## Known gotchas (from this codebase's history)

- **One command buffer per layer stays**: the per-layer `run_graph` call pattern exists because
  whole-chunk graphs raced on the M2 (rounds 8b/14). The blocking change does not touch graph
  structure — it shrinks the dispatch count inside the same per-layer graphs (and the barrier count
  drops with it — a real secondary effect worth noting in the counts).
- **Stage 13's coverage is not this ticket's coverage**: it proves the row0 mechanism at
  n_chunk=1/pos0=0/small nb. The new stage must add the never-run shapes (n_chunk > 1, pos0 > 0,
  B-token blocks, partial tails, folded multi-row) — the sim cannot compile MSL, so the stage is
  the only Metal-level proof of the new shapes.
- **`require_fit` / arg binding**: threadgroup sizes are unchanged (256); the folded kernel's
  dynamic tg_mem is per-threadgroup and unchanged; the arg lists keep their positions (a dropped
  binding reads as zeros — the #2323 class).
- **The cap-straddle's runtime branch is sim-only if the AC-11 fallback is taken**: with SK forced,
  every row is SK-eligible and the `k_attn`-inside-a-SK-chunk branch never executes on Metal. The
  per-row math is independent of the branch (bit-identity is structural); the residual risk is a
  shared misreading in the blocking loop's branch logic, which only the long-prompt run (preferred)
  or careful source review covers.
- **Scratch slots between a row's `nc` and the dispatch's `n_chunk` stay stale** — as today; the
  merge never reads them. The sim should verify the *read* set, not the whole scratch.
- The MTP verify window (`rows = mtp_d + 1`) and the draft rows run through the same helper; the
  read-once knob keeps every path on one B for the process lifetime.

## Out of scope

The T9 fused 2D FlashAttention (and any `k_attn`-range multi-row form); default flips; the CUDA
engine's same redundancy; `run_graph_seg` counter coverage; benchmark publication and hours-class
matrices; the `k_attn_sk_merge` V-shared variant (T6's pending follow-up).

## Implementation notes (from the implementation pass)

- **Commits on `feature/000685-multi-row-split-k`**: `1889b172` (engine: the knob + startup guard,
  the blocking loop, the MSL grid.z edit, the run_graph tally, the per-chunk line), `a540b4f8`
  (parity stage 13b). The sim (`sk_rows_parity_sim.cpp`, this folder): `g++ -O2` → **ALL
  BIT-IDENTICAL**, 116 checks — 16 shapes × 2 part kernels, each with the B=1 dispatch-record
  equality arm plus B ∈ {2,3,16} (cap shapes: {2,16}) att bit-identity; includes the cap-straddle
  shapes (pos0 8190/8191/8192/8193), partial-tail blocks (nt 15/17/200), and NaN-poisoned scratch
  (a stale-slot read or an out-of-place write would surface as NaN cells).
- **Sandbox reality (recorded for the next Metal-side task)**: this sandbox has no cmake and no pip
  → the root non-Metal cmake build cannot run here. The substitute that worked: **every changed
  C++ file type-checks with plain `g++ -fsyntax-only -std=c++20 -I metal/src -I metal/include -I
  include -I third_party/ggml`** (the whole 2,700-line `q36_metal.cpp` and the 2,000-line
  `q36_chunk_parity.cpp` parse clean — `mtl_rt.h` is pure C++; only the `.mm` needs macOS). Run the
  real root build in the next cmake-equipped environment; `metal/` itself is macOS-only regardless.
- **First 3D grid dispatch in this engine**: the folded part kernel's `grid[2] = nb` is the first
  `grid[2]` user in the tree. The mechanism is standard (MTLSize is 3D, `encode` passes all three,
  MSL `uint3 g` provides g.z) but it is new here — the M2 compile test and stage 13b are the watch
  items.
- **Deviation from the design's stderr format** (minor, recorded): the line drops the redundant
  `rows=%d` (nt IS the row count); B is on the startup engagement line. Actual:
  `q36 dispatches: pos0=%lld nt=%d attn=%llu gemv=%llu other=%llu total=%llu`.
- **The counter's env is read once in two places** (the `Context` ctor in `mtl_rt.mm` for counting,
  `q36_metal.cpp`'s `q36_dispatch_log()` for printing) — same process env, same value; each file
  stays self-contained (the `.mm` cannot include the engine's helpers).
- **Tail restructure in `forward_prompt_chunk`**: the final `run_graph` (out-norm + head logits)
  now runs BEFORE the dispatch line so the chunk line counts it; trace mode returns 0.0 after the
  print, as before.
- **Reviewer note applied**: the timing A/B is evidence, not a gate — a null timing result is a
  valid §12.1 finding, not a failed ticket.

## M2 session record (2026-10-20, owner + Gemini; branch commit `17f1a887`)

- **Gate 1 compile**: green — all pipelines created, the folded part kernel's grid.z form compiles
  (the first `grid[2]` user in the tree cleared its watch item at the compile level).
- **Gate 2 parity**: first run FAILED — **a real fixture bug in my stage 13b** (not the engine):
  the per-token reference used the q-sliced addressing (q offset + row0 = 0) and passed
  `pos0 = p0base`, so every token t ≥ 1 evaluated with npos = p0base + 1 instead of p0base + t + 1.
  Gemini's fix (`17f1a887`: `pos0 = p0base + t`, part and merge) matches stage 13's precedent.
  Re-run: all 44 checks OK, standard and `STRATA_Q36M_KV_F16=1` modes. Lesson recorded: the
  released engine has TWO per-token addressing styles (k_attn: q-offset; SK: row0-based) — either
  may serve as a stage reference, but pos0 must track the token either way. The SIM never had this
  bug (its reference is the released SK addressing, row0 = i*H, no slicing) — the sim validated the
  engine; Metal caught the test.
- **Discovery the session exposed (engine, accepted)**: the production chunk calls in `run()` never
  passed `sk_force` (the released chunked prefill was SK-auto-engage only, past 8,192). Gemini
  threaded it at both call sites — `STRATA_Q36M_ATTN_SK=1` now forces the pair on the chunked
  prefill too, uniform with decode and the MTP paths. Default byte-identity preserved (knob unset →
  the calls keep the default args exactly); no recorded baseline shifts (T1's forced gate was
  decode-side; T3/T6 chunk evidence used no force). A docs note in QWEN36_METAL.md's SK section is
  owed with the numbers.
- **Gate 5 dispatch counts (the mechanism evidence)**: per 512-token chunk, SK forced — attn
  10,250 → 650 (16.0x exact: 512 rows x 2 x 10 QSA layers + 10 prep → 32 blocks x 2 x 10 + 10),
  gemv 749 unchanged, other 211 unchanged, total 11,210 → 1,610 (7.0x). The counts replaced the
  static ~20,480 estimate.
- **Gate 6 timing (evidence, not a gate)**: 2048-token prompt, 512 chunks, SK forced — TTFT 80.4 →
  79.4 s (25.5 → 25.8 tok/s, ~1.2%). Consistent with the calibration: at this depth the chunk cost
  is KV-bandwidth-bound and dispatch overhead is a minor term; the counts are the mechanism
  evidence, and the §12.1 falsifiability clause reads this as expected, not as a failure.
- **The ladder gap (open)**: ladders A/B ran WITHOUT `--prefill` — the prompt read went
  token-by-token (rows=1 everywhere), so the 10/10s prove the knobs do not disturb token-by-token
  serving but the blocked path was not in the loop end-to-end. The kernel-level proof stands on
  stage 13b; the end-to-end gate is the A'/B' re-run with `--prefill 512` (now meaningful thanks to
  the sk_force threading).

## Runbook pointer (2026-10-20)

This ticket's M2 before/after is measured and merged (PR #13; the numbers live in
`docs/QWEN36_METAL.md` §6's multi-row bullet). The validation session's runbook card
(`spt_01m5bgj85gewt1qgve81w25r8z` — helix-specs `design/tasks/000690_validation-session-1/design.md`,
mirrored in-repo as Strata `docs/M2_VALIDATION_SESSION_RUNBOOK.md`) cites these numbers as the scoreboard's
already-filled "Dispatches per 512-token chunk" cell — no re-run at the session.
