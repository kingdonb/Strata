# Design: Parallel Associative Scan & 2D Tiled GEMM for Metal Prompt Prefill

## Where this plugs in

`forward_prompt_chunk` (`metal/src/engine/q36_metal.cpp`) runs one chunk of `nt` rows through all
layers as per-layer graphs of barrier'd dispatches (one command buffer per layer — the round-8b/14
race lesson). Per GDN layer today:

```
k_conv_chunk → k_gdn_chunk (SERIAL: T tokens walked inside one dispatch)
             → k_gated_norm_chunk → push_c_gemv(ssm_out)
```

`k_gdn_chunk` (q36.metal L1247): grid (HV=48) × 128 threads; thread (h, tid) owns state row
`(h*D + tid)` of the head's D×D fp32 state (`S + (h*D + tid)*D`, D = ssm_state_size = 128). Per token
it repeats `k_gdn`'s arithmetic exactly — q/k RMS norms (block_sum), `g = exp(softplus(alpha+dt)*a)`,
`b = sigm(beta)`, then per thread: `S *= g; dot = Σ S·k; d = (v − dot)·b; S += d·k; o = Σ S·q` — 2
barriers per token so the shared q/k staging can be rewritten. In matrix form (row-vector state,
exactly §4 Priority 2's formula):

```
S_t = g_t · S_{t-1} · (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ ,   o_t = S_t q_t
```

`push_c_gemv` (L782) → `k_gemv_c_<type>` (L879): grid (n_out/8, nt/tpb); each simdgroup owns one
weight row and walks the chunk's tokens serially, re-dequantizing the row per token
(`deq_dot` per unit, simd_sum reduce). The n_in = 2048 expert products run the decode `k_gemv_lpr8`
with grid[1] = nt instead — bit-identical by construction (the token-loop shape changes fma
contraction by ~1 ulp and greedy flips on near-ties; q36.metal L933). Both shapes re-pay dequant
arithmetic per token.

The mac-kern chain (`window.cpp` + `prompt_chain.inc`) is a separate prompt/decode path for the
generic Metal engine — this ticket does not touch it; it is the **donor** of both techniques.

## Decision 1 — GDN scan = the WY/UT chunked form, ported (not reinvented)

`metal/kernels/gdn_prompt.metal` L325–485 already implements the parallel associative scan for this
exact recurrence in the WY/UT (chunked) form, with GC = 32, and
`metal/tests/gdn_prompt_parity.cpp` proves it against the sequential recurrence at y rel < 1e-5,
state rel < 1e-5 (fp16 out < 1e-3), ragged T ∈ {1, 3, 37, 300} — "the sequential recurrence's algebra;
the rounding differs". The form:

- **cprep** (parallel per (head, 32-token chunk)): log-space gate prefixes `lg_t`; the strictly-lower
  triangular `A_ts = β_t (k_t·k_s) exp(lg_t − lg_s)`; forward substitution per column of
  `B = [β v | β G k]` → `U` (drives the state) and `W` (state coefficients).
- **cstate** (per head, 32 state columns): the chunks in order — `delta = U − W·S_in` (parallel over
  tokens/columns), the inter-chunk output `o = exp(lg_t)·S_inᵀ q_t`, and the state update
  `S_out = G_L·S_in + Σ_s exp(lg_L − lg_s) k_s δ_sᵀ`.
- **cout** (parallel per (head, chunk)): the intra-chunk output
  `o += Σ_{s≤t} (q_t·k_s) exp(lg_t − lg_s) δ_s`, × 1/√128.

This is the standard parallel-scan decomposition for gated linear attention: everything inside a
32-token block is parallel (a 32×32 triangular solve + small matmuls), and the remaining sequential
part is the inter-chunk walk — **O(T/32) in-kernel steps instead of O(T)**, with 3 dispatches instead
of 1. A full O(log T) Blelloch over 128×128 affine chunk maps was rejected: the composed linear part
is dense (128³ MACs per compose per head), so the tree costs more than it saves at T ≤ 2048 chunks;
the WY closure is the cheaper realization of the same associativity. If the profile later shows
`cstate`'s serial walk mattering, the ladder is: GC = 64 template (halves the steps, same code), then
a segmented two-pass combine (pass A: per-segment maps from zero state, parallel; pass B: apply P ≈
√(T/32) segment maps in order; pass C: re-emit outputs, parallel) — recorded here so the follow-up
does not restart the analysis.

Port specifics (the deltas from the mac-kern originals, all mechanical):
- **State layout**: mac-kern `S[(i·hv + h)·S + j]` → q36 `S[(h·D + i)·D + j]`; row-block indexing
  (`i0 = sg·RB`) adapts directly.
- **Stage split**: q36 already runs `k_conv_chunk` (conv + SiLU + history), so the port's prep kernel
  (`k_gdn_prep_c`) replaces `gdn_pre`'s conv half: it reads `conv_out_c` and produces the normalized
  `qn` / `kn`, `vc`, and `gb` (gate, beta) — with `k_gdn_chunk`'s exact per-token reduction order
  (block_sum) so the prep stays bit-identical and the only reassociation left is the scan itself. The
  sequential path's `kq` staging is not needed by the WY form (cout builds the intra-chunk M matrix
  from q·k directly).
- **Post stage**: `k_gated_norm_chunk` reads `o` and is unchanged; the conv history write is
  untouched.
- **Dispatch shape per GDN layer with the knob on**: `k_conv_chunk → k_gdn_prep_c → gdn_cprep_c →
  gdn_cstate_c → gdn_cout_c → k_gated_norm_chunk`, all barrier'd, same one-command-buffer-per-layer
  structure.
- **Scratch**: `U`/`W`/`delta`: HV × NC × 32 × 128 fp32 each (`NC = ⌈T/32⌉`), `lgo`: HV × NC × 32 —
  ~38 MB at chunk 512, ~152 MB at chunk 2048; allocated once in `init_prompt` when the knob is on,
  sized for the run's largest chunk, counted into the working-set refusal (AC8).

## Decision 2 — Dense projections = dequant-once + 2D tiled matmul2d, ported

`metal/kernels/dense_mm.metal` (donor, already in this binary via `pc_setup`) provides: `act_f16`
(fp32→fp16 staging of the chunk's X rows), `dq_f16<F>` (any supported GGUF type → fp16 rows, one
thread per unit, `DQ_` covers exactly the type set `push_c_gemv` dispatches) and `gemm_f16<TM,TN,SG>`
(MPP `matmul2d`, TM×TN threadgroup tiles over a 2D grid, fp32 output). The mac-kern chain runs it on
this M2 today, so hardware/OS support is proven, and `metal/tests/dense_mm_parity.cpp` is the
tolerance-pattern reference.

Port shape in the q36 chunk path, behind `STRATA_Q36M_DENSE_MMA=1`:
- `push_c_gemm` mirrors `push_c_gemv`'s call sites; the eligible matrices are the large dense ones —
  `attn_qkv`, `attn_gate`, `ssm_out`, QSA `attn_q/k/v/attn_output`, `ffn_gate_shexp/up_shexp/
  down_shexp`. `ffn_gate_inp` (router), `ssm_alpha`, `ssm_beta` and the routed experts
  (`k_expc`/`k_gemv_lpr8`) keep the sequential path (tiny or parity-owned).
- Per chunk per layer: `act_f16` once for `hc`, then per matrix `dq_f16` into a fp16 arena
  (largest = qkv: 10240 × 2048 fp16 = 40 MB; two arenas ping-pong so the next dequant overlaps the
  previous matmul) and one `gemm_f16` dispatch. Weight traffic per matrix drops from
  T × row_bytes (re-read/re-dequant per token) to one dequant pass + one fp16 read.
- Quantization formats: `dq_f16` exists for every type the q36 dense matrices use (T_F32 … T_IQ4_XS).
  Rounding to fp16 costs ~5e-4 relative per element — inside AC2's 1e-3 envelope, and the same
  operand precision the mac-kern chain already ships.
- The arena bytes join the startup accounting when the knob is on (AC8).

## Gating, fallback, and the knobs

- Knobs: `STRATA_Q36M_GDN_WY=1`, `STRATA_Q36M_DENSE_MMA=1` (the `STRATA_Q36M_ATTN_SK` /
  `STRATA_Q36M_ATTN_GQA` pattern). Read **once** in `run()` into plain bools (unlike the fold's
  point-of-use reads — here verify windows and commits must never mix paths), passed down;
  `init_prompt` compiles the new pipelines only when the corresponding knob is on, so the
  knobs-off startup and behavior are unchanged (AC1).
- Composition: independent knobs, so the bench can attribute each lever; both compose with
  `STRATA_Q36M_ATTN_SK` / `STRATA_Q36M_ATTN_GQA` (attention untouched).
- MTP: the verify window is a chunk pass; with the knobs on it runs the new path end to end (verify
  and the commit's re-run take the same path — AC5). The window-scratch checkpoint/commit mechanics
  are untouched.
- Fallback: with a knob off, the exact released kernels run — the sequential path is the permanent
  escape hatch, which is what makes tolerance-based gates safe to ship.

## Parity strategy (the relaxed-gate regime)

1. Kernel level (harness, deterministic): prep bit-identical; WY trio vs `k_gdn_chunk` rel bounds
   (the `gdn_prompt_parity` scheme: y < 1e-5, state < 1e-5, ragged T); MMA dense vs `k_gemv_c` rel
   < 1e-3. New stages in `q36_chunk_parity.cpp`, plus a `--bench` mode printing per-part timings.
2. Engine level (empirical): the 10-prompt ladder, knobs on vs off, greedy 128, twice — 10/10
   token-identical is the gate for anything default; a divergence is measured (first-divergence token,
   teacher-forced KL via `tools/qwen35/kl.py` on parity-prompt prefixes) and documented, per the CUDA
   chunk precedent (KL ~4e-3 from chunk size alone, accepted and recorded).
3. Regression guard: knobs-off base json byte-identical to the pre-change build (AC1), and
   `q36_compile_test` extended (AC3).

## What the levers are expected to buy (honest sizing)

- GDN: the serial chain per layer-chunk goes from ~512 iterations (2 barriers + ~384 MACs each, one
  48×128-thread wave) to ~16 chunk-steps with the heavy work parallel over ~48×(T/32) threadgroups;
  measured per-part timings (AC6) will size it. The old path's GDN share of chunk time is not
  published — the harness bench mode produces that number first, before any kernel is swapped.
- Dense: removes the per-token re-dequant (the arithmetic that scales with T) and moves the MACs to
  the matrix units; the mac-kern chain's measured usage of the same kernels is the existence proof.
- Attention (per-row dispatch sequence, KV re-reads at depth): unchanged here — T6's fold
  (`STRATA_Q36M_ATTN_GQA=1`) is the lever for that term, and the bench matrix should record one
  fold-on row so the docs show the levers separately.
- The §4 projection (1,500–3,000+ tok/s ⇒ 4K in <2 s) predates the measurements in §6 and implies
  >12 TFLOPS sustained on the M2 for a 3B-active model (≈24.6 TFLOP per 4K prompt); requirements.md
  open question 1 carries the decision on how to gate that number.

## Re-scope decision (2026-10-19, the user's call)

The user forewent the hours-class TTFT benchmark matrix in favor of ad-hoc validation: a live server
session at `--ctx 16384 --prefill auto --kv-f16` with `STRATA_METAL_STREAM=1`, `STRATA_Q36M_PREFILL=1`,
`STRATA_Q36M_ATTN_GQA=1`, `STRATA_Q36M_GDN_WY=1`, `STRATA_Q36M_DENSE_MMA=1` (~11.8 GB resident), six
requests, 1,051 cumulative tokens, decode 12.2-16.3 tok/s and 57-66 ms/step throughout — including at
depth, where the pre-ticket build collapsed to 2.7-3.2 tok/s. Reported kernel numbers from the same
round: GDN 167.7 → 11.5 ms (14.6x) and dense 110.2 → 7.2 ms (15.3x) per 512-token chunk. Attribution
honesty: the depth-decode stability is T6's fold + T5's halved caches (both merged, prior tickets);
this ticket's measured contribution is the prefill kernel paths and the short-chunk TTFT deltas
(−40-44%). AC6/AC7 are closed as re-scoped: docs/QWEN36_METAL.md §10 records the numbers and the
no-flip verdict (the knobs stay opt-in; the ≥5x default-change matrix was not run). The merge
criterion is the quick-gate list on the current tip (the compile test's MMA block, the six `mma`
parity stages, the MMA ladder, both-knobs + MTP) — minutes, not the skipped hours.

## Measured (slice 1, M2 24 GB, UD-Q2_K_XL, commit 4836ba99, 2026-10-18)

- **GDN kernel, `q36_chunk_parity --bench`** (median of 5 after warm-up): T=512 — `k_gdn_chunk`
  167.730 ms → prep 0.834 + cprep 2.172 + cstate 6.742 + cout 1.729 = **11.476 ms (14.6x)**; T=2048 —
  670.919 ms → 3.580 + 8.680 + 26.007 + 6.674 = **44.942 ms (14.9x)**. cstate is the largest WY part
  (59% at both sizes) — the GC=64/segmented-scan follow-up lever if it ever matters.
- **Parity**: wy out rel 2.51e-07, wy S rel 1.21e-07; T=40 two-chunk: 2.99e-07 / 1.26e-07 — the 1e-5
  bound has ~40x margin; prep v/beta bit-exact.
- **Ladders**: knobs-off byte-identity 10/10; `STRATA_Q36M_GDN_WY=1` 10/10 twice (determinism incl.);
  `--mtp 2` with the knob 10/10 vs base (12.9 tok/s decode).
- **End-to-end TTFT** (short chunks, the GDN knob alone): p01 1917→1090 ms, p02 1952→1118 ms,
  p08 2247→1258 ms (−40-44%).
- Pipeline max threads: prep/cprep/cout 1024, cstate 640 (dispatch tg 256 fits both).

## Mid-flight events (2026-10-18/19, while the first M2 round ran)

- The M2 team validated slice 1 as it landed and pushed `4836ba99` directly to the task branch:
  `k_gdn_prep_c` used `HV` without declaring it (a class of bug the Linux side cannot catch — MSL
  compiles only on the Mac); their fix reads it from `threadgroups_per_grid`, which needs no dispatch
  change (builtins take no arg slot). Lesson recorded: audit new MSL for undeclared identifiers
  before every Mac round; the dispatch-shape cross-check (arg counts vs buffer indices) is scriptable
  and was done for all four kernels + the three MMA kernels.
- Slice 2's commit landed on the same task branch (`3dca4b47`, rebased onto their fix) rather than a
  separate stacked branch — the pending PR proposal was written for slice 1 only, so when it opens it
  carries both slices. The knobs are independent, so the single M2 round validates each separately
  (compile test + parity cover both; the ladder runs per knob combination). If the reviewer prefers
  the two-PR split anyway: reject the proposal, and the branch splits into the task branch
  (`4836ba99`) + a stacked `feature/000683-dense-mma` at `3dca4b47` rebased onto it.

## Implementation Notes (slice 2, updated while implementing)

- **The donor kernels are reused verbatim, not ported.** `metal/kernels/q36_dense.metal` is a copy of
  `dense_mm.metal` (the repo's "copied from; keep in step" convention) with three more dq types —
  `T_Q2_K`, `T_IQ2_XS`, `T_IQ3_XXS` — the types `k_gemv_c` has and the donor's dq list lacked. They
  work through the GENERIC `DW<F>` path (mma.metal's primary template, which delegates to quant.metal's
  `deq<F>`, which covers them — specializations verified at quant.metal L157/L185/L336/L406/L436). The
  q36-side lib compiles the donor set `quant + units + mma` (mma.metal is DW<F>'s home and
  self-instantiates) only when the knob is on — the no-flag startup compiles nothing extra.
- **The dq_f16 host names are numeric** (`dq_f16_12` for Q4_K): the donor's two-level `DQ_` macro
  exists precisely to force the type-token macros (quant.metal's `#define T_Q4_K 12`) to expand before
  stringification. The q36 host enum's values match the MSL defines exactly (verified type by type,
  including this repo's T_IQ4_XS = 23). Dispatch is `"dq_f16_" + std::to_string(ty)`, the
  prompt_chain.inc/prompt_parity.cpp convention.
- **One weight arena, not two.** The reviewer's ping-pong note assumed overlap; the q36 chunk graph's
  dispatches are all barrier-ordered (the round-8b/14 race lesson), so a second arena has nothing to
  overlap into. `s.wh_c` is one max-sized arena (40 MB at the qkv shape), reused per matrix.
- **Arena sizing scans the model's actual tensors** (all layers, the ten eligible names, filtered by
  dq-pipeline support) rather than assuming geometry: `xh_c` = CT × max n_in halves (ssm_out's 6144 is
  the largest input), `wh_c` = max n_out×n_in halves. Matrices whose type has no dq pipeline fall back
  to `k_gemv_c` per matrix at dispatch time (the same check the sizing used), so a mixed-quant model
  engages the MMA path exactly where it can.
- **The harness stage runs at the harness geometry, not T = 512** (tasks.md deviation, recorded): the
  parity stage uses M = 8 rows inside a 64-row tile and NOUT = 96 inside two 64-wide tiles — which is
  what actually exercises the matmul2d ragged clamp (M/N extents travel in GemmArgs; the MPP tensors
  clamp) — while the T = 512/2048 timings live in the bench mode at the attn_qkv shape for Q4_K and
  Q2_K. F32 weights in the stage are filled as floats (the byte-sanitize would denormal them past
  fp16's range and the MMA side would read zeros); BF16 is not staged separately (bf16 values
  round-trip exactly through fp16 — the F32 case covers it).
- **The MMA stage gate is 1e-3, not 1e-5**: the dominant error is the fp16 operand rounding
  (~2⁻¹¹ ≈ 5e-4 per element, K-independent for random-sign sums), matching dense_mm_parity's "vs
  exact" reporting; 1e-5 remains the WY stages' gate (reassociation only, no operand re-rounding).
- **Validation state**: engine, harness and compile test pass `g++ -fsyntax-only` on Linux; the MSL
  (q36_dense.metal and the second lib set) compiles only on the Mac (task 9's round).

## Implementation Notes (slice 1, updated while implementing)

- **Scale placement resolved.** The donor folds no scale into `qn` and applies 1/sqrt(128) once at the
  output write (`gdn_scan_r` L218, `gdn_cout` L483); q36's decode folds 1/sqrt(D) into `sh_q`
  (k_gdn L256) and applies none at output — the same total scaling, one factor each. The port follows
  q36's convention: `k_gdn_prep_c` folds the scale into `qn`, `k_gdn_cout_c` writes `o` unscaled. This
  makes the WY path's `o` directly comparable to `k_gdn_chunk`'s `out` buffer.
- **The port's only structural change is the state indexing** (donor `S[(i·hv+h)·S+j]` → q36
  `S[(h·D+i)·D+j]`, i.e. the cstate load/store lines; `o`, `qn`, `kn`, `vc`, `gb`, `U`, `W`, `delta`,
  `lgo` keep the donor's expressions verbatim). The donor orientation maps cleanly: the cstate
  thread's 16 registers hold `S[h][value j][key i0..i0+15]`, which also makes the q36 state access
  contiguous (the donor's was stride-`hv·S`).
- **What the harness can and cannot check GPU-vs-GPU** (adjusted AC2 reading): the v copy and the
  beta gate are bit-exact checks (vc vs the conv v-slice; gb.y vs `k_gdn_gb`'s transform — a compiled
  but never-dispatched kernel, ideal as a reference). The q/k norms cannot be isolated (simd_sum's
  tree is GPU-defined, and `k_gdn_chunk` keeps its norms inline) — they are bit-identical **by
  construction** (the same `block_sum`, the same 128-thread mapping per (token, head), the same
  formulas) and guarded by the composite rel bounds (`wy out`/`wy S` < 1e-5, `wy out 2c`/`wy S 2c` at
  T = 40 for the multi-chunk + ragged-tail path). gb.x has no GPU-vs-GPU check (no exp-elementwise
  kernel to reference); it is covered by the composite bounds.
- **A harness bug caught while writing stage 9b:** stage 9's runs mutate S1/S2 to their FINAL states,
  so the WY stage needed a pristine copy of the initial state (`S0`, added to stage 9) — otherwise the
  comparison would have compared two different token walks.
- **AC8 is satisfied by allocation order, not an est change:** the WY scratch allocates inside the
  `ct > 0` block, which runs BEFORE the working-set refusal — `cx.allocated()` already counts it, so
  the est arithmetic needed no edit (mtp_bytes/kv_est are the only not-yet-allocated terms the gate
  adds manually). A stderr line prints the scratch size when the knob engages.
- **Knob read-once implemented as a function-local static** (`q36_gdn_wy()` next to `env_flag`) —
  process-lifetime, so the MTP verify window and the commit re-run cannot diverge; signatures stay
  untouched (no param threading needed). Slice 2's `q36_dense_mma()` will follow the same shape.
- **Kernel names**: `k_gdn_prep_c`, `k_gdn_cprep_c`, `k_gdn_cstate_c`, `k_gdn_cout_c` in q36.metal
  (the `k_*_c` chunk-kernel convention; the donor's `gdn_c*` names stay in the donor lib). Host-side
  width constants `WY_GC = 32` / `WY_S = 128` sit next to the SK_* constants, with the
  `ssm_state_size != 128` startup guard.
- **Validation state**: all three C++ files pass `g++ -fsyntax-only -std=c++17` on Linux; the MSL
  compiles only on the Mac (task 6's round). Brace/paren balance and kernel count checked by script.

## Codebase notes for the implementer (learned while writing this spec)

- **Two Metal prompt paths exist.** `q36_metal.cpp` (this ticket's target, the Qwen3.6-35B-A3B
  engine, tickets T0–T6) and `window.cpp` + `prompt_chain.inc` (the mac-kern chain for the generic
  Metal engine — MPP tiled GEMMs, grouped-MMA experts, the WY GDN form). Donor code lives in the
  second; the parity harnesses `gdn_prompt_parity.cpp` / `dense_mm_parity.cpp` / `prompt_chain.cpp`
  are the donor-side references.
- **The T2 bit-parity contract is why the current path is slow**: `k_gdn_chunk` re-runs `k_gdn`'s
  exact arithmetic (comment at q36.metal L1244) and the n_in=2048 products deliberately run the decode
  kernel (comment at L933 — a ~1-ulp fma-contraction difference flips greedy on near-ties). This
  ticket relaxes that contract deliberately, with measurement and fallback; do not silently mix the
  two regimes in one kernel.
- **Env-knob conventions**: `STRATA_Q36M_ATTN_SK=1`, `STRATA_Q36M_ATTN_GQA=1` (point-of-use read with
  a startup guard), `STRATA_Q36M_MEM_OK`, `STRATA_Q36M_TRACE`. New knobs follow the naming; the
  read-once variant is justified in this design because of verify/commit path consistency.
- **Pipelines compile lazily** (`init_prompt` only when `--prefill`/`--mtp` on): keep that pattern so
  knobs-off startup does less, unchanged.
- **Gate tools**: `tools/qwen35/q36_solo_gate.py` / `q36_cmp_gate.py` / `q36_prefill_bench.py` /
  `kl.py`; harnesses `q36_chunk_parity.cpp` (38 stages at the last green run), `q36_compile_test.cpp`
  (fixed-kernels list needs the new names). The docs' number style: what, hardware, date, build —
  every claim carries its measurement.
- **Geometry constants** (q36): N=2048, HV=48, HK=16, DS=128, C=10240, ZV=6144, head_dim 256, HG=8,
  256 experts top-8; layers split by `core::is_qsa_layer` (GDN layers + QSA attention layers). The
  chunk path also serves the MTP verify window (D+1 rows) and per-row attention dispatches stay
  per-row (T2 contract) — both must keep working under the knobs.
- **The M2 race lesson** (T2's `f6f57bd7`/`62eba361`/`36b394c8`): one command buffer per layer; the
  whole-chunk single-graph and concurrent encodings raced nondeterministically. Any new dispatch
  follows the barrier'd per-layer pattern; no new commit structures.
