# Design: Host-Sim Parity for the Routed-Expert MoE Path

## The chunk's MoE chain today (what the sim mirrors)

Per MoE layer of `forward_prompt_chunk` (`metal/src/engine/q36_metal.cpp`, the L1357–1477 block),
with `nt` tokens, `n_ent = nt * K`:

1. **Router GEMV** — `push_c_gemv` (`q36_metal.cpp:924`) on `ffn_gate_inp.weight`. Branch inside
   the helper: `n_in == 2048` and an lpr8 pipeline exists for the type → the decode
   `k_gemv_lpr8` with `zero_ids` and `grid[1] = nt` (dense reuse: `expert_bytes = 0`, every
   `ids[sel] = 0`); otherwise `k_gemv_c` (tokens walked inside the threadgroup, `tpb` grouping).
2. **Routing** — `k_route_chunk` (`metal/kernels/q36.metal:1015`): one dispatch, one thread per
   token, serial softmax → top-K (stable tie-break: value desc, index asc) → weight renorm.
   Writes `ids_c[t*K+k]`, `wts_c[t*K+k]`.
3. **Entry tables** — `k_tables` (`q36.metal:1145`), one dispatch when the down product goes the
   grouped route (`!dn_lpr8`): zero → count (threadgroup atomics) → exclusive offsets → placement;
   writes `cnt_off`, `srt_in_gu` (placed row → token), `srt_in_d` (placed row → entry), `pos`
   (entry → placed row). The rank order inside an expert is atomic-driven on Metal; the numbers do
   not depend on it.
4. **Gate/up** — `gu_lpr8` (`q36_metal.cpp:1387`) = `wg.shape[0] == 2048 && lpr8 pipeline exists`:
   `k_gather_t` copies each entry's token row (`entry i = t*K + k`) into `hg_c`, then
   `push_c_lpr8` (`q36_metal.cpp:1065`) runs `k_gemv_lpr8` over the n_ent entries —
   `ids[entry]` picks the expert, each (output row, lane) dots one QK-elem weight block against
   one QK-float x span (`deq_dot_block`, `metal/kernels/quant.metal:616`; scale applied after the
   unit dot), then the 8-lane `simd_shuffle_xor` butterfly (4/2/1). Outputs are entry-ordered.
   The non-lpr8 route instead runs `push_c_expc` (`q36_metal.cpp:1033`) over the placed rows —
   per expert, entries walked serially, 32-lane strided units + `simd_sum`. The two orders differ
   by ~1 ulp at n_in 2048 (the engine's documented 5e-7-class diff; round 9's G8 cut).
5. **Swiglu** — `k_swiglu` element-wise over `n_ent * FF` → `eh_c` (entry-ordered when gu_lpr8).
6. **Down** — `dn_lpr8 = gu_lpr8 && wd.shape[0] == 2048`; at the real FF = 640 this is false, so
   the down runs `push_c_expc` reading `eh_c` through `srt_in_d` (placed row → eh row) → `ey_c`
   (placed rows, width N).
7. **Shared expert** — `push_c_dense` on `ffn_gate_shexp` / `ffn_up_shexp` (n_in 2048 → lpr8
   branch when the MMA knob is off), swiglu over `nt * FS`, `push_c_dense` on `ffn_down_shexp`
   (n_in 640 → `k_gemv_c`), `push_c_gemv` on `ffn_gate_inp_shexp` → `sgate_c`.
8. **Combine** — `k_moe_sum_chunk` (`q36.metal:1120`):
   `x[t] += Σ_s wts[t,s] · ey[pos[t,s]] + sigm(sgate[t]) · sy[t]`.

Real-model geometry (`docs/QWEN36_METAL.md` §1): 256 routed + 1 shared experts, top-8, N = 2048,
FF = FS = 640, 41 layers (31 GDN + 10 QSA), H = 16 / HKV = 2 / D = 256.

## What the Metal harness already proves (the sim complements, not duplicates)

`metal/tests/q36_chunk_parity.cpp` (M2-run, 38/38 bit-identical) already covers, at its small test
geometry plus the n_in = 2048 moe2048 block (`N2 = 2048` at line 1559 — "the lpr8 kernel's
hardwired input width (the real n_embd)"):

| Metal stages | What they prove |
|---|---|
| `route ids` / `route wts`, `tables cnt/off/place`, `chain place/experts/combine-in` | routing, the k_tables chain, the grouped-expert chain vs the decode kernels |
| `expert gemv`, `lpr8 grid[1]=T` | `k_expc` and the dense reuse of `k_gemv_lpr8` at grid[1] = nt |
| `moe2048 eh/ey/x/iso` | the real production gu_lpr8 chain end to end, bit-identical |
| `moe combine` | the combine kernel in isolation |

Not proven anywhere yet, and the sim's reason to exist: (a) the donor path **at the expert
shapes** — `dense_mm_parity.cpp` covers the donor arithmetic at dense shapes with a **1e-5 rel
bound vs the fp16-operand reference** (`ok = r16 < 1e-5`) but never at a per-expert batched M;
(b) no host-side reference exists for diffing a batched-GEMM candidate; (c) no rows-per-expert
accounting anywhere.

## The sim

**File**: `metal/tests/moe_sim.cpp` (in-repo — see the placement note in requirements' Open
Questions; rationale: T10's PR edits the same file, and the macOS tests glob in
`metal/CMakeLists.txt` builds it automatically next to the harness it mirrors — the sim makes no
Metal calls, so the link is harmless and the owner gets a one-command run as a bonus).

**Build + run** (the header comment carries this line):

```sh
g++ -O2 -std=c++20 -I metal/src -I third_party/ggml \
    metal/src/ref_quant.cpp metal/tests/moe_sim.cpp -o moe_sim && ./moe_sim
```

(Verified during planning, 2026-10-21: `ref_quant.cpp` compiles and dequantizes on Linux with
exactly these includes.)

**Structure** — three sections, the sims' method plus the parity harness's conventions:

1. **Kernel transcriptions** — one call = one dispatch; grid-coordinate loops stand in for
   threadgroups; per-thread arrays for threadgroup memory; reductions transcribed exactly (the
   8-lane butterfly, the 32-lane `simd_sum` tree, the per-unit `scale * udot` dequant dot order).
   Sources: `q36.metal` (`k_route_chunk`, `k_tables`, `k_gather_t`, `k_expc`, `k_moe_sum_chunk`),
   `quant.metal` (`deq_dot` / `deq_dot_block`, the `fmt` table), `q36_metal.cpp`
   (`push_c_gemv` / `push_c_lpr8` / `push_c_expc` / `push_c_gemm` dispatch shapes).
2. **Stage runner + checks** — same conventions as `q36_chunk_parity.cpp`: `check` (bit compare,
   NaN-tracked, both-NaN counts as equal), `check_rel`, scattered/pos-aware variants for the
   placed rows, one-line per-stage verdicts, an all-OK summary, non-zero exit on any failure.
3. **The histogram report** (below).

**Geometries** — both, each stage says which it runs:

- small (fast structural, the parity test's): N = 256, FF = 96, FS = 64, NEXP = 16, K = 4,
  T ∈ {8, 32, 64};
- real (donor shapes + histograms): N = 2048, FF = FS = 640, NEXP = 256, K = 8, T up to 2048
  (n_ent up to 16,384).

Weight types: the lpr8 types (Q4_K, Q5_K, Q6_K, IQ2_XS) for the lpr8/donor stages; IQ3_XXS as the
grouped-only type (the parity test's down type). `ref::random_blocks` generates valid synthetic
weights; `sanitize()` the odd bytes (clear exponent bits) as the parity test does so the NaN
tracking stays meaningful.

## The stage list

| # | stage | contract | compared against |
|---|---|---|---|
| 1 | route | **bit** | `k_route_chunk` transcription vs an independent naive softmax+top-K reference in the same serial order |
| 2 | tables | **bit** | `k_tables` transcription vs naive count/offset/place; plus rank-order invariance (two legal placement orders → identical outputs after the combine) |
| 3 | gather | **bit** | `k_gather_t` transcription (exact copies) |
| 4 | gemv chunk | **bit** | `k_gemv_c` branch transcription vs a same-order naive reference |
| 5 | gemv 2048 | **envelope, measured** | `push_c_gemv`'s lpr8 branch (zero_ids, grid[1] = nt) vs the `k_gemv_c` form at the same shape, and both vs the exact-float reference; plus the branch-selection table (which arm each chain matrix takes) |
| 6 | experts | **envelope, measured** | `push_c_lpr8` vs `push_c_expc` over the same replayed routing (both also vs the exact-float reference) — the documented order difference, quantified |
| 7 | donor gate/up | **two** | vs the fp16-operand reference ≤ 1e-5 (`dense_mm_parity` precedent); vs the exact-GEMV reference ≤ the measured envelope (printed; ~1e-3 class expected, labeled expectation) |
| 8 | donor down | **two** | same at n_in 640 → N 2048, vs the `k_expc` transcription. The lpr8-at-640 form is NOT transcribed — production never runs it (`dn_lpr8` false at FF = 640) |
| 9 | chain | **envelope, measured** | the full transcribed chain (GEMV arms) vs an independent float reference; then the donor-swapped re-run → the eh/ey/x envelopes (T10's dry-run numbers) |
| 10 | histogram | report | the routing replay accounting (below) |

Bit is the contract wherever both sides share the accumulation order (stages 1–4). Stages 5–9 are
envelope stages by design — fp16 rounding (donor) or documented order differences (lpr8 vs expc) —
the sim MEASURES the envelope and prints it; T10's acceptance adopts the recorded numbers.

## The candidate slot (T10's plug-in)

The expert-product stages (6–9) take their expert-product arms through one typedef and registry:

```cpp
using ExpertArm = void (*)(const Tensor& w, const float* x, int x_stride, const int* ids,
                           const int* srt_in, const int* pos, int n_ent, float* y);
// arms: k_expc transcription, k_gemv_lpr8 transcription, donor transcription, ... T10 adds one
```

T10's batched-GEMM candidate = one transcription function + one registration line; every stage
re-runs and the envelope table gains a column. No new infrastructure. Host-side pass bar for the
candidate (mirrors what its Metal stages will run): within the recorded donor envelope class of
the exact-GEMV reference, or bit-identical if it reuses the lpr8 order per expert.

## The rows-per-expert histogram (dry-run)

- **Replay**: `k_route_chunk`'s exact serial per-token order over synthetic router logits
  (T × 256 floats) — production routing semantics including tie-breaks, no model needed.
- **Grid**: T ∈ {128, 512, 1024, 2048} × distributions {uniform, skewed (a fixed favored subset of
  experts, Zipf-ish), peaked (dominant experts + small noise)} × ≥3 seeds; per-seed tables plus a
  min/max-across-seeds summary line.
- **Metrics per cell**: entries (T·K), distinct experts hit, rows/expert min/median/mean/p90/max,
  experts with 0 and ≤2 rows (the GEMV-degenerate tail), the entry share above thresholds
  {4, 8, 16, 32, 64}, and the implied per-chunk GEMV/GEMM dispatch split at each threshold (the
  mechanism dry-run for T10's hybrid arithmetic).
- **Status**: dry-run evidence only. The authoritative on-Metal histogram comes from the engine
  side (T13's instrumentation lineage — the `STRATA_Q36M_DISPATCH_LOG` counter landed with T9-r1;
  the on-Metal rows-per-expert tally is T10's own measurement). The sim's tables bound what to
  expect and start the threshold discussion host-side.

## Verification split

Sandbox only, no Metal toolchain:

- `g++ -O2` build + run of the sim (the line above) — all stages green at their contracts;
- the root non-Metal build is untouched (the sim lives under `metal/`, which the Linux root build
  never compiles). Per T9-r1's recorded lesson this sandbox has no cmake — the substitute, if any
  shared header were touched (none is planned), is
  `g++ -fsyntax-only -std=c++20 -I metal/src -I metal/include -I include -I third_party/ggml`.

Nothing here needs the M2; the PR (queued behind T9-r1's per the one-change-per-PR convention) is
the ticket's end.

## Known gotchas

- **The three index maps** (`srt_in_gu` = placed→token, `srt_in_d` = placed→entry, `pos` =
  entry→placed) point in different directions; transcribe them from `k_tables`, not from prose.
  The `moe2048 ey` stage (`q36_chunk_parity.cpp:1742`) is the worked example of reading them.
- **`k_gemv_lpr8` is n_in==2048-specific** (hardwired `sh_x[2048]`; 8 lanes × one QK block). The
  sim transcribes it only at n_in = 2048; `k_gemv_c` covers every other width.
- **Dense reuse of `k_gemv_lpr8`** passes `zero_ids` and `expert_bytes = 0` — the dense arm must
  not index experts.
- **Placement rank order** is atomic-driven on Metal; the sim replays deterministic orders and
  checks output invariance instead of matching an order.
- **The donor is fp16 by design** — no bit-identity contract vs the exact GEMV; the 1e-5 bound
  applies only to the fp16-operand reference.
- **Keep the shared expert in the chain transcription** — the combine's `sigm(sgate)·sy` term
  needs it; a chain stage without it cannot validate the combine.
- **Lpr8 pipelines exist only for Q4_K/Q5_K/Q6_K/IQ2_XS** (`q36_metal.cpp:355-358`) — the
  branch-selection table must reflect the type map, not assume every type takes the lpr8 branch.

## Out of scope

The batched GEMM itself (T10); any Metal kernel, engine, or `q36_chunk_parity.cpp` change; M2
sessions and benchmark publication; the CUDA/HIP engine; CI wiring; the real-logit replay hook.

## Notes for the next agent (learnings)

- `metal/src/ref_quant.h` / `ref_quant.cpp` is pure C++, compiles on Linux with
  `-I metal/src -I third_party/ggml` (verified in planning): `dequant`, `random_blocks`,
  `f32_to_f16`/`f16_to_f32` — the sims' shared reference library; use it instead of re-rolling
  dequant.
- `moe2048`'s `N2 = 2048` comment (`q36_chunk_parity.cpp:1559`) confirms 2048 is the real n_embd
  and the lpr8 kernel's hardwired width.
- Real geometry for shape realism: 256 routed + 1 shared, top-8, FF = FS = 640, N = 2048
  (`docs/QWEN36_METAL.md` §1).
- The macOS tests glob builds every `metal/tests/*.cpp` as an executable linking `mtl_rt` (which
  carries `ref_quant.cpp`) — a pure-C++ sim there needs no Metal calls and builds on both OSes.
- `dense_mm_parity`'s donor contract is 1e-5 rel vs the fp16-operand reference — mirror it; the
  exact-float comparison is the separate envelope arm.
- T9-r1's recorded sandbox reality applies unchanged: no cmake/pip here; the sims are standalone
  g++ programs; repo-side C++ type-checks with the `-fsyntax-only` include set above.

## Implementation notes (from the implementation pass, 2026-10-21)

- **Result**: `metal/tests/moe_sim.cpp` (1,375 lines, commit `8f330ece` on
  `feature/000689-host-sim-parity-for-the`); `g++ -O2 -Wall -Wextra` clean; run: **all stages OK
  (55 checks)**, exit 0, 40 s in the sandbox. Full output: `moe_sim_run_2026-10-21.txt` here.
- **Measured envelopes (the records T10's Metal stages re-measure)**: routing/tables/gather/
  gemv-chunk bit-identical; the plain order vs the double reference 1.0-1.2e-7; lpr8-vs-plain at
  n_in 2048: 9.1e-8 (dense, T=16) / 1.35-1.53e-7 (routed, T=32, all three K-quants) - the
  documented ~1 ulp class, quantified. Donor vs the fp16-operand reference: 3.5-9.2e-7 (bound
  1e-5); vs exact: 2.3-4.1e-4, flat across M in {1..64} (fp16 rounding is per-product,
  M-independent). The end-to-end donor swap on the production chain (T=32, N=2048, FF=640):
  eh 3.26e-4, ey 1.35e-4, x 1.38e-6 (the routed part is a small share of x). Chain vs the double
  reference: 1.2e-9 / 6.8e-9.
- **Discovery - the block-alignment constraint**: 256-block formats (Q4_K/Q5_K/Q6_K/IQ2_XS) need
  n_in % 256 == 0 (dense_mm_parity's `if (n_in % 256 && block_elems == 256) continue` guard is the
  same fact). At the docs' FF = 640 the DOWN product can only be a 32-block type (Q8_0 tested:
  20 blocks, green); the sim brackets a Q4_K down at n_in 512. Gate/up (n_in 2048) take every type.
  The real GGUF's FF and per-tensor types are T10's model-level fact; the sim's shapes bracket it.
- **IQ2_XS**: layout-only in fmt_of (QK 256 / BB 74); the donor arm + the double refs read its
  values through ref::dequant (which supports it), so the donor-vs-exact envelope exists for the
  real model's likely expert format; the lpr8/expc dot arms are NOT transcribed for it (the table
  constant is big and Metal's moe2048 stages already prove that path bit-identically on the M2).
- **The sim caught three of my own transcription bugs before any Metal run** - the proof the
  approach works: (1) the donor up-product computed with the gate weights (a copied ctx's W never
  switched); (2) the shared-down arm reading sh before the shared swiglu filled it (production
  order: gate, up, swiglu, down); (3) placed-vs-entry layout confusions in three comparisons
  (every expc/donor product is placed-ordered, every lpr8 product entry-ordered - map via pos).
  Exactly the class of structural error the M2's parity stage would have caught one round trip
  later.
- **Histogram dry-run reading** (uniform/skewed/peaked, T in {128, 512, 1024, 2048}, K=8, 256
  experts): uniform T=128 has 57 experts at <=2 rows and none >=16 (the GEMV regime); by T=2048
  the uniform case concentrates (the threshold table in the output); the peaked case (8 dominant
  experts) is GEMM-shaped at every size; the hybrid dispatch model (3 per expert per product above
  theta) explodes with G - the dispatch count is not T10's lever, the dequant/weight-read
  amortization is (the rows distribution shows the amortization potential). Numbers in the output
  file; the summary goes to docs/QWEN36_METAL.md.
- **Runtime**: 40 s for the full suite in the sandbox (the M-ladder dominates). The M list
  {1,2,4,8,16,32,64} and T=32 for the 2048 chain keep it there; the histogram replay is trivial.
