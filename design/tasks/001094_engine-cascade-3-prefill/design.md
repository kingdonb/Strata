# Design: Prefill-Side Hybrid CPU-Miss MoE for Low-Count Cold Experts

## Current State (code facts)

- `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp` — header-only `C3CpuMoePool`: two-pass
  (up+squared-ReLU, then down) Q4G32 expert runner over an atomic 4-row chunk claim; barriers
  are monotonic `gen_`/`p1_done_`/`p2_done_` (PR #145). A job is `C3CpuExpertJob{expert, out}`
  and every job in one dispatch multiplies the **single shared** `x_` row.
- Decode wiring (PR #143, `decode_step_impl_` ~L2060–2191 of `c3_gpu_engine.cu`): per MoE
  block, ≤ top_k missed (token, k) slots become jobs against the piggybacked FP32 `h_x_norm_`
  row; `start_async` before the GPU enqueue, `wait()` at block end, then tiny pinned→`d_moe_obuf_`
  H2D copies per slot before `c3_gpu_launch_moe_combine`. `miss_count_`/`kC3CpuMissPromoteThreshold=4`
  promotes a repeatedly-missed expert into VRAM on the 4th consecutive miss.
- Prefill (`prefill_chunk()`, ~L2313–2711): per MoE block — gate GEMM → sigmoid → route top-k
  → one ids D2H + `cudaStreamSynchronize` (the block's only sync) → host buckets (t, k) slots
  into groups (`group_start`/`group_count`, perm rows of `d_moe_obuf_chunk_`) → warm-fill admit
  quota → `res_groups` (run in VRAM) vs `cold_groups` (streamed through the 2-slot
  `d_prefill_scratch_[0..1]` ping-pong on `h2d_stream_` with `ev_copy_done_`/`ev_comp_done_`)
  → shared expert GEMM pair → `c3_gpu_launch_moe_combine_batch` over `d_moe_obuf_chunk_`.
- `h_expert_store_` is pinned host RAM holding the **full** expert table
  (`[total_experts_ * expert_bytes_]`, ~5.35 MiB/expert Q4G32), so any cold expert is always
  host-resident — the pool can run it with zero PCIe.

## Key Decisions

### D1 — Job = one (token, expert) pair; per-job x row (not multi-token jobs)

Extend `C3CpuExpertJob` with a defaulted `const float* x = nullptr` (null = the dispatch's
shared `x_`, exactly today's decode semantics). Pass 1 reads `jobs_[job].x ? jobs_[job].x : x_`.

- Chosen because it needs **zero barrier redesign**: `h_` scratch stays `[n_jobs][moe_inter]`,
  pass chunk totals stay `n_jobs × rows`, the (job, row) decomposition in
  `run_pass1_chunk`/`run_pass2_chunk` is unchanged — only the x pointer read changes. Decode's
  call site compiles unchanged (it never sets `x`).
- Rejected: true multi-token jobs (job = expert + contiguous token range). They need a
  row→(job, local row) prefix-sum map in both pass claimers to support variable counts, and
  save only duplicate *weight reads* (≤ T × 5.35 MiB → 5.35 MiB per expert, ≈0.2 ms of RAM
  bandwidth at count ≤ 3) — not worth touching barrier-adjacent code.
- One dispatch per MoE layer, up to `min(max_chunk × top_k, 128 × T)` jobs (exact worst-case
  bound: ≤ one group per expert gid, each light group ≤ T slots). The pool's `h_` scratch
  grows to ≤ 256 × 1856 floats ≈ 1.9 MB at the default T=2 and is reused across layers.

### D2 — FP32 x rows staged by a new tiny FP32 gather kernel

Decode kept CPU-run experts in the GPU rows' parity class by feeding them the same FP32
`d_x_norm_` the CUDA Q4G32 GEMV reads. Prefill does the same: gather the light slots' rows of
`d_x_norm_chunk_` (FP32) and D2H them once per layer.

- New kernel + launcher in `c3_gpu_engine.cu`: `c3_gpu_moe_gather_rows_f32_kernel` /
  `c3_gpu_launch_moe_gather_rows_f32(src, perm, dst, d_model, top_k, n_rows, stream)` — same
  perm convention as the existing BF16 `c3_gpu_launch_moe_gather_rows` (row = `perm[p] / top_k`).
- Host builds per layer: `light_perm[]` (the light slots' flat `t*top_k+k` ids in perm order,
  concatenated from the light groups' contiguous perm ranges) uploaded to a small device
  buffer, and `light_row[]` (each light slot's obuf perm row `p`, host-only, for the output
  copies).
- Rejected: staging BF16 gathered rows from `d_moe_xg_chunk_` (wrong parity class: the GPU
  path for count ≥ 2 groups uses BF16 x + cuBLAS GEMM, but count == 1 uses FP32 GEMV — and
  decode's precedent is FP32); and copying the whole `d_x_norm_chunk_` (512 × 2688 × 4 ≈ 6 MB
  per layer ≈ 144 MB/chunk of pointless PCIe).

### D3 — Event-based readiness, not a second stream sync

The pool's `start_async` is a host call, so the staged x rows must be on the host before it.
Record `ev_cpu_xn_` on `stream` right after the light-x D2H, enqueue **all** of the GPU work
first (resident hits, heavy ping-pong, shared expert), then `cudaEventSynchronize(ev_cpu_xn_)`
— which waits only for the tiny gather+D2H while the GPU keeps crunching the enqueued work —
then `start_async`. GPU never idles; the pool overlaps the whole resident+heavy+shared window.

- Rejected: a second `cudaStreamSynchronize(stream)` placed before the big enqueues (GPU idles
  ~0.3–0.5 ms/layer), and deferring `start_async` past all enqueues with a stream-level sync
  (kills the overlap entirely — the sync would wait for the heavy GEMMs too).

### D4 — Per-layer sequence inside the MOE block (when active)

1. (existing) gate GEMM, sigmoid, top-k, ids D2H, sync #1.
2. (existing) bucket groups; warm-fill admit; split `res_groups` / `cold_groups`.
3. (new) split `cold_groups` → `heavy_groups` / light list by `count <= T`.
4. (new) if any light: build `light_perm`/`light_row`, H2D `light_perm`, gather FP32 rows,
   D2H into `h_cpu_prefill_xn_`, record `ev_cpu_xn_`.
5. (existing, over `heavy_groups`) prefetch first ≤2 heavy experts on `h2d_stream_`.
6. (existing) resident-hits loop.
7. (existing) heavy ping-pong loop.
8. (existing) shared expert GEMM pair.
9. (new) `cudaEventSynchronize(ev_cpu_xn_)`; build jobs (x = staged row, expert = store base,
   out = `h_cpu_prefill_out_` row); `cpu_pool_.start_async`.
10. (new) `cpu_pool_.wait()`; per light slot H2D `h_cpu_prefill_out_[c] → d_moe_obuf_chunk_ +
    light_row[c] × d_model` on `stream`.
11. (existing) `c3_gpu_launch_moe_combine_batch` — reads every perm row, all written
    stream-ordered before it (GEMM rows + our H2D rows are disjoint).

The `run_expert_group` lambda is untouched; only the loop that feeds it changes (heavy groups
all have count ≥ 2, so cold groups always take the GEMM branch — the n_g == 1 GEMV branch
remains for single-token *resident* groups).

### D5 — Env knob and gating

`c3_parse_cpu_prefill_max_env(const char*)` → int, stored at init in `cpu_prefill_max_tokens_`:
unset/empty → `kC3CpuPrefillMaxTokensDefault = 2`; `0` → 0 (path fully dormant); 1–8 → value;
negative, > 8, or non-numeric → 2. The 8 clamp keeps the staging bound sane (T is meant to
catch 1–3 token experts; larger values just re-create the streaming problem on the CPU side).
The path additionally requires `cpu_miss_active_` (so `STRATA_CPU_EXPERTS=0`, BF16 experts,
or full-VRAM residency disable it too). Startup log (via a new `c3_gpu_bridge_cpu_prefill_max_tokens`
accessor) extends the existing cpu-miss line.

### D6 — Counters and parity class

Per light group: `++perf_.expert_misses; perf_.cpu_expert_runs += count;` (no `h2d_bytes`).
Heavy groups keep the existing per-group miss + h2d_bytes accounting. Light rows are FP32-x ×
Q4G32 GEMV (AVX2 `dot_x4`), routing weight applied by the combine — decode's established
class ("first 21 greedy tokens identical" was its live signal). The A/B acceptance compares
the parity harness's printed rows and greedy continuation between the two knob settings, not
bitwise equality; the existing prefill-vs-decode conv delta (tracked as a separate Wave-5
item) appears in both settings and is out of scope.

## Memory & Threads (active mode, T=2, 512-token chunks)

| Buffer | Size | Where |
| --- | --- | --- |
| `h_cpu_prefill_xn_` (staged x rows) | bound × 2688 × 4 ≈ 2.75 MB | pinned host |
| `h_cpu_prefill_out_` (pool outputs) | bound × 2688 × 4 ≈ 2.75 MB | pinned host |
| `d_moe_xg_cpu_` (gather dst) | bound × 2688 × 4 ≈ 2.75 MB | VRAM |
| `d_moe_light_perm_` | bound × 4 ≈ 1 KB | VRAM |
| `ev_cpu_xn_` + pool `h_` scratch ≤ 1.9 MB | — | event / host heap |

bound = `min(max_chunk × top_k, 128 × T)` = 256 rows at defaults. All allocated at init only
when `cpu_miss_active_ && T > 0`; freed in `destroy()`. One pool instance serves decode and
prefill (never concurrent: each path `wait()`s before returning).

## Risks

- **CPU pool throughput vs streaming.** A light slot costs ~20 Mflop of AVX2 GEMV vs ~1.0 ms
  of PCIe per streamed expert; with ~40–60 light experts/layer the pool work per layer is
  comparable to the streaming it replaces, and the win comes from freeing PCIe for the heavy
  misses plus overlap with resident compute. The single A/B smoke run (A4) plus the chudmax
  benchmark decide the sign; the threshold T is the tuning knob and defaults conservative (2).
- **Correctness hazards** are confined to staging/dispatch ordering; the barrier, chunk
  claiming, and output layout are unchanged, and the ping-pong loop is only re-fed with a
  shorter list.

## Files Touched

- `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp` — job `x` member + pass-1 read + comment.
- `engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp` — per-job x tests.
- `engine/src/cascade3/gpu/c3_gpu_engine.hpp` — default constant, env parser, members, getter.
- `engine/src/cascade3/gpu/c3_gpu_engine.cu` — init/destroy staging, gather kernel, the
  prefill MoE-block sequence (D4).
- `engine/src/cascade3/gpu/c3_cpu_miss_policy_test.cpp` — env parse tests.
- `engine/src/cascade3/c3_gpu_bridge.{hpp,cu}` + `engine/src/cascade3/c3_main.cpp` — accessor
  + startup log line.

No changes to `decode_step_impl_`'s logic, the LRU, the promote counters, or any kernel math.
