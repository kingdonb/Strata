# Design: Cascade-3 Lossless Suffix/N-gram Speculative Drafting

## Concept and prior art

Upstream v0.2.38's strata-glimmer (commit `eee6b1596`, `engine/src/glimmer/glimmer_suffix.hpp`)
demonstrated a CPU-side dual-table suffix drafter: index the prompt's 4-grams (Table A) and the
generated output's 4-grams plus a 3-gram fallback (Table B/B3); at each step find the longest
history match for the recent context and propose the continuation that followed it. We port the
*concept only* — the Cascade-3 implementation is written fresh in this tree (cleanroom: zero
ggml/llama.cpp code, zero copied glimmer code), following this repo's pure-header + standalone-test
pattern (`c3_prefix_cache.hpp` / `c3_host_snap_cache.hpp`).

## Why this is lossless by construction

The round never invents tokens. The verify pass computes the model's own logits at every position
it feeds; every emitted token is the model's pick at that position — the on-card argmax for
greedy, or the seeded sample for temperature > 0. The draft tokens only decide **where the round
stops**:

- accepted draft position j means pick(M[j-1]) == d[j], i.e. the model itself proposed exactly
  what the drafter proposed — eager decode emits the same token there;
- the first mismatch emits the model's pick (the same token eager emits at that position);
- a full accept additionally emits pick(M[L]) — again the model's own next pick.

Eager decode consumes one RNG draw per emitted token (sampled) and none (greedy); the round
consumes picks lazily in emission order (one draw per walked pick), so the splitmix64 draw stream
advances identically. Therefore, *given per-position logits parity between the verify chunk and
per-token decode*, the streams are bitwise identical. That given is exactly what the shipped
`--prefill-parity` gate already underwrites for this engine (chunk road vs token road: first
argmax, hidden, Mamba-2 states, an 8-token greedy continuation), and `--suffix-parity` re-proves
it end-to-end on every generation position. The verify pass reuses the prefill chunk's trunk body
verbatim, so it inherits whatever parity the chunk road has; the per-position lm_head runs as the
decode-shaped M=1 GEMV so the head's numerics match decode exactly.

## Architecture

```
c3_suffix_drafter.hpp        pure drafter: history + Table A/B/B3, reset/commit/propose/stats
c3_suffix_drafter_test.cpp   standalone CTest (no GPU, no model)
gpu/c3_gpu_engine.cu         verify_chunk(): chunked trunk pass + per-position lm_head tail
c3_gpu_bridge.cu/.hpp        c3_gpu_bridge_verify_chunk()
c3_main.cpp                  GpuEngine::step() spec round; C3StepFn -> vector; --suffix-draft/-k,
                             STRATA_C3_SUFFIX_DRAFT/_K; --suffix-parity N; usage()/INFO
serve/c3_serve_proto.hpp     C3StepFn vector contract; run_gen multi-token emit loop
serve/c3_serve_proto_test.cpp updated callback
```

### The drafter (R1)

One `C3SuffixDrafter` per request, owned by `GpuEngine`, reset with the prompt at the first
`step()` call. History = `std::vector<int32_t>` (prompt + committed generated tokens, <= 131k +
max_new ints). Tables map a packed 64-bit key (SplitMix64-mixed 4- or 3-token window) to at most
16 history positions, most-recent-first; a candidate occurrence is verified token-by-token against
the live history before it may propose. `propose` takes the history tail (the last
min-match tokens ending at the last committed token), tries Table B, then A (4-gram), then B3
(3-gram), and returns the longest verified continuation, capped at K (`--suffix-k`, default 8).
Stats: proposals, rounds, full_accepts, drafted, accepted, restores.

### The verify chunk (R2)

`verify_chunk(slot, tokens[L+1], out_argmax[L+1], rows_out|null, stream)` inside
`C3GpuEngine`: the same trunk loop `prefill_chunk` runs (batched dense GEMMs, expert-grouped MoE,
per-token Mamba-2/attention recurrences), then for each position j the existing decode lm_head
GEMV + (greedy) the existing argmax kernel, or (sampled) a D2H copy of the full row into a
preallocated pinned Kmax+1 x 131,072-float staging buffer (4.5 MiB). Rows staged always; argmaxes
always. Bridge wrapper mirrors `c3_gpu_bridge_prefill_chunk`. Verify cap: min(K+1,
`prefill_chunk_max()`), always <= 9.

### The speculative round (R3)

Invariant at round start (same as eager's step boundary): slot mixer state is after all committed
tokens **except the last emitted one**; `kv_pos` points before it. Round:

1. `prop = drafter.propose(history)`; empty or guards tripped (KV headroom < L+1, disabled) ->
   plain decode path (greedy `decode_tok_` / sampled `sample_next_`), emit 1 token.
2. Snapshot S0: `c3_gpu_bridge_save_slot_states` into a scratch device pair (one pair per slot,
   ~48 MiB total: 46 MiB SSM + 1.7 MiB conv, allocated once when enabled); remember kv0.
3. `verify_chunk([c, d1..dL])` -> argmaxes (greedy) or staged rows (sampled).
4. Walk: j = 1..L: pick_j = pick(M[j-1]) (greedy: the argmax; sampled: host
   `c3_gpu_sample_token_u` on the staged row with a lazy `c3_gpu_draw01` draw). If
   pick_j == d[j] and pick_j is not an EOS id -> emit d[j], continue. Else emit pick_j
   (correction) or stop at the EOS pick; then roll back: `restore_slot_states(S0)` +
   `set_kv_pos(kv0)`, re-feed d[1..j-1] via a small no-logits chunk, leaving the state after
   d[j-1] (the correction/EOS stays unfed, exactly like eager).
5. Full accept: also emit pick(M[L]); state stays at the chunk's end (after d[L]).
6. `drafter.commit(emitted)`; append all emitted to `live_tokens_[slot]`; return the vector.

Rollback cost on a mismatch: one ~48 MiB D2D restore (tens of microseconds) + a small re-feed
chunk — vs eager's per-token decode for the same positions. The KV planes past the rewind point
are simply overwritten later (the checkpoint-restore path already relies on this). Elastic-KV tier
growth mid-round persists after a rewind (harmless capacity slack until the next reset).

### Session contract (R7)

`C3StepFn` becomes `(req, generated, std::vector<int>& next_ids, err) -> bool`; `run_gen` emits
each returned token in order, applying the existing EOS / max_new / stop checks per token, so
`made`/DONE accounting, streaming and cancellation keep their exact semantics (a mid-round cancel
drops the rest of the burst; the emitted prefix stays a prefix of the eager stream). CPU engine
and the proto test's callback return 1-token vectors.

### Parity mode (R6) and CLI (R5)

`--suffix-parity N` copies `--graphs-parity`'s harness (same-weights roads, token-stream
comparison + printed stats), but both roads run in one engine (the spec toggle is a `GpuEngine`
member, flip-able per road; the drafter resets per road). Four roads: greedy off/on, sampled
off/on (fixed seed). Default prompt: a deterministic 256-token structure (a 64-token block
repeated 3x + a 12-token trigger of the block) — exercises accepted rounds *and* rollback rounds
regardless of what the model does. Pins bf16 KV like `--prefill-parity`. `--suffix-draft` /
`--suffix-k` mirror the env vars (env wins, the graphs pattern); the INFO line gains
`suffix_draft=off|on(k=8)`.

## Key decisions

- **Always-emit-the-model's-pick walk** (vs classic rejection sampling): the drafter is
  deterministic (degenerate proposal distribution), so Leviathan-style accept/reject gains
  nothing; comparing the model's pick to the draft keeps greedy AND sampled seed-replay identical
  to eager with one draw per emitted token. This is the core insight of the design.
- **Reuse prefill_chunk's trunk body for verify** (vs new fused kernels): inherits the shipped
  chunk-vs-decode parity; far smaller diff; the chunk road is already expert-grouped and
  launch-efficient.
- **Decode-shaped per-row lm_head GEMV** (vs a K-row GEMM): the head's numerics match eager
  exactly, removing one drift source; the trunk GEMMs remain the only batched-vs-eager difference,
  and those are the prefill-parity-covered ones.
- **Snapshot + re-feed rollback** (vs per-token mid-chunk snapshots): the chunk runs as one GPU
  submission, so mid-chunk snapshots would require splitting it; re-feeding <= K-1 accepted
  tokens as a small chunk is simpler and rare.
- **Host-side sampled picks on staged rows** (v1): always the exact sampler, trivially
  stream-aligned; the on-card per-row sampler is a fast-follow if sampled throughput demands it.
- **Auto-disable guard**: 3 consecutive zero-accept rounds disable the drafter for the request
  (a pathological workload degrades to at most a few wasted verify passes, never unbounded).

## Risks and mitigations

- **Trunk numeric drift (chunk GEMM vs decode GEMV) flipping an argmax** — the one real risk.
  Mitigations: `--suffix-parity` reports the first diverging position/round; `--parity-detail`
  style layer dumps localize the layer (the #153 sm_89 conv-state work is the precedent); the
  verify chunk rides the prefill-parity-validated road rather than new kernels. If drift proves
  real on some prompt family, the follow-up is a kernel-level fix, not a spec relaxation — the
  gate stays "0 mismatches".
- **Sampled host-pick overhead** eats the sampled speedup at high context (v1 scope note; lazy
  draws bound it to picked positions; card-sampler fast-follow listed in tasks).
- **Latency shape**: multi-token rounds emit in bursts of up to K+1 `T` lines; interactive
  time-to-first-token is unchanged (rounds start after the prefill tail); noted behavior, not a
  defect.
- **VRAM**: +~48 MiB scratch per slot + 4.5 MiB pinned staging when enabled; reported in the
  startup line. Elastic tier growth persists after a rewind (slack until reset).

## Codebase notes / learnings (for future agents)

- Integration seam: `C3ServeSession::run_gen` (serve/c3_serve_proto.hpp) drives `C3StepFn` once
  per token; `GpuEngine::step` (c3_main.cpp ~L2429) is the GPU implementation; `decode_tok_` /
  `prefill_chunk_` (~L3931/3957) are the wrappers. The prefill call's sampled tail
  (`prefill_chunk_sample`) already fuses first-token sampling into the chunk — the verify pass
  generalizes that tail to L+1 rows.
- State rollback primitives already exist and are proven: `c3_gpu_bridge_save_slot_states` /
  `restore_slot_states` (device pair, ~48 MiB) + `c3_gpu_bridge_set_kv_pos`; the prefix ring and
  host snapshot cache use exactly these.
- Parity harness template: `run_graphs_parity_gpu` (c3_main.cpp ~L4326) — one weights source,
  multiple roads, bitwise stream comparison, PASS gate printed; `greedy_prompt_snapshot` runs a
  prompt + continuation and returns streams/states.
- Env-flag pattern: `c3_graphs_env_enabled(std::getenv("STRATA_C3_CUDA_GRAPHS"))` parsed at engine
  init; the graphs-parity mode flips it via `c3_set_graphs_env`. Constants: vocab 131,072
  (`kC3GpuVocab`), serve prefill chunk 512 (`kC3ServePrefillChunk`), eos ids {2, 11} in
  `C3Config`, Mamba-2 per-slot floats in `C3Mamba2Dims`.
- The `--prefill-parity` / `--graphs-parity` modes pin bf16 KV by rejecting q8/fp8 in parse_args —
  copy that guard for `--suffix-parity`.
- Fork validation recipe (from the project guidelines): standalone
  `cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja` + ctest; Docker
  `nvidia/cuda:13.0.2-devel-ubuntu24.04` compile (sm_89 local parity, sm_120 release check); live
  GPU runs execute on the host via the `.scratch/cudalibs/` LD_LIBRARY_PATH trick (no
  `docker run --gpus` under rootless Docker). Skip `tools/check --only py-tests` for C++/CUDA-only
  changes; always `python3 tools/check_no_ggml.py --sources`.
- The live pack: `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, 19.51 GiB `.c3q`
  (docs/CASCADE3.md); download under `.scratch/` if not present.
