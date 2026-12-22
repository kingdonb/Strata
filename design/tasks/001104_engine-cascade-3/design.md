# Design: Cascade-3 Lossless Suffix/N-gram Speculative Drafting

## Concept and prior art

Upstream v0.2.38's strata-glimmer (commit `eee6b1596`, `engine/src/glimmer/glimmer_suffix.hpp`)
demonstrated a CPU-side dual-table suffix drafter: index the prompt's 4-grams (Table A) and the
generated output's 4-grams plus a 3-gram fallback (Table B/B3); at each step find the longest
history match for the recent context and propose the continuation that followed it. We port the
*concept only* — the Cascade-3 implementation is written fresh in this tree (cleanroom: zero
ggml/llama.cpp code, zero copied glimmer code), following this repo's pure-header + standalone-test
pattern (`c3_prefix_cache.hpp` / `c3_host_snap_cache.hpp`).

## Why the emitted stream *should* match eager (and where it can miss)

The round never invents tokens. The verify pass computes the model's own logits at every position
it feeds; every emitted token is the model's pick at that position. The draft tokens only decide
**where the round stops**:

- accepted draft position j means pick(M[j-1]) == d[j], i.e. the model itself proposed exactly
  what the drafter proposed — eager decode emits the same token there;
- the first mismatch emits the model's pick (the same token eager emits at that position);
- a full accept additionally emits pick(M[L]) — again the model's own next pick.

Eager decode consumes one RNG draw per emitted token (sampled) and none (greedy); the greedy
round consumes no draws, so the splitmix64 draw stream advances identically. Therefore, *given
per-position logits parity between the verify chunk and per-token decode*, the greedy streams are
bitwise identical. **The live run showed that given is not always true on real prompts**: the
verify pass's argmax comes from the chunk trunk (batched GEMM, inside the standing cuBLAS
tolerance) while eager decode's comes from `decode_step` (per-token GEMV); when the two paths'
argmaxes disagree at a position the round emits the chunk's pick and the streams diverge from
that token on. On six real chat prompts through the server (temperature 0), the drafted stream
matched the plain decode on 4 of 6 (both code, both JSON); 2 prose answers diverged (the very
first token; char 45). `--suffix-parity`'s structured repeated-block prompt still passes
(0 mismatches) because copy-workloads give the two paths high-margin argmaxes. So the shipped
claim is measured — 4 of 6 — never "lossless by construction". A bit-exact batched verify
(strided-batched GEMV semantics, or device-driven MoE routing) is the proposed follow-up ticket.

**Sampled requests decode plain (the live run's finding).** The chunk trunk's batched GEMMs and
the plain decode's per-token GEMVs sit inside the standing cuBLAS tolerance - an argmax survives
it, a seeded sample does not (the first live build's sampled pair diverged at position 8 for
exactly this reason). A seeded sampled request cannot replay its plain twin across different
trunk numerics, so the round road engages for greedy requests only; the sampled parity pair runs
as a regression guard (both roads plain, zero drift). A distribution-exact rejection-sampler
road is possible as a fast-follow but would still not be seed-replay identical.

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

`--suffix-parity N` copies `--graphs-parity`'s harness (same-weights roads, a printed verdict),
but the GATE is the token stream: a structured prompt (a 64-token block repeated to fill N minus
a 12-token trigger - no tokenizer needed; `--parity-tokens-file` accepted) plus a 128-token
continuation decodes twice (spec off / spec on) greedy — PASS only when the streams are identical
(the first diverging position printed on a miss) — and a second, sampled pair runs as a
regression guard (the drafter rests for sampled by design; both roads plain, so the streams must
match trivially). Each pair's continuation tok/s and the drafter's round stats print beside the
verdict; the final hidden/conv/ssm/logits deltas print as informational (the chunk-vs-decode
drift `--prefill-parity` tolerates, never part of this gate). The roads run past an EOS pick to
the full horizon (a tool choice; serving stops at EOS). Pins bf16 KV like `--prefill-parity`.
`--suffix-draft` / `--suffix-k` mirror the env vars (env wins, the graphs pattern); the INFO line
gains `suffix_draft=on(k=8)|off`, and the DONE's stderr gains a `[c3] suffix:` stats line.

## Implementation Notes (from the build + the live run)

- **Live gate result (RTX 4000 SFF Ada, sm_89, pack kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata, 19.51 GiB, `--suffix-parity 204 --ctx 32768`)**: greedy pair token stream MATCH over the full 128-token horizon - 29 rounds, 87/97 drafts accepted (89.7%), 27 full accepts, 2 clean rollbacks; continuation tok/s plain 35.33 vs drafted 47.63 (**1.35x**; a second run measured 35.86 vs 53.32, 1.49x - run-to-run variance, both runs' streams matched). Sampled guard pair: MATCH with zero state drift. `check_no_ggml.py --sources` 0 problems; sm_89 and sm_120 Docker compiles clean with `-Wall -Wextra`.
- **Design change forced by the live run - the round road is greedy-only.** The first build ran sampled rounds with host picks off the verify chunk's staged rows: the sampled pair diverged at position 8. Root cause: the chunk trunk's batched GEMMs produce per-position logits that differ from the plain decode's per-token GEMVs (the standing cuBLAS tolerance prefill-parity blesses), and an ARGMAX survives that drift but a SEEDED SAMPLE does not - a sampled pick flips as soon as the rows differ. Seed-replay sampled parity is impossible across different trunk numerics; a rejection-sampler road could be distribution-exact but never seed-replay identical. So sampled requests decode plain (the sampled parity pair stays as a regression guard and must match), and the staged-rows path in verify_chunk remains as the documented fast-follow hook.
- **The snapshots are informational, not the gate.** The spec road's end state carries chunk-trunk drift vs the plain road's (max_abs up to ~200 on the ssm pool over 128 tokens) - the same class of drift `--prefill-parity` tolerates for the argmax. The stream match IS the losslessness property.
- **Round economics (measured, this card, 32K ctx, small kv_pos):** the verify chunk costs about 2 plain decode steps at 9 rows once the expert pool is warm (the routed experts' reads do NOT amortize below the per-token cost - a chunk streams the same total expert bytes as K decode steps; the savings are the launch/sync amortization: 44 MoE routing syncs per pass serve K+1 tokens). A full-accept round (9 tokens for ~2 step-times) is worth ~2.2x; the breakeven accept rate is roughly 45-50%; the streak guard (3 zero-accept rounds -> the drafter rests for the request) bounds the pathological case. Cold-pool early rounds are expensive (the first runs' 2-round case measured slower); warm pools with high accept rates measured 1.35-1.49x end to end.
- **Parity-horizon gotcha:** a round's burst overshoots a fixed token horizon (the plain road lands exactly on it, the drafted road overshoots by up to K) - the parity runner truncates both streams to the horizon before comparing. Same shape would apply to any test that counts tokens.
- **Header gotcha:** most of gpu/c3_gpu_engine.hpp below L423 is inside `#if defined(__CUDACC__)` - constants the C++ side (c3_main.cpp) reads must live ABOVE that guard (kC3SuffixVerifyMax sits beside kC3GpuVocab at the top).
- **Bridge arg order:** c3_gpu_bridge_prefill_chunk is `(engine, slot, tokens, n, out_last_token, stream, need_logits)` - stream BEFORE need_logits.
- The prefill branch of GpuEngine::step duplicates `live_tokens_[slot] = req.prompt` twice (pre-existing); the drafter reset hooks onto the second one (the one followed by `int tok = 0;`).
- The user-facing docs got the flag/gate/numbers: docs/CASCADE3.md gains the suffix-draft section.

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

## Reviewer-driven findings (server-path parity run, 2026-12-22)

- **Validation instrument: the real serving path.** Raw-text prompts (no chat template)
  degenerate into endless repetition, and the in-process `--suffix-parity` sequential engine
  loads are an unsound instrument (a plain-vs-plain sampled pair diverged at moving positions
  across reruns while fresh-process serve streams are bit-stable). All parity evidence comes
  from the Python server (`terminal/serve/server.py`) rendering the chat template, six prompts
  sent twice (drafter off/on) over `/v1/chat/completions` at temperature 0.
- **The result: 4 of 6 identical, 2 prose diverged.** `prose_harbour` differs at char 0 (the
  first answer token is the chunk trunk's argmax where `decode_step`'s differs), `prose_apology`
  at char 45. The four matches include both JSON and both code prompts. Mechanism: the verify
  chunk's batched-GEMM trunk argmax drifts from the decode path's per-token GEMV argmax; once
  one argmax flips the streams diverge permanently. This kills any by-construction losslessness
  claim; the PR and docs say "identical on 4 of 6 prompts".
- **Burst cut / EOS edge is sound.** A `max_tokens` cut inside a verified burst leaves
  fed-but-unseen tokens in `live_tokens_` and the host-snapshot stash; that is correct because
  the stash's token list is exactly the tokens the engine fed (a later prompt can only hit it
  by containing those same tokens). Measured: turn1 `max_tokens 24` cut a 27-token burst (stash
  103 = 76 prompt + 27 fed), turn2 missed at lcp 72/91 and produced the same text off vs on.
  CPU test `test_overread_stash` pins the stash-length-equals-KV-position contract.
- **Merge learnings.** main's logits-dump PR (#164) restructured c3_main.cpp; conflicts were
  all additive (usage/flag docs/parse_args/mode-check) — keep both sides, add
  `a.suffix_parity > 0` to the logits-dump mode-conflict guard. main did not functionally
  change the serve paths (the diff is comment relocation), so parity results taken before the
  merge stand. Metal stays pinned to main's `int` step contract; adapt only at the wiring site.
- **Speed labelling.** The 1.35x/1.49x numbers come from a repeated-block prompt the model can
  copy, on the sandbox Ada; on the six real chat prompts the drafter was 0.92x-1.19x
  (identical-but-slower is real when accepts are rare). Published numbers remain chudmax's.
