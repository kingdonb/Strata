# Requirements: Cascade-3 Lossless Suffix/N-gram Speculative Drafting

## Background

Cascade-3 decodes ~45.9 tok/s at 43K context on chudmax (`v0.2.37-mbp.rtx.2`) with plain
single-token decode. Upstream v0.2.38's strata-glimmer engine shows what a lossless
dual-table suffix/n-gram drafter is worth on exactly this model family's workload
(agent tool calls, JSON, code edits): 401-461 tok/s on structured/code edits vs 34-42
tok/s plain, on a RTX 5060 Ti 16 GB (concept reference: upstream commit `eee6b1596`).
The drafter needs zero extra draft weights and zero draft-model VRAM: it proposes draft
tokens from the conversation's own token history (repeats in prompts, JSON scaffolding,
repeated code lines), and the GPU verifies a whole draft block in one batched pass.

Cascade-3 already has every mechanical piece: a batched chunked trunk pass
(`prefill_chunk`, validated against per-token decode by the shipped `--prefill-parity`
gate), per-slot Mamba-2 state save/restore (`c3_gpu_bridge_save_slot_states` /
`restore_slot_states` + `set_kv_pos`; a snapshot is 23 layers x (18,432 conv +
524,288 ssm) floats = ~48 MiB device-to-device, tens of microseconds), and a parity-mode
harness shape (`--graphs-parity`) to copy for the new gate.

This task ports the *concept* (well-known suffix/n-gram speculative drafting) into a
small cleanroom implementation in `engine/src/cascade3/` — no ggml/llama.cpp code, no
glimmer code copied, no other engine touched.

## User Stories

1. As a Hermes agent user, I want JSON/tool-call/code-edit generation to run several
   times faster than plain decode, without any change to the tokens the model emits, so
   my agent loops finish sooner with provably identical output.
2. As an operator, I want the feature opt-in (off by default) with a CLI flag and an env
   var, so the default decode path is untouched until I ask for it.
3. As a developer/reviewer, I want a parity gate (`--suffix-parity`) plus a server-path
   chat comparison that measure whether the speculative token stream is identical to eager
   decode (greedy), so the claim is a measured property, not an assumption.
4. As a benchmark owner, I want accept-rate and tok/s (spec vs eager, same card) printed
   by the parity/live run, so published numbers come from reproducible commands.

## Requirements

- **R1 — Suffix/n-gram drafter (CPU-side, pure).** A new pure header
  `engine/src/cascade3/c3_suffix_drafter.hpp`: a token history (prompt + generated), a
  prompt 4-gram table (Table A), a generated-output 4-gram table (Table B) and a
  generated 3-gram fallback (Table B3), `reset(prompt)` / `commit(tokens)` /
  `propose(history_tail, max_k)` / stats. A proposal requires a context match of >= 4
  tokens (>= 3 for the B3 fallback), proposes at most K continuation tokens (default cap
  K = 8), keeps at most 16 occurrences per key, and verifies hash-key candidates against
  the actual history before proposing (collision-safe). No GPU includes, no ggml.
- **R2 — Batched verify pass in the GPU engine.** A new `verify_chunk` path in
  `gpu/c3_gpu_engine.cu` (+ `c3_gpu_bridge_verify_chunk` in the bridge): feeds
  `[last_committed_token, d1..dL]` (L+1 tokens, L <= K) through the existing chunked
  prefill trunk machinery in one pass, then per position runs the decode-shaped lm_head
  GEMV (M=1 per row, the same GEMV eager decode uses) and either the existing argmax
  kernel per row (greedy) or stages each full row D2H into a preallocated pinned buffer
  (sampled; 9 rows x 512 KiB = 4.5 MiB pinned, allocated only when enabled).
- **R3 — Speculative round in `GpuEngine::step()` (greedy requests).** With the
  drafter on and the request greedy, one `step()` call runs a whole round and emits up to K+1
  tokens: snapshot the slot state (S0) + remember `kv_pos`; verify-chunk; walk the picks:
  while pick(M[j-1]) == d[j] accept the draft; on the first mismatch (or an EOS pick)
  emit the model's pick as the correction, roll back (restore S0, `set_kv_pos(kv0)`)
  and re-feed only the accepted prefix (no logits); on full acceptance also emit
  pick(M[L]). Every round ends with the engine state = after all committed tokens
  except the last emitted one (the same invariant eager decode keeps). Sampled requests
  decode plain (see R4's finding).
- **R4 — Output identity (the gate, measured).** The gate is `--suffix-parity`: on the
  structured prompt the drafted greedy stream must match the plain decode exactly (it does).
  Design intent was that every emitted token is the model's own on-card argmax at its exact
  position and greedy rounds consume no RNG draws, so the stream would replay the plain
  decode's exactly; **the live run found the hole**: the verify pass's argmax comes from the
  chunk trunk (batched GEMM) while eager decode's comes from `decode_step` (per-token GEMV),
  and when those two paths' argmaxes disagree the round emits the chunk's pick and the streams
  diverge from that token on. Measured on six real chat prompts through the server
  (`/v1/chat/completions`, temperature 0): 4 of 6 identical (both code, both JSON), 2 prose
  answers diverged (first token / char 45). So: no by-construction losslessness claim; the
  gate + the six-prompt table are the evidence. Sampled requests always decode plain: a
  seeded sample cannot replay its plain twin across the chunk-vs-GEMV numerics (an argmax
  survives the standing cuBLAS tolerance, a sample does not); the sampled parity pair runs
  as a regression guard.
- **R5 — Opt-in wiring.** `--suffix-draft` (serve flag, default off) and `--suffix-k N`
  (default 8); env overrides `STRATA_C3_SUFFIX_DRAFT=0/1` and `STRATA_C3_SUFFIX_K=N`
  parsed the way `STRATA_C3_CUDA_GRAPHS` is. The startup INFO line gains a suffix-draft
  field; `usage()` documents both. Default decode (flag off) is byte-identical to today.
- **R6 — `--suffix-parity N` mode.** Following `--graphs-parity`'s shape: a structured
  deterministic prompt (a 64-token block repeated to fill N minus its 12-token trigger, no
  tokenizer needed; `--parity-tokens-file` accepted as today), then a 128-token continuation
  decoded twice - spec off / spec on, greedy - where PASS requires the two token streams to be
  identical (the first diverging position printed on a miss). A second, sampled pair (fixed
  seed) runs as a regression guard: the drafter rests for sampled requests by design, so both
  roads decode plain and must match. The report prints each road's
  continuation tok/s, the drafter stats (rounds, full-accepts, drafted, accepted,
  restores, singles) and the first diverging position on FAIL; the final hidden/conv/ssm/logits
  deltas print as informational (the chunk-vs-decode drift `--prefill-parity` tolerates -
  never part of this gate). Pins bf16 KV like `--prefill-parity` does.
- **R7 — Session contract.** `C3StepFn` (serve/c3_serve_proto.hpp) returns
  `std::vector<int>& next_ids`; the session loop emits each returned token in order with
  the existing EOS / max_new / stop checks applied per token. Non-spec roads (CPU
  backend, spec off) return exactly one token, so all existing behavior is preserved.
- **R8 — Guards.** Spec rounds skip when the KV cap lacks L+1 headroom, when the slot
  lacks a verify-scratch pair, or when the drafter has no proposal (plain decode).
  An accept-rate guard turns the drafter off for the rest of a request after repeated
  zero-accept rounds (mismatch at the first position), so a bad workload never gets
  slower than eager by more than one wasted verify pass per request-window.
- **R9 — Cleanroom & scope.** `python3 tools/check_no_ggml.py --sources` reports 0
  problems; only `engine/src/cascade3/` files are touched; no py-tests required
  (C++/CUDA-only change); unrelated engines unmodified.
- **R10 — Measured claims only.** The PR reports the live RTX 4000 SFF Ada parity run
  (0 mismatches, accept rate, tok/s spec vs eager on the same card). Chudmax sweep and
  release numbers are out of scope (they follow the fork's `-mbp.rtx.N` cadence).

## Acceptance Criteria

1. `c3_suffix_drafter_test` passes in the standalone CMake/CTest build (crafted
   histories: exact repeats, JSON-ish alternation, collision and cap cases).
2. `--suffix-parity` PASSes on the live RTX 4000 SFF Ada (greedy pair and sampled pair,
   0 token mismatches on the structured prompt), with accept rate and tok/s printed.
2b. The server-path six-prompt comparison is reported honestly: 4 of 6 identical, the 2
   prose divergences named (this is a finding, not hidden).
3. `python3 tools/check_no_ggml.py --sources` → 0 problems; the Docker CUDA compile is
   clean with `-Wall -Wextra` for sm_89 and sm_120.
4. With the flag off, serve behavior is unchanged (the existing CPU tests and the
   proto test still pass; no new stderr output).
5. Spec ON on the structured prompt is faster than eager on the same card (a positive,
   measured speedup; if measured slower, the numbers and the analysis ship anyway —
   parity is the gate, speed is the goal).

## Non-Goals

- No GUI/Control/Settings toggle (engine-side opt-in only).
- No sampled speculative round: the live run showed a seeded sampled request cannot replay
  its plain twin across the chunk-vs-GEMV trunk numerics; the staged-rows path in verify_chunk
  stays as the documented fast-follow hook (a distribution-exact rejection-sampler road is
  possible but would still not be seed-replay identical).
- No changes to prompt prefill, the prefix ring, host snapshots, Metal/CPU backends,
  or any non-Cascade-3 engine.
- No multi-round benchmark sweeps (Helix sandbox policy; chudmax owns published runs).

## Open Questions

All four were resolved during implementation; the answers are folded into R3/R4/R6 and
design.md's implementation notes:

1. Sampled-mode v1 → greedy-only rounds (the live evidence: the sampled pair diverged at
   position 8; an argmax survives the chunk-vs-GEMV drift, a seeded sample does not).
2. Auto-disable guard default → kept (3 consecutive zero-accept rounds rest the drafter for
   the request).
3. 3-gram fallback (B3) → kept (the drafter test covers it).
4. Parity-prompt realism → the default structured prompt ships; `--parity-tokens-file` remains
   available for a real-JSON run.
