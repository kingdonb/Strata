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
3. As a developer/reviewer, I want a parity gate (`--suffix-parity`) that proves the
   speculative token stream is bitwise identical to eager decode (greedy and sampled,
   same seed), so losslessness is a tested property, not a claim.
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
- **R3 — Speculative round in `GpuEngine::step()` (greedy and sampled).** With the
  drafter on, one `step()` call runs a whole round and emits up to K+1 tokens:
  snapshot the slot state (S0) + remember `kv_pos`; verify-chunk; walk the picks:
  while pick(M[j-1]) == d[j] accept the draft; on the first mismatch (or an EOS pick)
  emit the model's pick as the correction, roll back (restore S0, `set_kv_pos(kv0)`)
  and re-feed only the accepted prefix (no logits); on full acceptance also emit
  pick(M[L]). Every round ends with the engine state = after all committed tokens
  except the last emitted one (the same invariant eager decode keeps).
- **R4 — Losslessness (the gate).** Given the parity gate passes, the emitted token
  stream is bitwise identical to eager decode: every emitted token is the model's own
  pick (on-card argmax for greedy; the seeded sample for temperature > 0) at its exact
  position, and sampled rounds consume exactly one RNG draw per emitted token (picks
  walk lazily, one draw per walked pick; no draws for rows beyond a mismatch). Greedy
  consumes no draws. The EOS ids (2 and 11) stop a round exactly where eager stops.
- **R5 — Opt-in wiring.** `--suffix-draft` (serve flag, default off) and `--suffix-k N`
  (default 8); env overrides `STRATA_C3_SUFFIX_DRAFT=0/1` and `STRATA_C3_SUFFIX_K=N`
  parsed the way `STRATA_C3_CUDA_GRAPHS` is. The startup INFO line gains a suffix-draft
  field; `usage()` documents both. Default decode (flag off) is byte-identical to today.
- **R6 — `--suffix-parity N` mode.** Following `--graphs-parity`'s shape: a structured
  deterministic prompt (repeating 64-token blocks + a trigger prefix, no tokenizer
  needed; `--parity-tokens-file` accepted as today), then four greedy-decode roads —
  spec off / spec on (greedy) and spec off / spec on (sampled, fixed seed) — over an
  N-token prompt + a 128-token greedy/sampled continuation. PASS only when each
  spec-on stream is token-identical to its spec-off road. The report prints each road's
  continuation tok/s, the drafter stats (proposals, rounds, full-accepts, drafted,
  accepted) and the first diverging position on FAIL. Pins bf16 KV like
  `--prefill-parity` does.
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
   0 token mismatches), with accept rate and tok/s printed.
3. `python3 tools/check_no_ggml.py --sources` → 0 problems; the Docker CUDA compile is
   clean with `-Wall -Wextra` for sm_89 and sm_120.
4. With the flag off, serve behavior is unchanged (the existing CPU tests and the
   proto test still pass; no new stderr output).
5. Spec ON on the structured prompt is faster than eager on the same card (a positive,
   measured speedup; if measured slower, the numbers and the analysis ship anyway —
   losslessness is the gate, speed is the goal).

## Non-Goals

- No GUI/Control/Settings toggle (engine-side opt-in only).
- No on-card per-position sampled fast path in v1 (host picks on staged rows; a
  card-sampler fast-follow may follow if sampled throughput demands it).
- No changes to prompt prefill, the prefix ring, host snapshots, Metal/CPU backends,
  or any non-Cascade-3 engine.
- No multi-round benchmark sweeps (Helix sandbox policy; chudmax owns published runs).

## Open Questions

1. **Sampled-mode v1**: include in this PR with host-side per-position picks (exact,
   stream-aligned, but ~1-3 ms host work per picked position — sampled speedup may be
   modest at high context), or land greedy-only first and make sampled a fast-follow?
   The task brief's parity gate names both modes, so the spec assumes **both in v1**;
   say the word to descope sampled.
2. **Auto-disable guard default**: the proposal is "3 consecutive rounds with zero
   accepted drafts disables the drafter for the rest of the request". Comfortable with
   that default (tunable via `STRATA_C3_SUFFIX_MIN_STREAK`)?
3. **3-gram fallback table (B3)**: included in v1 per the glimmer concept (cheap, helps
   short repeats). Prefer strict 4-gram-only for a smaller first diff?
4. **Parity prompt realism**: the default structured prompt is synthesized from vocab
   ids (no tokenizer dependency). Want the live check to additionally use a saved
   real-JSON token file (`--parity-tokens-file`), produced once with the model's
   tokenizer?
