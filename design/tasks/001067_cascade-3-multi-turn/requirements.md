# Requirements: Cascade-3 Multi-Turn Prompt Prefix Cache

## Problem

In `engine/src/cascade3/c3_main.cpp`, every `GEN` request calls `reset_slot_()` and re-prefills the
entire prompt from token 0 — on both the CPU and CUDA serve paths. In a multi-turn chat the first
5,600+ tokens (system prompt + MCP tool schemas + prior turns) are identical to the previous
request's prompt, so every turn pays the same multi-second prefill again.

A prefix cache cannot simply truncate `kv_pos` backwards: Mamba-2 conv/SSM states are recurrent, so
a slot's state is only recoverable at a position a state snapshot was taken at. The design is
therefore: keep one checkpoint (token sequence + Mamba-2 state snapshot + `kv_pos`) per slot at the
end of the last prefill, and reuse it only when the new prompt is an exact, strict extension of it.

## User Stories

**US1 — Multi-turn chat avoids re-prefill.**
As a user serving Cascade-3 over a chat session, when turn N+1's prompt extends turn N's prompt
(same system + tool + prior-turn token prefix), the engine restores the checkpointed Mamba-2 states
and `kv_pos` and prefills only the new suffix tokens — not the shared prefix.

- On a hit, the number of tokens actually run through the trunk is `prompt_len − ckpt_len` (≥ 1).
- On a hit, stderr logs `[c3] prefix_cache: hit <ckpt_len>/<prompt_len> tokens`.
- On a miss, stderr logs `[c3] prefix_cache: miss lcp=<lcp>/<prompt_len> tokens`, and the request
  behaves exactly as today (full reset + full prefill).
- Generated tokens are identical to what a full fresh prefill of the same prompt produces
  (bitwise-equal Mamba-2 states and logits; verified by the unit test, US4).

**US2 — Exact-prefix safety.**
As an engine maintainer, I need the cache to be impossible to corrupt: state is reused **only**
when the new prompt matches the checkpoint's tokens exactly over its full length
(`prompt.size() > ckpt_len && memcmp(prompt, ckpt_tokens, ckpt_len) == 0`). Any shorter match,
divergence, or equal-length repeat is a miss. `kv_pos` is never rewound backwards; Mamba-2 states
are never reused for a different boundary.

**US3 — Checkpoint lifecycle.**
As an engine maintainer, I need well-defined checkpoint rules:

- A checkpoint (tokens, Mamba-2 conv+SSM snapshot, `kv_pos`) is saved once per slot, right after
  that slot's prefill completes (including `prefill=1` warm-up requests).
- A miss on a slot invalidates that slot's checkpoint before the full prefill rewrites its KV.
- A hit may leave the old checkpoint in place; it is replaced by the fresh one saved after the
  suffix prefill. A request that fails mid-prefill leaves a self-consistent checkpoint (restores
  come from the snapshot, never from live slot state).

**US4 — Equivalence test.**
As an engine maintainer, I need a unit test proving exact state equivalence: continuing from a
saved checkpoint versus a full fresh prefill yields **bitwise-identical** Mamba-2 conv/SSM states,
KV position, and attention context (zero drift). The test also proves the snapshot is a real copy
(the source slot may keep running after the save).

## Acceptance Criteria

1. `cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j &&
   ctest --test-dir build-cascade3 --output-on-failure` passes, including the new
   `c3_prefix_cache_test`.
2. With a CUDA toolkit present, the CUDA build (`STRATA_CASCADE3_CUDA=ON`) compiles: the bridge
   additions and the modified `c3_main.cpp` build for sm_80.
3. Single-turn behavior is unchanged: first requests, misses, and the protocol's stdout output
   (INFO/READY/DONE/ERR lines) are byte-identical to today; only one extra stderr line per GEN is
   added.
4. The hit path prefill cost is proportional to the suffix length only (visible in the existing
   per-request perf accounting, which reports the request's own window).

## Non-Goals

- Multi-checkpoint / radix-tree prefix caching across slots or conversations (NemoChonk's
  `ncx_serve.inc` has one; Cascade-3 gets the single-checkpoint-per-slot design only).
- Checkpointing after the last generated token (only after prefill; the end-of-prompt boundary
  already captures the dominant win, and generated ids rarely reappear verbatim in the next
  prompt's tokenization).
- Serving an exact-repeat prompt (size == ckpt_len) from a saved logit — next_id is always computed
  from at least one freshly fed token, per the stated constraint.
- Any change to the loader, the other engines, or files outside `engine/src/cascade3/`.

## Open Questions

1. **Multi-slot hit search.** With `--slots N>1`, consecutive GENs round-robin across slots, so a
   single conversation only hits when the round-robin returns to its slot (every Nth turn). This
   spec keeps strict per-slot round-robin (as the task states: "on the same slot"). Should a miss
   on the assigned slot additionally scan the other slots' checkpoints and, on a match, serve the
   request on the matching slot instead? Default here: no.
2. **GPU checkpoint buffer placement.** The spec puts the ~47.6 MiB per-slot checkpoint in device
   VRAM (lazy `cudaMalloc`, fast D2D copies). Pinned host memory would save VRAM but adds two PCIe
   transfers per turn. Device-side acceptable, or should it fall back to host when VRAM is tight?
3. **Log volume.** One stderr line per GEN (`hit`/`miss`) is always-on per the request. Fine, or
   should it be gated (e.g. only when a checkpoint exists)?
