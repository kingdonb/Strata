# Requirements: Cascade-3 Multi-Checkpoint Prefix Cache Ring

## Background

Cascade-3's serve engines (CPU + GPU in `engine/src/cascade3/c3_main.cpp`) keep ONE prompt-prefix
checkpoint per slot (`c3_prefix_cache.hpp`): after every completed prefill the engine saves the
prompt's tokens + KV position + the slot's Mamba-2 conv/SSM floats. A new request reuses that
checkpoint only when the new prompt is a STRICT extension of it; anything else — a branch, a
a retry after a tail edit such as `truncate_history_thinking` stripping `\r\n\r\n` blocks, a
regenerated tool call — is a full miss and re-prefills the whole history from token 0.

Agentic/Hermes sessions repeatedly produce prompts that share a long prefix with an OLDER turn
rather than extending the latest one. This task generalizes the per-slot cache into a small
multi-checkpoint LRU ring (default capacity 4) so those turns hit. Scope is deliberately small:
no decode-math, KV-layout, bridge-API, plan-accounting, or CLI changes.

## User Stories

- **As an agentic-session user**, when my client retries or branches (edited tail, regenerated
  tool call, `truncate_history_thinking` reshaping the history), the next prompt hits the prefix
  cache against an older retained checkpoint instead of re-prefilling the entire history.
- **As a multi-turn user**, plain growing conversations behave exactly as today (hit on the
  newest checkpoint); nothing regresses.
- **As an operator**, I get one stderr line per request saying hit or miss with the matched
  checkpoint length and the total prompt length, and the memory cost stays bounded: at most 4
  checkpoints per slot (each one Mamba-2 state snapshot, ~47.6 MiB), allocated only as actually
  used, on top of today's single-checkpoint buffers.
- **As a developer**, the existing single-checkpoint helpers keep working, all existing tests
  pass unchanged, and `ctest` stays 10/10 with no new test binary.

## Acceptance Criteria

1. `c3_prefix_cache.hpp` gains a small ring helper (default capacity **4** per slot) storing
   `C3PrefixCheckpoint` entries, plus a lookup that returns the **longest** valid checkpoint that
   is a **strict prefix** of the new prompt. The existing `c3_prefix_cache_hit` and
   `c3_prefix_lcp` keep their signatures and semantics (existing callers/tests pass untouched).
2. New unit tests in `c3_prefix_cache_test.cpp` cover:
   - (a) hit on the longest strict prefix among multiple checkpoints;
   - (b) retry/branch after a tail edit (a `truncate_history_thinking`-shaped sequence) hitting an
     older retained checkpoint;
   - (c) LRU eviction when capacity is exceeded, and dedupe (re-saving a live prompt refreshes it
     instead of duplicating);
   - (d) the strict-extension invariant: a hit's reuse length is always an exact saved boundary —
     never an interior common prefix; shorter and equal-length prompts stay misses; pruned
     entries stay misses.
3. Both engines (`CpuEngine` and `GpuEngine` in `c3_main.cpp`) wire the ring into the serve path:
   checkpoints saved after each completed prefill up to the capacity — device-memory pairs on the
   GPU path via the existing `save_slot_states`/`restore_slot_states` bridge calls, host vectors
   on the CPU path — evicted LRU, restores served from the matched entry's snapshot. Decode math,
   KV layout, and the bridge API are NOT changed.
4. Every new request logs to stderr keeping the existing line shapes:
   `[c3] prefix_cache: hit <reuse>/<prompt_len> tokens` and
   `[c3] prefix_cache: miss lcp=<best>/<prompt_len> tokens`, where `<best>` is the longest common
   prefix across the ring's live entries. stdout protocol output stays byte-identical.
5. Validation passes: `cmake -S engine/src/cascade3 -B build-c3 && cmake --build build-c3 -j &&
   ctest --test-dir build-c3 --output-on-failure` → 10/10. Any CUDA-compile or real-GPU path not
   runnable in the sandbox is reported as unconfirmed static analysis (CONTRIBUTING rules).
6. No CLI/flag/config changes; `vram_bytes` and the `[c3] PLAN` line are untouched.

## Open Questions

- **Capacity knob:** is a compile-time constant (4) enough, or do you want a `--prefix-ckpts N`
  CLI flag now? The scope reads as constant-only; a flag ripples into serve config and docs, so
  the plan defers it.
- **Equal-length retry:** resending the exact same prompt stays a MISS (the strict-prefix rule is
  kept; an equal-boundary hit would need a sample-without-feeding path). Confirm that stays out
  of scope.
- **Mixed-epoch prefixes on GPU:** when an older checkpoint is hit after a later full prefill has
  rewritten its KV planes, those planes can differ at chunked-prefill epsilon — the tolerance
  class the project already ships and measures (`--prefill-parity`: hidden cos ≥ 0.9999, SSM cos
  ≥ 0.9999993, argmax + 8/8 continuation match; the CPU path is bitwise). The plan accepts this
  and documents it; the alternative (re-snapshotting retained prefix entries after every miss
  prefill) adds machinery for no measured benefit. OK?
