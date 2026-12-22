# Requirements: Cascade-3 Interior Prefix Checkpoint for Retried and Re-asked Prompts

## Problem (measured 2026-12-22, chudmax RTX 5060 Ti 16 GB, strata-cascade3 0.1.90.1, real pack, --ctx 131072 --slots 1)

- A 19,016-token document plus a question read in 41.4 s (460 tok/s). Follow-up turns that extend
  the transcript hit the prefix cache and read in 0.4-0.5 s. Good.
- The SAME 19,016-token prompt sent again (a client retry, a regenerate button) logged
  `prefix_cache: miss lcp=19016/19016` and read all of it again: 40.1 s.
- A different question on the same document logged `miss lcp=18992/19022` and read all of it again.

Both misses are by design today: the only checkpoint is saved at the very end of a prefill
(`save_slot_checkpoint_` in `engine/src/cascade3/c3_main.cpp`, after the chunk loop in `step()`),
and `c3_ring_hit` only accepts a checkpoint the new prompt strictly extends. A prompt that shares
18,992 tokens with the last one but not its last 24 reuses nothing.

## Goal

One interior checkpoint, saved during the prefill, at the last multiple of 1024 tokens below the
prompt's end. Any later prompt that shares that prefix — the identical retry, a re-asked question,
an edited tail — restores from it and reads only the remainder.

## User Stories

- **US1 — Client retry:** As a client that retries or regenerates the same long request, my second
  send reuses the interior checkpoint instead of re-reading the whole prompt. The engine logs a
  `prefix_cache: hit` at the grid point and the request's `prompt_ms` reflects only the short
  remainder read (fewer than 1024 tokens).
- **US2 — Re-asked question:** As a user who asks a different question about the same long
  document, the new prompt shares the document's prefix; the engine reuses the interior checkpoint
  and reads only the suffix past the grid point.
- **US3 — API surfaces the reuse:** As an API client, an interior-checkpoint hit reports through
  the same RESUME hook PR #167 added, so the response's
  `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n` show the reused count, and
  `timings.prompt_n` is the prompt minus the reused prefix.
- **US4 — Correctness is unchanged:** As a user, my outputs do not change. The strict-extension
  hit rule, the ring capacity, the host snapshot cache, the Metal engine, and the CPU serve are
  untouched; the feature is always on (no flag) because a miss costs nothing more and the output
  is the same.
- **US5 — The cost is known and small:** As a maintainer, I can read in the PR what grid clipping
  and the mid-prefill save cost on a cold long prefill, measured before/after on the same machine.

## Acceptance Criteria (the contract; each maps to a task)

1. A CPU unit test in the existing `c3_prefix_cache_test.cpp` covers the ring with an interior
   entry: saved; replaced by the next interior save; never evicts a non-interior entry; found by
   `c3_ring_hit` for (a) the identical prompt (identical to the request whose prefill saved the
   grid checkpoint — the hit lands on the grid boundary because an equal-length entry is skipped
   by the strict-extension rule), (b) a prompt that diverges after the grid point; missed for a
   prompt that diverges before it.
2. On the sandbox Ada with the real pack, a script sends: prompt P (at least 4,000 tokens), then P
   again, then P with its last 20 tokens replaced. The PR pastes the three `[c3] prefix_cache:`
   log lines and the three `prompt_ms` values. Expected: the second and third are hits at the grid
   point and read under 1024 + 20 tokens.
3. Parity: the second request's greedy output (64 tokens) is token-for-token the same as the first
   request's. The PR pastes both token lists' sha256. If they differ, report it and stop.
4. Prefill speed on a cold 4,000+ token prompt, before and after, 3 runs each, same machine. The
   grid clipping adds short chunks; the PR says what it cost.
5. Fork check green. The PR lists what was not run (Metal build, RTX 5060 Ti).
6. An interior-checkpoint hit reports through the existing `resume_report_` hook (no new hook, no
   serve change), and `terminal/serve/test_cascade3_resume.py` is added to the pytest line of
   `.github/workflows/fork-check.yml` (PR #167 left it off).

## Constraints

- kingdonb/Strata fork only; never push or PR to upstream Niko1221/Strata. PR title starts with
  `[Engine]`.
- Cleanroom: zero ggml / llama.cpp; `python3 tools/check_no_ggml.py --sources` must report 0
  problems.
- Section 6 of the project guidelines: one feature, under 600 changed lines, **no edits under
  `engine/src/cascade3/metal/`** (the Metal build is reviewed on a Mac), no new flag, ring capacity
  unchanged (4), host snapshot cache untouched, `c3_prefix_cache_hit`'s strict-extension rule
  unchanged.
- The suffix drafter (PR #166) is parked and is not a dependency.

## Open Questions

1. **First interior save into a full ring.** When a slot's ring already holds 4 conversation
   checkpoints and has no interior entry, this spec says the interior save is **skipped** (never
   evicts a non-interior entry — reading the acceptance criterion absolutely). The alternative is
   to evict the LRU conversation checkpoint once to establish the interior entry. The skip corner
   is narrow (analysis in design.md) and self-healing: the next divergence prune empties room and
   the interior entry establishes then. Confirm skip is wanted, or name the eviction rule.
2. **A failed interior save.** This spec propagates the failure (the request fails), matching the
   final checkpoint save's existing contract (`save_slot_checkpoint_` returns false and `step()`
   fails). The alternative is best-effort (log and continue; the cache is an optimization). The
   only realistic failure is the same VRAM pair allocation the final save would hit anyway.
   Confirm propagate is wanted.
