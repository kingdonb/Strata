# Requirements: Keep the Common Prefix on Divergence

Ticket T8-r1 (dev-first Phase 2, working agreement 2026-10-20 rev. 2). The Qwen3.6 Metal engine's serve loop
already matches a request's prompt against the live token sequence and re-evaluates only the delta when the
request extends it — shipped in T0 (`metal/src/engine/q36_metal.cpp` L2481–2491; `docs/QWEN36_METAL.md` §2.2
"Multi-Turn Prefix Caching"). When the request diverges from the live sequence (a regenerated reply, a
re-encoded assistant turn, an edited message), today the engine drops the whole cached state and re-reads the
entire common prefix on the next turn. This ticket keeps the state up to the divergence point instead, and adds
the one behavior measurement the review left in T8's residual scope.

## User stories

1. **Multi-turn API user (agent loop):** when my client re-sends the conversation with a changed tail — a
   regenerated reply, a re-encoded assistant turn, an edited message — the engine re-reads only the divergent
   tail instead of the whole conversation.
2. **Operator:** for every request I can read how many prompt tokens were reused and how many were actually
   read, from the DONE-line fields the server already parses (`serve/server.py` `_parse_done`: `reused` = f[8],
   `prompt_read` = f[14]) — so the reuse claim is measured, not asserted.
3. **Maintainer:** the prefix/restore decision logic is pure host C++, unit-testable in this sandbox with a
   plain `g++` build, before any Metal contact.

## Acceptance criteria

1. **Divergence restore.** After a completed request (prompt `P`, generated reply `G`), a follow-up request
   whose ids share `P` plus a part of `G` and then diverge restores the checkpoint taken at `P`'s end: only
   `ids[|P|..]` is evaluated. The DONE line reports `reused` (f[8]) `= |P|` and `prompt_read` (f[14])
   `= ids.size() - |P|`; the PP lines' totals match the actually-read count.
2. **Restored run is bit-identical.** The divergent request's greedy generated tokens are byte-identical to the
   same ids evaluated alone on a fresh engine process (full read from scratch). This is the runtime proof that
   the checkpoint restore reconstructs the exact state.
3. **Extension path unchanged.** A request that strictly extends the live sequence behaves exactly as today:
   `reused = |live|`, no reset, same generated tokens as the pre-change build on the same requests (verified by
   the A/B flag or an old-build run in the M2 session).
4. **Reset fallback preserved.** A request diverging before the earliest checkpoint (including a fresh request)
   fully resets as today: `reused = 0`, full re-evaluation, same tokens as the pre-change build.
5. **Re-roll.** A request whose ids equal the previous request's prompt exactly (empty tail) samples from the
   checkpointed state: `prompt_read = 0`, and the greedy reply is identical to the original request's reply.
6. **Ladder parity.** Two fresh-process 10-prompt runs (`tools/qwen35/q36_solo_gate.py` × 2, compared with
   `q36_cmp_gate.py`) are 10/10 token-identical — the ladder's prompts diverge within a few tokens, so it
   exercises only the unchanged reset path and proves single-request results are bit-identical. If a
   pre-change reference JSON exists under `bench/results/`, the new build matches it too.
7. **Pure-logic unit tests pass in the sandbox** (plain `g++ -std=c++20`, no Metal): extension, fresh request,
   divergence at the checkpoint index, divergence deeper in the generated region, divergence before every
   checkpoint, ids shorter than a checkpoint, exact re-send (empty tail), chain cap enforcement, same-position
   replacement, post-restore chain pruning, and reset clearing the chain.
8. **Measurement tool exists.** `tools/qwen35/q36_prefix_reuse.py` drives the scenario set through the serve
   protocol in one process and writes per-request counts (prompt tokens, reused, read, generated, parity
   verdict) to JSON plus a printed table. It is a behavior measurement — no tok/s numbers, no benchmark claim.
9. **No arithmetic change.** No `.metal` kernel file changes; the engine diff is limited to
   `metal/src/engine/q36_metal.cpp`, the new pure header, the unit test, the measurement tool, and docs.
10. **Docs.** `docs/QWEN36_METAL.md` §2.2 gains a short paragraph: the prompt-end checkpoint chain (depth 2),
    the restore conditions, the full-reset fallback, and that `reused`/`prompt_read` report the restore point.
    Measured counts land in the M2 runbook record, not in a benchmark claim.

## Explicitly out of scope

- Persistence of the cached state across engine restarts (explicitly its own future decision — a product
  feature, not a perf lever).
- Any change to the arithmetic paths (Metal kernels, CUDA, sampling).
- Benchmark publication; measurement-scale work stays on Benchmark Day.
- The batched (BGEN) serve path — the Metal q36 serve loop has none.

## Open Questions

1. **The phantom stop token (pre-existing, static analysis, unconfirmed at runtime).** In the serve loop's
   generation, the final sampled token is pushed to `live_tokens` before the stop checks and is never consumed
   (`q36_metal.cpp` L2532–2550): after every request, `live_tokens` is one token ahead of the state. A
   following extension request then consumes the next turn's first token at the phantom's sequence position —
   the stop token never enters the model stream and the continued turn's positions sit one lower than the
   transcript's. The CUDA engine does not have this (it pushes to `live` only after consuming,
   `q36_engine.cu` L3658–3662). Fix here (small, but it touches the shipped extension path's bookkeeping and
   shifts multi-turn `reused` counts by one) or as a separate ticket? The restore path in this ticket is
   unaffected either way (the prompt-end checkpoint is taken before generation, where state and tokens agree).
2. **Checkpoint chain depth.** I specced depth 2 (the last two prompt-end checkpoints, ~60 MB each by
   geometry estimate — to be confirmed by the stderr size line at first allocation). Depth 2 additionally
   covers the "user edits their last message" case; depth 1 (latest only) covers the ticket's named scenario
   (reply-region divergence) with half the memory. Preference?
3. **The A/B diagnostic flag.** I specced `STRATA_Q36M_PREFIX_RESET=1` to force today's full-reset behavior in
   the new build, so the M2 session can A/B the same requests in the same process. Keep, or is a
   fresh-process comparison enough?
