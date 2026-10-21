# Design: Keep the Common Prefix on Divergence

Metal Qwen3.6 engine, serve mode only. Host-side C++ bookkeeping on the existing prefix path; no kernel, no
CUDA, no sampling changes.

## Current behavior (the code this changes)

`metal/src/engine/q36_metal.cpp`, serve loop, request start:

```cpp
// Prefix matching                                        // L2481
size_t reuse = 0;
while (reuse < live_tokens.size() && reuse < ids.size() && live_tokens[reuse] == ids[reuse]) ++reuse;

if (reuse < live_tokens.size() || reuse == 0) {           // L2487 — divergence OR fresh
    s.reset();                                            // S, conv, KV, MTP caches all zeroed
    reuse = 0;
    live_tokens.clear();
}
```

Only a strict extension (`reuse == live_tokens.size()`) keeps state. Everything else resets fully and re-reads
the whole prompt. The 10-prompt ladder's prompts diverge at token ~3 (`tools/qwen35/parity_prompts.ids`), so
the ladder exercises only this reset path — which is why the ladder stays the parity gate for this change.

## State model — what a rewind actually needs

Per layer (`run()` L2275–2296): the 10 QSA layers hold position-indexed KV (`kc`/`vc`); the ~30 GDN layers hold
rolling state `S` (per-head `DS×DS` fp32) and `conv_state` (Conv1D history). Plus `s.pos`, and with `--mtp N`
the draft seed `s.hlast` (L2320, prompt end copies `s.h` into it, L2521–2522) and the draft block's own KV.

- **KV is position-indexed.** Rolling `s.pos` back is enough: attention reads only `[0, pos)` (causal), and
  re-evaluating the tail overwrites the stale entries before anything reads them. No copy, ever.
- **S/conv are rolling.** After a request they reflect the *end* of the live sequence. A divergence at index
  `reuse < |live|` needs the state *as of* `reuse` — which exists only if it was snapshotted. This is the whole
  problem.
- The snapshot pattern exists: MTP copies `S`/`conv_state` into `S_win`/`conv_win` via `p_gather_t` and commits
  back with plain host `memcpy` (`mtp_commit`, L1821–1825) — Metal buffers are host-mapped, so the checkpoint
  copies are `memcpy`, no kernels.

## Mechanism: a prompt-end checkpoint chain (depth 2)

One checkpoint is taken per request, at **prompt end** (right after the `s.hlast` copy, before the first
sample): `pos = ids.size()`, `tokens = ids` (a copy), and buffer copies of `S`, `conv_state`, `logits`, and
`hlast` when MTP is on. The chain keeps the last 2 (drop-oldest on push; a checkpoint at an existing `pos`
replaces in place). The chain always holds checkpoints whose `tokens` are a prefix of the current
`live_tokens`; a full reset clears the chain (their KV assumption dies with it); after a restore, checkpoints
deeper than the restored one are dropped.

Why prompt end: the divergence points that matter in multi-turn sessions sit in the *generated* region
(re-encode shift of the assistant's reply, re-roll, reply edit) — i.e. at or after the previous prompt's end.
Depth 2 additionally covers the edit-your-last-message case: with chain `{cp_{k-1}, cp_k}` and divergence
inside `u_k`, the older checkpoint (position `|P_{k-1}|`) still prefixes the new ids. Cost: ~60 MB per
checkpoint by geometry (S dominates: layers × `ssm_v_heads × ssm_state_size² × 4`; KV is not copied) — the
first allocation prints the exact bytes on stderr and the M2 session records it. The checkpoints allocate
lazily at the first prompt end, outside the startup working-set gate — the same class as the S/conv caches,
which the gate has never counted (its fp32 refusal behavior is frozen; this change does not touch it).

## The decision function (pure, sandbox-testable)

New header `metal/src/engine/q36_prefix_plan.hpp` — std-only, no Metal includes, so `g++ -std=c++20` builds
its test in this sandbox:

```cpp
struct PrefixCheckpoint { size_t pos; std::vector<int> tokens; };
struct PrefixPlan { size_t reuse;        // raw match vs live_tokens (bookkeeping)
                    size_t eval_start;   // where evaluation resumes; what f[8]/f[14] and PP report
                    int    restore_idx;  // -1: none
                    bool   full_reset; };
PrefixPlan plan_prefix(const std::vector<int>& live,
                       const std::vector<PrefixCheckpoint>& chain,
                       const std::vector<int>& ids);
```

Decision, in order:
1. `reuse` = the existing match loop against `live_tokens`.
2. If `reuse == live_tokens.size()` → extension: `eval_start = reuse`, no restore (byte-identical to today).
3. Else the deepest chain entry with `pos <= reuse` **and** `ids.size() >= pos` **and**
   `equal(tokens, ids[0..pos))` → restore: `eval_start = pos`. (The token check is defense in depth; the
   chain invariant makes it redundant, but it is cheap and airtight.) Note `eval_start <= reuse`: the shared
   generated part between the checkpoint and the divergence point is re-evaluated to rebuild exact state —
   correct and still far cheaper than the full read.
4. Otherwise → full reset: `eval_start = 0`.

Chain helpers live in the same header (`push_checkpoint` with cap + same-pos replace, `drop_deeper_than`,
`clear`) and are covered by the unit test `metal/tests/prefix_plan_test.cpp` (std-only `main()`; the metal
CMake glob also builds it on the Mac, where it links `mtl_rt` it never calls).

## Restore mechanics in the serve loop

At request start: `plan_prefix` → branch.
- **Full reset:** `s.reset()`, `live_tokens.clear()`, chain cleared — today's code, unchanged.
- **Restore:** no `s.reset()` (KV survives). After the `zero_state`/`poison_state` `fill_scratch` (which runs
  first, as today — it does not touch `S`/`conv`/KV, but does poison `logits`/`hlast`, so the restore comes
  after it): host-`memcpy` the checkpoint's `S`/`conv_state` per non-QSA layer, `logits`, `hlast` (MTP);
  `s.pos = eval_start`; drop chain entries with `pos > eval_start`; one stderr line
  (`strata metal q36: prompt %zu tokens = %zu reused (checkpoint at %zu) + %zu read ...`).
- The prompt-eval loops start at `pi = eval_start` (chunk loop bounds and the token loop are already
  parametrized off `pi`); `pp_line` counts fresh tokens as `pi - eval_start`.
- At prompt end (after the `hlast` copy): push the new checkpoint (lazily allocating both slots' buffers on
  first use, one stderr line with the bytes).
- `live_tokens = ids` after the prompt (L2519) stays correct: post-restore, state `==` eval of
  `ids[0..eval_start)` (checkpoint) `+` the evaluated tail.

`STRATA_Q36M_PREFIX_RESET=1` (new `env_flag`, same pattern as `STRATA_Q36M_ZERO_STATE`) forces the old
full-reset branch — the M2 A/B lever.

## Reporting — the DONE/PP contract (no server change)

The metal engine's DONE line mimics the CUDA engine's (`q36_engine.cu` L3664–3667). The server parses it
positionally (`serve/server.py` `_parse_done`):

| field | name | this change |
|---|---|---|
| f[8] | `reused` (→ `vllm:prefix_cache_hits_total`) | `eval_start` — honest: tokens in `[eval_start, reuse)` are re-evaluated, not held |
| f[14] | `prompt_read` (#471) | `ids.size() - eval_start` |

PP lines (`PP <done_fresh> <total_fresh> <ms> <tok/s>`) count from `eval_start`. Extension and reset cases
report exactly what they report today; the restore case flips f[8] from 0 to the checkpoint position — that
shift is the feature showing up in the metrics.

## A pre-existing finding this ticket does NOT fix (static analysis, unconfirmed at runtime)

The generation loop pushes the final sampled token to `live_tokens` before the stop checks and never consumes
it (L2532–2550): after every request `live_tokens` is one ahead of the state (`s.pos = |live| - 1`). The CUDA
engine pushes to `live` only after consuming (`q36_engine.cu` L3658–3662) and is transcript-faithful; on Metal
a following extension consumes the next turn's first token at the phantom's position — the stop token never
enters the stream and the continued turn's positions shift by one. The prompt-end checkpoint is taken *before*
generation, so the restore path in this ticket is unaffected; the phantom is an extension-path question,
raised in Open Questions 1. The M2 reuse session will surface it either way (the A/B run shows it in the
counts).

## Validation design (bundled into the next M2 session, runbook spt_01m5bgj85gewt1qgve81w25r8z)

Sandbox (this agent, no Metal): the pure-logic unit tests; the measurement script's own parsing.

Interactive M2 step (I stop and hand over here — the sandbox cannot compile Metal kernels):
1. Build on the Mac (`cmake -S metal -B build-metal ... && ninja -C build-metal`).
2. Ladder parity twice: `q36_solo_gate.py` × 2 + `q36_cmp_gate.py` → 10/10 (AC 6).
3. `tools/qwen35/q36_prefix_reuse.py` (new, rides `q36_harness.Eng`, greedy, e.g. `--ctx 4096`):
   - R1 prompt `P` → record counts; R2 `P + G1 + suffix` → extension, `reused = |P| + |G1|`;
   - R3 `P + G1[:m] + changed tail` → restore, `reused = |P|`, and R3's tokens compared against R3 run alone
     on a fresh `Eng` (AC 2, the bit-identical gate);
   - R3m: R3 again with `--mtp 2 --draft-vocab 8192` (kept tokens still bit-identical to the fresh full
     evaluation; the stale draft cache must not change the kept text — review addition);
   - R4 ids `= P` exactly → re-roll, `prompt_read = 0`, reply identical to R1's (AC 5);
   - R5 `P` with an early token changed → fallback, `reused = 0` (AC 4);
   - the whole set again with `STRATA_Q36M_PREFIX_RESET=1` → the old-behavior A/B (all `reused = 0`; its
     extension row is also the phantom stop token's count signature — evidence for the follow-up ticket).
   Output: JSON + a printed table; counts recorded in the runbook card. Behavior measurement only.
4. If green: back to sandbox polish, then the PR (docs paragraph included).

## M2 results (2026-10-20, run by Gemini-3.8-Flash on the M2 — all gates green)

Build `ac5e0169` clean, `strata 0.1.45.3-metal`; ladder `identical: 10 of 10` twice; **checkpoint slot = 66.9 MB**
(S+conv+logits, +hlast under MTP — same rounded). The measurement (`tools/qwen35/q36_prefix_reuse.py`, plain +
`--mtp 2 --draft-vocab 8192` + `STRATA_Q36M_PREFIX_RESET=1` A/B): extension R2 reused 111 of 123 (delta-only,
read 12); restore R3 reused 63 = |P|, read 36 of 99, `R3_bit_identical_to_fresh` ok in plain AND MTP (the log
line: `divergence at 87 of 124 live tokens: resume from the checkpoint at 63`); re-roll R4 reused 63 / read 0 /
reproduces R1; fallback R5 reused 0; the A/B reads fully again and its R3 equals the fresh R3. The phantom
signature confirmed in the R2 row (reused = |P|+|G1| = 111, the state's real end 110) — follow-up ticket's
evidence. M2 harness findings folded back into the tool: the fresh-process check runs sequentially (two 35B
processes in unified memory swap-thrash; matches the fork's `b33eb9d5`), and the restore-behavior checks are
gated to the restore configs (`R4_reproduces_R1` runs everywhere). Artifacts preserved on the M2 at
`/tmp/q36-t8r1-*`.

## Implementation notes (updated during implementation)

- **`mtl::Buffer` is Context-owned** (`metal/src/mtl_rt.h`: a POD-ish view — `handle`/`ptr`/`bytes` — the
  Context releases everything at exit; `cx.allocated()` counts monotonically). So the snapshot buffers are
  **two fixed slot sets, allocated once at the first checkpoint and reused in place** — a fresh alloc per
  request would grow the footprint monotonically (a per-request ~60 MB leak). Chain entries carry a caller-
  opaque `slot` tag (the header never interprets it); the serve loop indexes its buffer sets with it. Chain
  erasures free nothing.
- **Ordering in the request path:** decide (`plan_prefix`) → `s.reset()` + `live_tokens.clear()` +
  `prefix_chain.clear()` on full reset → `fill_scratch` (as today, every request) → the restore memcpys +
  `s.pos = eval_start` + `drop_deeper_than`. The restore comes after `fill_scratch` because the fill poisons
  `logits`/`hlast`, which a restore must reinstate.
- **The empty-tail hlast guard:** the prompt-end `hlast = s.h` copy (L2521) must be skipped when the request
  read nothing (`ids.size() == eval_start`) — else it clobbers the restored checkpoint seed with stale `s.h`
  and the MTP re-roll stops reproducing the original reply (AC 5 under MTP). A non-empty tail re-derives the
  seed from the tail's last row, which is the correct seed there.
- **MTP + restore, kept text:** after a restore with a non-empty tail, the draft cache beyond the restore
  point holds the old generation's entries; the first window's draft attention reads them before its commit
  overwrites them. Harmless for correctness: a draft only proposes — the verify window's main-model pick
  (over the restored, correct main state) decides the kept tokens, so the kept sequence stays bit-identical
  to a fresh full evaluation. The acceptance-rate stderr line may differ; not gated. R3m checks this at M2.
- **Skipping the very-first request's `s.reset()`** (the new extension branch covers it): behavior-identical —
  every buffer `s.reset()` zeroes is zero from `cx.alloc` + explicit memsets at startup, and `hlast` is
  rewritten at prompt end before any MTP read.
- `s.pos` is an `int` (State, L101–102); `cp.pos` is `size_t` — the restore casts (ctx ≤ 32k in practice,
  the engine's ctx is int-bounded anyway).

## Codebase notes for the implementer (what discovery cost)

- The Metal tree is macOS-only by CMake (`metal/CMakeLists.txt` refuses non-Apple) — nothing under `metal/`
  compiles here; hence the std-only header + plain-`g++` test, and the interactive compile step.
- The serve loop is single-session, GEN-only (`BGEN` → `ERR`); the checkpoint logic touches only this loop.
  The CLI single-prompt path (L2644+) is untouched.
- The DONE field contract and the CUDA reference: `q36_engine.cu` L3599/L3664; the server side
  `serve/server.py` `_parse_done` L1273–1290. The CUDA engine's own divergence handling is
  match-strict-prefix-or-reset (`match_len`, L3399) — this ticket's restore goes beyond both engines, modeled
  on the main engine's conversation checkpoint chain (`src/program/generate.cpp` L9024–9033,
  `src/program/conv_cache_test.cpp`), reduced to one session and depth 2.
- `live_tokens` is `std::vector<int>`; ids arrive via `parse_ids`. Chain tokens reuse that type.
- Diagnostic env flags are read once per process via `env_flag` (L165) — follow that for
  `STRATA_Q36M_PREFIX_RESET`.
- The `zero_state`/`poison_state` fill does not cover `S`/`conv_state`/KV by design (it would break the
  extension path); the restore's placement after it preserves both diagnostics' meaning. Ladder runs (fresh
  requests) never restore, so the diagnostics' ladder semantics are untouched.
- MTP: the restored `hlast` matters only for the empty-tail case (the draft seed); a non-empty tail re-derives
  it from the tail's last row (L2521). The draft block's KV beyond the restore point is stale but causal-safe
  (never read before the next window overwrites it) — same argument as the main KV; the AC-2 comparison is the
  runtime check for all of it, including the attention kernels' `[0, pos)` read bound.

## Runbook pointer (2026-10-20)

This ticket's interactive-M2 steps (ladder ×2 + cmp; the `q36_prefix_reuse.py` scenario set incl. `--mtp`
and the `STRATA_Q36M_PREFIX_RESET=1` A/B) are bundled into the validation session's runbook card
`spt_01m5bgj85gewt1qgve81w25r8z` — helix-specs `design/tasks/000690_validation-session-1/design.md`
(steps S4/S5), mirrored in-repo as Strata `docs/M2_VALIDATION_SESSION_RUNBOOK.md` (§3, S4/S5). The card is
where the session's counts get recorded; this ticket's PR copies them into `docs/QWEN36_METAL.md` §2.2.
