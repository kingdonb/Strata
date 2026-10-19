# Design: Draft-Vocab Subset Head for Metal MTP

## Where the code lives (findings)

- Two Metal engines exist; don't confuse them:
  - `metal/src/engine/window.cpp` — the Flash-Next Mac engine. Its MTP draft head **already**
    supports a token-subset file (`<mtp>/rt/draft_vocab.bin`, `STRATA_METAL_DRAFT_VOCAB` env, or the
    repo's `data/draft_vocab.bin` fallback): it gathers the subset's rows into `mhead_` and maps
    picks through `dmap_` (`mtp_pick`). Nothing to do there.
  - `metal/src/engine/q36_metal.cpp` — the Qwen3.6-35B-A3B engine (this ticket). Its MTP draft
    (`mtp_draft()`, T4/ticket 000679) reads the **full** head: `push_gemv(..., m.W("output.weight"),
    s.hmtp, s.mtp_logits, ...)` with `n_out = g.n_vocab` (248,320) and `mtp_argmax(logits, V)`, once
    per draft step (draft 0 plus one chained pass per further draft).
- The CUDA counterpart to port: `src/qwen35/q36_engine.cu` — `int draft_n` with
  `head_draft()`: the draft pick over the first `draft_n` rows of `output.weight`; parsed from
  `--draft-vocab N` with the `STRATA_Q36_DRAFT_VOCAB` env as fallback (the flag wins; `E.draft_n =
  std::max(0, draft_vocab)`; 0 = the whole vocabulary). CUDA's fast path additionally requires head
  type Q8_0 and `draft_n % 8 == 0`; that constraint is its packed kernel's, not the mechanism's —
  the Metal GEMV takes any row count, so the Metal port does not need it.
- Geometry facts used below: `n_vocab = 248,320` (the engine's stop-token ids 248,046/248,044 sit
  near the top; `metal/tests/token_chain.cpp` tests the head at 248,320), `n_embd = 2,048` (the
  `k_gemv_lpr8` path engages at `n_in == 2048`). The head's quant type is whatever the model file
  ships (Q8_0 on UD-Q4_K_XL per docs/QWEN36.md's rocprof note); read it from the tensor at load.

## Approach: a shrunken view of the head tensor, in place

No new kernels, no gather, no id map. In `mtp_draft()`:

```cpp
Tensor hv = m.W("output.weight");          // same buffer, offset, type, row_bytes
if (draft_n > 0) hv.shape[1] = draft_n;    // rows [0, draft_n) only
push_gemv(ds, pipes, hv, s.hmtp, s.mtp_logits, nullptr, 1, 0, true);
...
drafts[0] = mtp_argmax(s.mtp_logits.as<float>(), draft_n > 0 ? draft_n : V);
```

`push_gemv()` derives `n_in`/`n_out` and the grid from the tensor's shape
(`grid[0] = (n_out + 15)/16` on the lpr8 path, `(n_out + 7)/8` otherwise), so the shrunken view
reads rows `[0, draft_n)` from the mapped file and nothing else. 4,096 and 8,192 rows both make
clean grids (256 / 512 threadgroups). The per-draft head pass then streams
`draft_n × row_bytes(head_type, 2048)` instead of `248,320 × row_bytes(...)`.

Why first-N rows in place rather than a gathered subset file:

- Zero new kernels and buffers; the rows are read from the same mapped pages the verify window's
  head pass reads anyway.
- Row *i* = token id *i*, so the pick needs no map — `mtp_argmax` over the first `draft_n` logits
  directly, same scan order (first max wins), same tie rule.
- It is exactly the CUDA engine's `STRATA_Q36_DRAFT_VOCAB` semantics, so the flag and env mean the
  same thing on every backend.

Wiring:

- Parse `--draft-vocab N` in `q36_metal.cpp`'s arg loop beside `--mtp` (same `next()`-style error on
  a missing value); when absent, read `STRATA_Q36_DRAFT_VOCAB` (flag wins, as CUDA). Clamp:
  `draft_n = max(0, min(N, V))`; `N >= V` → full head with the stderr note; `--draft-vocab` with
  `--mtp 0` → the same note, no effect.
- Thread `draft_n` into `mtp_draft()` (one new parameter; both call sites — the serve loop and the
  CLI loop — pass it).
- Startup stderr line when the subset is on, e.g.
  `strata metal q36: --mtp 2 --draft-vocab 8192: the draft pick runs over the first 8,192 rows (18.9 MB/step against the full head's 572 MB at 2,304 B/row)`
  — bytes computed from the file's own row bytes, not assumed.
- `s.mtp_logits` stays allocated at the full `n_vocab` (~1 MB) and the working-set refusal math
  (which already counts `(mtp_d + 1) × (n_embd + n_vocab) × 4`) is untouched.

## Parity argument

- Drafts only propose. The verify window's head pass and picks (full `n_vocab`), `mtp_commit`, and
  the accept loop are untouched, so every emitted token is still the main model's own greedy pick.
  A draft outside the first N rows is simply rejected more often.
- The subset argmax scans in the same order with the same tie rule, so it returns the same token as
  the full argmax whenever the full argmax lies inside the first N rows.
- MTP on this engine is greedy-only (the T4 contract; sampled requests never draft), so no sampling
  distribution changes.
- Therefore `--mtp 0`, `--mtp 2`, and `--mtp 2 --draft-vocab N` produce identical greedy text — the
  gate compares all three. This mirrors the CUDA engine's own invariant ("the answer is the plain
  greedy answer whatever draft_n is").

## Traffic arithmetic (from file facts; the run prints the actuals)

Per draft step, the draft head GEMV streams `rows × row_bytes(head_type, 2,048)`:

| Rows | At Q8_0 (2,304 B/row) | Reduction |
|---|---:|---:|
| 248,320 (full) | ~572 MB | 1× |
| 8,192 | ~18.9 MB | 30.3× |
| 4,096 | ~9.4 MB | 60.6× |

The task's "~2.5 GB per draft" matches a full-head round at F16-width rows times two draft steps;
the implementation derives the real per-step bytes from the loaded tensor and the docs table records
them measured. After the subset, the round's remaining head term is the verify window's single
full-head pass — that stays and should be called out in the docs' verdict (it bounds how far MTP
can climb at a given accept rate).

## Gates (same Mac, same day, same build — the roadmap's convention)

```bash
cmake --build build-metal && ./build-metal/q36_compile_test
# parity (twice): base vs mtp 2 vs mtp 2 + subset
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096" --out /tmp/q36-base.json
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --mtp 2" --out /tmp/q36-mtp.json
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --mtp 2 --draft-vocab 8192" --out /tmp/q36-dv.json
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-base.json /tmp/q36-dv.json   # 10/10 identical
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-mtp.json  /tmp/q36-dv.json   # 10/10 identical
# measurement: the same ladder at --draft-vocab {4096, 8192, 16384?}; per-prompt tok/s and the
# engine's accept-rate stderr line; tools/qwen35/q36_multilingual_prompts.py prints each prompt's
# share of token ids above each draft-vocab limit (the acceptance-coverage predictor)
```

## Docs plan

- docs/QWEN36_METAL.md §7 (MTP): add the subset-head subsection — the flag/env, the mechanism
  (three sentences), the measured table (tok/s, accept %, English/code and CJK), the bytes-per-step
  line, and the verdict under the ≥1.2× rule.
- docs/QWEN36_METAL_ROADMAP.md: a `T4.5 — Draft-vocab subset head (ticket 000682)` entry with
  state/scope/gates in the file's style; T4's state line already anticipates it.
- docs/QWEN36.md "Tried and dropped": one cross-reference sentence pointing at the Metal numbers
  (its own text stays).

## Notes for the implementing agent (codebase learnings)

- The q36 Metal engine's args are parsed inside `q36_metal.cpp`'s own `run()` (not
  `src/program/generate.cpp`), so the flag needs no plumbing outside `metal/`.
- Keep `mtp_argmax`'s exact loop shape (strict `>`, NaN skip) — the picks must keep
  `sample_next`'s tie rule; only the bound changes.
- Do not shrink `s.mtp_logits` or touch the working-set refusal: it counts the full-vocab scratch
  today and must keep doing so.
- The Windows/Linux CI never builds `metal/`; validation is the M2 gate block above. No
  CUDA/HIP/SYCL-compiled file changes, so those builds are untouched by construction — say so in
  the PR (the contributing rule asks every touched backend to be built; only Metal is touched).
- The stop-token ids (248,046/248,044/151,645/151,643) live above any small N: with the subset the
  drafts can never propose a stop token. That is fine (the verify window's picks still emit the
  real stop tokens), but it is a quick sanity check that the subset is actually active.
- The Flash-Next engines' subset-file work (tools/draft_vocab.py, `refresh_draft_vocab` in setup)
  is the pattern to copy if a follow-up adds a frequency-ordered file for q36; it already exists
  for the other engine and must not be re-implemented here.

## Explicitly deferred

- The frequency-ordered subset-file mechanism for q36 (`draft_vocab.bin`-style) — open question 1.
- Any `--mtp` default flip — stays governed by the roadmap's ≥1.2× rule (T4/T5).
- GPU-side pick kernels, KV-cache fp16 (T5), `--batch-mtp` interactions.

## Implementation notes (added during implementation)

- **Review answers folded in** (all four open questions resolved by the reviewer): first-N-rows kept
  as designed (no file mechanism); `{4096, 8192, 16384}` all in the measurement matrix (16,384 costs
  only ~0.19 ms/step more than 8,192 for far wider coverage); "recommended for English/code,
  opt-in, CJK trade-off documented" is the approved verdict shape; the 20–25+ tok/s figure is
  aspirational — the merge gates are the deterministic ones (build + compile test, 10/10 parity
  twice, the stderr traffic line, the table recorded in docs).
- **What changed** (commit `acd8c8a0`): `metal/src/engine/q36_metal.cpp` only (+ 3 docs). `run()`
  gains `draft_vocab` parsing (one branch beside `--mtp`), a resolution block after the MTP-block
  check (flag wins → env fallback → `draft_n = max(0, ·)`; the ≥ n_vocab note + full-head fallback;
  the `--mtp 0` no-effect note), and the startup traffic line. `mtp_draft()` gains the `int draft_n`
  parameter, builds `Tensor head_v = m.W("output.weight")`, sets `head_v.shape[1] = nv` when
  restricted, and bounds both `mtp_argmax` calls to `nv`. Both call sites (serve loop, CLI loop)
  pass `draft_n`. Nothing else moved: `s.mtp_logits`, the verify window, `mtp_commit` and the
  working-set refusal math are byte-for-byte the old code (checked in the diff).
- **A simplification made during implementation:** the spec's "note when the value is clamped or
  ineffective" collapses to exactly two notes — the ≥ n_vocab full-head fallback note and the
  `--mtp 0` no-effect note. An explicit `--draft-vocab 0` is the documented off, so it stays silent;
  a draft-vocab branch for "0 given" would have printed a misleading "ignoring" note and was removed
  before commit.
- **Validation on this box is review-only:** `metal/CMakeLists.txt` refuses to configure off Apple
  (`if(NOT APPLE) FATAL_ERROR`), and `q36_metal.cpp` includes `mtl_rt.h` (Metal framework) — so no
  local compile, no local run. The validation that was possible: the full-diff read, a grep proving
  `mtp_draft` has exactly two call sites (serve ~2193, CLI ~2320) and no batch-MTP path on Metal q36,
  and a check that `Model::W` returns a const ref (the local `Tensor head_v` copy is safe) and that
  every loaded tensor gets `row_bytes` (so the stderr line prints real bytes). The reviewer also
  confirmed the kernel side: `k_gemv_lpr8` bounds-checks `o >= p.n_out` (q36.metal:119), and
  N ∈ {4096, 8192, 16384} make exact grids.
- **M2 gate state:** in flight, recorded as such in docs/QWEN36_METAL.md §7 and in the roadmap's
  T4.5 entry — the same honest state the T6 ticket recorded mid-flight (`c5ba697b`). The exact
  commands are in the doc; the verdict line gets filled by the M2 run.
- **Measured correction from the first M2 run (2026-10-19, build `acd8c8a0`):** UD-Q2_K_XL's
  `output.weight` is **Q4_K, 1,152 B/row** — not the Q8_0 the design's arithmetic used as its
  example. The stderr line printed `9.4 MB per draft step against the full head's 286 MB` at
  8,192 rows (30.4×) — the mechanism and the line format work exactly as specified; only the
  absolute MB shifted (the ratios were always n_vocab/N). Lesson: quote the file's own row bytes
  (the line does) rather than assuming a head type; docs/QWEN36_METAL.md §7 now leads with the
  measured Q4_K numbers. The 10-prompt parity ladder is running on the M2 (its 10/10 compares and
  the measurement table are the remaining gates).
- **M2 parity gate GREEN (2026-10-19, ladder task-4324):** `--mtp 2 --draft-vocab 8192` is
  token-identical to `--mtp 0` (10 of 10) and to `--mtp 2` full head (10 of 10) — exactly the
  construction argument's prediction, and the same gate shape T4 used. Recorded in
  docs/QWEN36_METAL.md §7 and the roadmap's T4.5 state line (commit `9a2ba94f`). Still open: the
  no-flag base compare vs the pre-change build, `q36_compile_test`'s line, the second pass of each
  compare, the `{4096, 8192, 16384}` measurement table, and the GQA-composability run
  (`STRATA_Q36M_ATTN_GQA=1 --mtp 2 --draft-vocab 8192`, task-4338 — first points seen: 5.5-8.0
  tok/s on the first three prompts).
- **Final M2 verdict (2026-10-19, all gates complete):** build + `q36_compile_test` clean;
  `q36_chunk_parity` 38/38; parity 10/10 ×3 (`--mtp 2 --draft-vocab 8192` vs `--mtp 0`, vs
  `--mtp 2` full head, and the GQA combo vs `--mtp 0` — the two opt-ins compose); traffic 9.4 MB
  of 286 MB per draft step (30.4×). Speed: 5.0–8.7 tok/s vs the ~17 base at a ~15–25% accept rate
  → the ≥1.2× rule is **not met**; both flags ship strictly opt-in. **The key lesson for the next
  MTP-on-Metal attempt:** the draft head was never the binding constraint — with the head cut
  30.4×, the round's traffic is dominated by the verify window (three rows through all 40 layers
  per round) at the ~15–25% acceptance the draft block itself delivers. MTP turns net-positive on
  the M2 only through the window (a cheaper per-row window cost or a materially higher accept
  rate), not through the head; the {4096, 16384} rows were deliberately left unmeasured for that
  reason (stated in docs/QWEN36_METAL.md §7). Commits `acd8c8a0`..`0f018bc3` on
  `feature/000682-draft-vocab-subset-head`; pull request #9 (kingdonb/Strata) carries all of it.
- **Division of labor for the final numbers (learned 2026-10-19):** the M2 runner (Gemini, on the
  Mac) confirmed the no-flag base compare (10/10 vs `/tmp/q36-base.json` — the last open parity
  item) and is running the `--draft-vocab 4096` sweep (task-4358, ~5.6–7.5 tok/s early prompts —
  the same 5.0–8.7 band as 8,192, confirming the head breadth is not the lever). THEY fill the
  measured table at docs/QWEN36_METAL.md:343-350, push it to the branch, and merge PR #9. To avoid
  a push race on that file region, I hold all Strata doc edits until their push/merge lands, then
  reconcile anything stale on my side (chiefly §7's "{4096, 16384} left unmeasured" sentence,
  which their 4,096 sweep makes half-stale) and close the task. Coordination lesson: when a
  hardware runner is filling a doc table, the implementation agent should freeze edits to that
  region and own only the spec-tracking side (helix-specs).
- **Merged (2026-10-19):** the M2 runner pulled (clean fast-forward), filled the complete sweep
  table (`a0d37da6`: {4096, 8192, 16384} — parity 10/10 each, traffic 60.6×/30.4×/15.1×, speeds
  5.0–8.8 / 5.0–8.7 / 5.5–11.1 tok/s, no-flag baseline compare 10/10, GQA combo 10/10) and removed
  my now-stale "left unmeasured" sentence while doing it — so no reconciliation commit was needed.
  Pull request #9 merged to main (`0042bda5`). The last finding worth carrying forward: wider
  coverage measurably improves acceptance (16,384 is the best N measured, 11.1 tok/s on code) but
  cannot beat the verify window's cost at a ~15–25% band — the next MTP-on-Metal lever is the
  window or the draft block's quality, not the head.
