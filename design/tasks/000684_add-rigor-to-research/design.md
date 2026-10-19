# Design: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

## Deliverables

Three documents, all in the local Strata fork (one `[Docs]`-titled change):

1. **`docs/QWEN36_METAL_REVIEW.md`** (new) — the referee report: verdict tables for both documents, the mechanism analysis answering the three research questions, the combined-implementation feasibility with memory math, the M2 measurement record, and numbered instructions to the NockNock author ("Reviewer Number 2" voice — reality check, not a rewrite).
2. **`docs/QWEN36_METAL_RESPONSE.md`** (new, short) — our own response article: the rigorous version of the story, answering the three research questions in publishable prose, referencing the NockNock article by name and linking to the review. Engages the "is Unsloth already optimal" question realistically and positively. Does not duplicate the referee instructions.
3. **`docs/QWEN36_METAL_ROADMAP.md`** (edit) — Phase 2 (T8–T11) rewritten per the review; a pointer to the review doc for the baseline plan.

## Research Findings (verified against the tree and the user's M2 evidence, 2026-10-19)

### A. Claim verdicts — NockNock `how-to-strata-vs-unsloth-qwen36-metal-benchmarks.md`

| # | Claim | Verdict | Evidence / corrected fact |
|---|---|---|---|
| 1 | GDN WY scan: "169 ms → 11.4 ms, **14.8×**" (Layer 1 text) | **Misquoted** | Recorded: 167.730 → 11.476 ms at T=512 = **14.6×**; T=2048: 670.919 → 44.942 ms = **14.9×** (`docs/QWEN36_METAL.md` §10 table, build `4836ba99`, M2, 2026-10-18). The doc's own diagram says 14.6× — the text contradicts itself and the source. |
| 2 | Dense MMA: "106 → 7.1 ms (14.9×), 487 → 26.6 ms (**18.3×**)" (Layer 2 text) | **Misquoted / unsourced** | Recorded: 110.2 → 7.2 ms per chunk at the attn_qkv shape (**15.3×**) (§10, live session, build `3dca4b47`). The 487→26.6 ms / 18.3× pair matches nothing recorded; the 14.9× factor appears to be lifted from the recorded GDN T=2048 row. |
| 3 | Diagram speedups (14.6× GDN, 15.3× dense) | **Verified** | Matches §10 exactly. |
| 4 | T8: "Implement token-prefix hashing and state reuse" | **Already exists** | Prefix matching shipped in T0: `metal/src/engine/q36_metal.cpp` `run()` (~L2417) matches `live_tokens` prefixes, reuses S/conv/KV state, resets only on divergence; documented in `docs/QWEN36_METAL.md` §2.2. NockNock's own Test-2 table shows Strata "Cache Hits: 0 (Fresh prefill)" — the compared run was a fresh request, not a resumed session. Honest T8 = measure the existing reuse, add persistence across restarts, keep the common prefix on divergence (current code resets fully). |
| 5 | "8,192 budget, likely based on available free system RAM" | **Plausible policy; not an engine ceiling** | User confirmed Auto was selected and it settled on 8,192 from its own sizing math under active desktop load. But the manual 32.8k load on the same 24 GB machine succeeded — so Test 2's wall was Auto's conservative budget, not a hard engine limit. The article's "static 8,192 KV table" was correctly walked back; the surviving framing should say *Auto's policy* chose conservatively under load, mechanism undocumented. (An earlier review inference — "8,192 is a config value, not memory-derived" — is itself corrected by the user's Auto observation.) |
| 6 | MTP as the decode-speed explanation | **Walked back upstream; corroborated, not settled** | llama.cpp upstream Qwen3.x MTP PRs are unmerged (#19937 closed unmerged; #28051 closed not_planned, 2026-10). Decode physics: 100 GB/s × 1.0–1.2 GB/token (3.1B active @ ~2.5–3.0 bpw) → ~86–103 tok/s ceiling; 31.2 tok/s ≈ 30–36% bus efficiency — plausible with kernel efficiency alone. Remaining check: MTP support in the `b11724-mix-c208e5f` build specifically. |
| 7 | Strata "~25 tok/s prefill" / "~10× gap" | **Stale baseline** | Bringup token-by-token number. Current all-levers prefill is unrecorded — §10 explicitly skipped the hours-class `q36_prefill_bench.py` matrix; the recorded pre-lever matrix (T3) reads 2K: 14.7 → 22.3 tok/s (chunk 512), 8K: 10.0 → 12.7. The real gap vs Unsloth's ~260 tok/s must be re-measured (task: run it on the M2) before any multiple is claimed. |
| 8 | "20,000+ dispatches per chunk" | **Direction right, count unverified** | The cited code quote (per-row `push_qsa_attention`, `q36_metal.cpp` L1274–1278) is accurate. Routed experts run `push_c_lpr8` per (token, expert) entry — the true count needs instrumentation; do not publish a count without one. |
| 9 | "GQA fold (Eliminates 8x KV bandwidth)" | **Assumption** | Roadmap T6 explicitly says the factor is the model's H/HKV, "to be read from the geometry, not assumed"; T6 kernels are built and host-parity green with the M2 measurement **pending** — the largest built-but-unmeasured lever, missing from Phase 2's ordering. |
| 10 | "40 layers" | **Minor discrepancy** | Recorded: 41 layers (31 GDN + 10 QSA, `docs/QWEN36_METAL.md` §1) + the `blk.40` MTP draft block. |
| 11 | "14+ custom `.metal` kernels" | **Undercount** | `metal/kernels/q36.metal` alone defines 38 `kernel void k_` functions (plus q36_dense, qsa*, gdn_prompt). Technically true, strangely modest. |
| 12 | "Unsloth's native Metal implementation", "batched SIMD-group matrix multiply" | **Mischaracterized hypothesis** | The engine is llama.cpp's Metal backend in Unsloth's "mix" fork build (b11724-mix-c208e5f); "batched SIMD-group matrix multiply" attributes a specific kernel mechanism that is unverified — llama.cpp Metal does batch prefill, flash-attention and sorted MoE GEMM, but the exact mechanism must be checked against the fork's `ggml-metal` at c208e5f before it is written down. |
| 13 | Upstream verdict quote ("The Mac engine does not run this model") | **Verified** | `docs/QWEN36.md:19`. |
| 14 | T9 target "150–200+ tok/s"; hand-off §4's "1,500–3,000+ tok/s" | **Unmeasured projections; the §4 one is unphysical** | M2 GPU ≈ 3.6 TFLOPS fp32; Unsloth's ~260 tok/s ≈ 2 × 3.1B × 260 ≈ 1.6 TFLOPS ≈ 45% of peak. 1,500+ tok/s is impossible on this hardware. Targets must come from the measured ≥5x bar, never from prose. |
| 15 | 263.6 tok/s prefill (5,862 / 22.24 s), 23.8 tok/s sustained decode | **Verified arithmetic; provenance now pinned** | The API screenshot's request records corroborate the article's numbers exactly: 120 s total = 22.24 s prefill + 97.8 s generation @ 23.8 tok/s; 13 s ≈ 2.37 s prefill + 10.5 s @ 31.2 tok/s; the 19.9 tok/s 2-token resume is the `/chat/completions` record. Screenshots are still not instrumented telemetry — keep labeled as such, but the internal consistency is good provenance. |
| 16 | *(new evidence)* 32k run: prefill **259.9 tok/s**, decode **14.4 tok/s** @ 32.8k ctx | **Partially confounded — attribution pending** | Two solid facts: (a) 32k **loads and runs** on 24 GB with Chrome resident — the engine handles it; (b) prefill is depth-independent (259.9 vs 263.6 for the same ~5.8k prompt — compute/bandwidth-bound, ctx-size-independent). But the decode drop 23.8 → 14.4 cannot be attributed to context depth: the 32k run sits at ~2.2k total context, *shallower* than the 8k run's 8,190. The screenshots show the real suspects: CPU 99%, RAM 94% (Warning), swap 1.09 → 5.91 GB in ~1 min, Chrome Helper ≈ 2.5+ GB, 204°F. Needs a clean rerun (Chrome closed, cool machine) before the article publishes any 32k decode number. |

### B. Mechanism analysis (drafts to expand in the review)

- **Why Unsloth prefills faster:** whole-ubatch GEMM kernels (one dispatch per matrix per ubatch), fused dequant+matmul Metal kernels, flash-attention-style chunk attention, sorted-batch MoE, and a mature command-buffer pipeline. Strata's chunk path still dispatches attention per-row (parity decision `02d7aeec`) and routed experts per (token, expert) GEMV — Strata's own T3 measurement explains why its chunking alone didn't win: at depth, KV re-reads dominate (every query head re-reads the same cells), which is the T6 lever, not the batch lever. The 259.9-vs-263.6 depth-independence of Unsloth's prefill supports exactly this division of labor: batch structure wins prefill; KV traffic wins depth.
- **What Strata has that they don't (verified):** split-K attention past the 8k threadgroup-memory ceiling with auto-engage; the startup working-set refusal with override; `--kv-f16` (0.34 → 0.17 GB @ 8k, 1.34 → 0.67 GB @ 32k, measured §9); an in-tree MTP implementation with an honest measured **negative** verdict on M2 (5.0–11.1 vs 17.5–21.4 tok/s base — accept ~15–25%, window-dominated); the 38-stage bit-parity harness culture; byte-identical defaults; the WY parallel scan and the MPP matrix-unit GEMM donor (`dense_mm.metal` → `q36_dense.metal`).
- **The honest "maybe they're already optimal" ledger** (the response article's spine):
  - Where Unsloth clearly leads (measured): prefill ~260 tok/s; shallow decode 31.2 tok/s vs Strata's 17.5–21.4 base.
  - Where Strata's design points (hypotheses, testable): deep decode via the GQA fold + `--kv-f16` (T6's pending measurement); predictable memory via the explicit working-set gate instead of Auto's conservative guess (the 32k experiment shows the ceiling was there all along on both engines — 24 GB holds 32k with room to spare, ~12.5–13 GB working-set math); and the energy/thermals angle — at 204°F with swap pressure, sustained long-context inference is thermally limited on this class of machine, and an ~8x KV-traffic cut is *also* an energy cut: fewer bytes moved per token. Tokens-per-joule is a sovereign-computing metric worth proposing (as a hypothesis + measurement, never a claim).
  - Where using Unsloth Desktop is simply the right answer: users who want speed now and don't need parity guarantees, explicit budgeting, or a controlled engine they can verify. Say it plainly; the narrative survives honesty better than hype.
- **Combined implementation is feasible (answer: yes).** The 32k experiment proves the memory side on the Unsloth engine; Strata's math says the same: 11.4 GB resident weights + 0.67 GB KV (f16 @ 32k) + scratch (~59 MB WY @ chunk 512, ~40–80 MB MMA arena) + app → ~12.5–13 GB working set, leaving ~10 GB for Chrome/OS. The prefill gap is dispatch structure (T9/T10), not memory; the deep-context decode gap is T6's pending measurement (T11's ≥6 tok/s @ 16k gate).

### C. Parity-contract resolution for T9 (the key design decision)

T2 deliberately forced chunk attention onto the decode path's per-row dispatch sequence for ladder token-identity; T9's fused flash-attention undoes that by design (online-softmax reassociation changes the accumulation order). The contract therefore moves down a level, following two in-repo precedents:
- the CUDA engine's chunked prefill (KL/top-1 methodology, `docs/QWEN36.md`);
- the MMA knob's rel-bound envelope (1e-3) + ladder token-identity (`docs/QWEN36_METAL.md` §10).

Gate set for T9 (and T10, same pattern): opt-in knob (`STRATA_Q36M_ATTN_FLASH=1` pattern, read-once-per-process), rel-bound envelope, 10-prompt greedy ladder token-identity (128-token), byte-identical no-flag default, and the measured ≥5x-on-every-size bar before any default flip.

## M2 Measurement Plan (run during implementation)

The user is on the M2 and Gemini can execute runs once the implementation branch is pushed. Reduced first set (full hours-class matrix stays a Phase 2 ticket):

1. **Re-baseline prefill** — `tools/qwen35/q36_prefill_bench.py`, sizes 2048/4098, chunks 0/512, all levers on (`--prefill auto --kv-f16`, `STRATA_Q36M_GDN_WY=1 STRATA_Q36M_DENSE_MMA=1 STRATA_Q36M_ATTN_GQA=1`), fresh model load per cell. Expected: the honest current prefill number vs Unsloth's ~260 tok/s.
2. **T6 GQA-fold A/B** — the §8 commands (decode tok/s at pos ≈4,100 and the 4,098-token read at `--ctx 16384`, fold on/off). Expected: the actual H/HKV KV-traffic cut, deep-decode delta.
3. **T8 prefix-cache reuse measurement** — a two-request same-prefix session through the serve protocol; record tokens re-evaluated vs reused (expected: delta-only, proving the existing mechanism) and the divergence-reset behavior.
4. **Controlled 32k decode comparison** — cool machine, Chrome closed, both engines, matched positions (e.g. decode tok/s sampled at ~2k and ~8k positions): separates Unsloth's 14.4-tok/s contention/thermal confound from any real depth effect; Strata's side gives the all-levers deep-decode number.
5. **Referee-evidence runs (Gemini, Unsloth side)** — note Auto's sizing behavior; capture any speculative/MTP telemetry the mix build exposes; rerun the 32k decode clean (Chrome closed) and note temperature in both states (204°F contended vs cool).

Every recorded number carries: what, hardware (Apple M2 24 GB), build, date, and machine state (Chrome open/closed, swap in use). Anything not run ships labeled "pending M2 run".

## Gotchas & Learnings for Future Agents

- The NockNock article's walk-back commit is `b7806f1` (2026-10-19); compare against it before re-flagging fixed claims. `git log` on that file is the fastest way to see what was retracted.
- Strata's measured record lives in `docs/QWEN36_METAL.md` §6–§10 and `bench/results/` (`2026-10-18-m2-q36-prefill` holds the pre-lever matrix). Any speedup number must be traceable to a doc § + build + date.
- `tools/qwen35/q36_prefill_bench.py` is the hours-class re-baseline instrument; `q36_solo_gate.py` / `q36_chunk_parity` are the parity gates; §6 and §9 record the exact ready-to-run commands.
- The implementation sandbox is Linux; M2 runs go through the user/Gemini. Deliver exact commands + expected-metric tables and record what comes back — including machine state (apps open, swap, thermals), which the M2's unified memory makes genuinely material.
- User-run observations are evidence but need their confounds named: the 14.4 tok/s @ 32k looked like a depth effect and was actually contention+thermals (position ~2.2k, shallower than the 23.8-tok/s 8k run). Attribute before publishing.
- GitHub API search via the fetch tool works for issue/PR provenance (no auth needed for public repos); commit diffs come from `<commit>.patch`.
- Env-knob pattern used throughout the engine: `static const bool v = env_flag("STRATA_Q36M_...");` read once per process so MTP verify windows never mix paths — T9/T10 knobs must follow it.
- Filenames uploaded from macOS can contain U+202F (narrow no-break space) — copy via shell glob before reading attachments.
