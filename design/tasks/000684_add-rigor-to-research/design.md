# Design: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

## Deliverables

Three documents, all in the local Strata fork (one `[Docs]`-titled change):

1. **`docs/QWEN36_METAL_REVIEW.md`** (new) — the referee report: verdict tables for both documents, the mechanism analysis answering the three research questions, the combined-implementation feasibility with memory math, the M2 measurement record, and numbered instructions to the NockNock author ("Reviewer Number 2" voice — reality check, not a rewrite).
2. **`docs/QWEN36_METAL_RESPONSE.md`** (new, short) — our own response article: the rigorous version of the story, answering the three research questions in publishable prose, referencing the NockNock article by name and linking to the review. Does not duplicate the referee instructions.
3. **`docs/QWEN36_METAL_ROADMAP.md`** (edit) — Phase 2 (T8–T11) rewritten per the review; a pointer to the review doc for the baseline plan.

## Research Findings (verified against the tree, 2026-10-19)

### A. Claim verdicts — NockNock `how-to-strata-vs-unsloth-qwen36-metal-benchmarks.md`

| # | Claim | Verdict | Evidence / corrected fact |
|---|---|---|---|
| 1 | GDN WY scan: "169 ms → 11.4 ms, **14.8×**" (Layer 1 text) | **Misquoted** | Recorded: 167.730 → 11.476 ms at T=512 = **14.6×**; T=2048: 670.919 → 44.942 ms = **14.9×** (`docs/QWEN36_METAL.md` §10 table, build `4836ba99`, M2, 2026-10-18). The doc's own diagram says 14.6× — the text contradicts itself and the source. |
| 2 | Dense MMA: "106 → 7.1 ms (14.9×), 487 → 26.6 ms (**18.3×**)" (Layer 2 text) | **Misquoted / unsourced** | Recorded: 110.2 → 7.2 ms per chunk at the attn_qkv shape (**15.3×**) (§10, live session, build `3dca4b47`). The 487→26.6 ms / 18.3× pair matches nothing recorded; the 14.9× factor appears to be lifted from the recorded GDN T=2048 row. |
| 3 | Diagram speedups (14.6× GDN, 15.3× dense) | **Verified** | Matches §10 exactly. |
| 4 | T8: "Implement token-prefix hashing and state reuse" | **Already exists** | Prefix matching shipped in T0: `metal/src/engine/q36_metal.cpp` `run()` (~L2417) matches `live_tokens` prefixes, reuses S/conv/KV state, resets only on divergence; documented in `docs/QWEN36_METAL.md` §2.2. NockNock's own Test-2 table shows Strata "Cache Hits: 0 (Fresh prefill)" — the compared run was a fresh request, not a resumed session. Honest T8 = measure the existing reuse, add persistence across restarts, keep the common prefix on divergence (current code resets fully). |
| 5 | "8,192 budget, likely based on free system RAM at load" | **Unverified hypothesis — and the screenshots point the other way** | Runtime identified from the About screenshot: Unsloth Desktop v0.1.909-beta, engine llama.cpp **b11724-mix-c208e5f** (the `unslothai` fork). The API screenshot shows the model loaded with a **resolved 8,192 ctx** and **4 slots**. At the recorded 40 KB/token fp32 KV (§4), 4 × 8,192 tokens ≈ 1.3 GB — nowhere near a 24 GB wall, so a memory-derived auto-budget is doubtful; 8,192 looks like a config value (default or user-set). Settles with one screenshot of the model's context setting (referee instruction). |
| 6 | MTP as the decode-speed explanation | **Walked back upstream; corroborated, not settled** | llama.cpp upstream Qwen3.x MTP PRs are unmerged (#19937 closed unmerged; #28051 closed not_planned, 2026-10). Decode physics: 100 GB/s × 1.0–1.2 GB/token (3.1B active @ ~2.5–3.0 bpw) → ~86–103 tok/s ceiling; 31.2 tok/s ≈ 30–36% bus efficiency — plausible with kernel efficiency alone. Remaining check: MTP support in the `b11724-mix-c208e5f` build specifically (the unslothai fork may carry its own MTP work; cf. the fork's issue #137 n-gram/readahead references). |
| 7 | Strata "~25 tok/s prefill" / "~10× gap" | **Stale baseline** | Bringup token-by-token number. Current all-levers prefill is unrecorded — §10 explicitly skipped the hours-class `q36_prefill_bench.py` matrix; the recorded pre-lever matrix (T3) reads 2K: 14.7 → 22.3 tok/s (chunk 512), 8K: 10.0 → 12.7. The real gap vs Unsloth's 263.6 tok/s must be re-measured (task: run it on the M2) before any multiple is claimed. |
| 8 | "20,000+ dispatches per chunk" | **Direction right, count unverified** | The cited code quote (per-row `push_qsa_attention`, `q36_metal.cpp` L1274–1278) is accurate. Routed experts run `push_c_lpr8` per (token, expert) entry — the true count needs instrumentation; do not publish a count without one. |
| 9 | "GQA fold (Eliminates 8x KV bandwidth)" | **Assumption** | Roadmap T6 explicitly says the factor is the model's H/HKV, "to be read from the geometry, not assumed"; T6 kernels are built and host-parity green with the M2 measurement **pending** — the largest built-but-unmeasured lever, missing from Phase 2's ordering. |
| 10 | "40 layers" | **Minor discrepancy** | Recorded: 41 layers (31 GDN + 10 QSA, `docs/QWEN36_METAL.md` §1) + the `blk.40` MTP draft block. |
| 11 | "14+ custom `.metal` kernels" | **Undercount** | `metal/kernels/q36.metal` alone defines 38 `kernel void k_` functions (plus q36_dense, qsa*, gdn_prompt). Technically true, strangely modest. |
| 12 | "Unsloth's native Metal implementation", "batched SIMD-group matrix multiply" | **Mischaracterized hypothesis** | The engine is llama.cpp's Metal backend in Unsloth's "mix" fork build (b11724-mix-c208e5f); "batched SIMD-group matrix multiply" attributes a specific kernel mechanism that is unverified — llama.cpp Metal does batch prefill, flash-attention and sorted MoE GEMM, but the exact mechanism must be checked against the fork's `ggml-metal` at c208e5f before it is written down. |
| 13 | Upstream verdict quote ("The Mac engine does not run this model") | **Verified** | `docs/QWEN36.md:19`. |
| 14 | T9 target "150–200+ tok/s"; hand-off §4's "1,500–3,000+ tok/s" | **Unmeasured projections; the §4 one is unphysical** | M2 GPU ≈ 3.6 TFLOPS fp32; Unsloth's 263.6 tok/s ≈ 2 × 3.1B × 263.6 ≈ 1.6 TFLOPS ≈ 45% of peak. 1,500+ tok/s is impossible on this hardware. Targets must come from the measured ≥5x bar, never from prose. |
| 15 | 263.6 tok/s prefill (5,862 / 22.24 s), 23.8 tok/s sustained decode | **Verified arithmetic; provenance now pinned** | The API screenshot's request records corroborate the article's numbers exactly: 120 s total = 22.24 s prefill + 97.8 s generation @ 23.8 tok/s; 13 s ≈ 2.37 s prefill + 10.5 s @ 31.2 tok/s; the 19.9 tok/s 2-token resume is the `/chat/completions` record. Screenshots are still not instrumented telemetry — keep labeled as such, but the internal consistency is good provenance. |

### B. Mechanism analysis (drafts to expand in the review)

- **Why Unsloth prefills faster:** whole-ubatch GEMM kernels (one dispatch per matrix per ubatch), fused dequant+matmul Metal kernels, flash-attention-style chunk attention, sorted-batch MoE, and a mature command-buffer pipeline. Strata's chunk path still dispatches attention per-row (parity decision `02d7aeec`) and routed experts per (token, expert) GEMV — Strata's own T3 measurement explains why its chunking alone didn't win: at depth, KV re-reads dominate (every query head re-reads the same cells), which is the T6 lever, not the batch lever.
- **What Strata has that they don't (verified):** split-K attention past the 8k threadgroup-memory ceiling with auto-engage; the startup working-set refusal with override; `--kv-f16` (0.34 → 0.17 GB @ 8k, 1.34 → 0.67 GB @ 32k, measured §9); an in-tree MTP implementation with an honest measured **negative** verdict on M2 (5.0–11.1 vs 17.5–21.4 tok/s base — accept ~15–25%, window-dominated); the 38-stage bit-parity harness culture; byte-identical defaults; the WY parallel scan and the MPP matrix-unit GEMM donor (`dense_mm.metal` → `q36_dense.metal`).
- **Combined implementation is feasible (answer: yes).** Memory math on 24 GB: 11.4 GB resident weights + 0.67 GB KV (f16 @ 32k) + scratch (~59 MB WY @ chunk 512, ~40–80 MB MMA arena) + app → ~12.5–13 GB working set, leaving ~10 GB for Chrome/OS — no "reaming". The prefill gap is dispatch structure (T9/T10), not memory; the deep-context decode gap is T6's pending measurement (T11's ≥6 tok/s @ 16k gate).

### C. Parity-contract resolution for T9 (the key design decision)

T2 deliberately forced chunk attention onto the decode path's per-row dispatch sequence for ladder token-identity; T9's fused flash-attention undoes that by design (online-softmax reassociation changes the accumulation order). The contract therefore moves down a level, following two in-repo precedents:
- the CUDA engine's chunked prefill (KL/top-1 methodology, `docs/QWEN36.md`);
- the MMA knob's rel-bound envelope (1e-3) + ladder token-identity (`docs/QWEN36_METAL.md` §10).

Gate set for T9 (and T10, same pattern): opt-in knob (`STRATA_Q36M_ATTN_FLASH=1` pattern, read-once-per-process), rel-bound envelope, 10-prompt greedy ladder token-identity (128-token), byte-identical no-flag default, and the measured ≥5x-on-every-size bar before any default flip.

## M2 Measurement Plan (run during implementation)

The user is on the M2 and Gemini can execute runs once the implementation branch is pushed. Reduced first set (full hours-class matrix stays a Phase 2 ticket):

1. **Re-baseline prefill** — `tools/qwen35/q36_prefill_bench.py`, sizes 2048/4098, chunks 0/512, all levers on (`--prefill auto --kv-f16`, `STRATA_Q36M_GDN_WY=1 STRATA_Q36M_DENSE_MMA=1 STRATA_Q36M_ATTN_GQA=1`), fresh model load per cell. Expected: the honest current prefill number vs Unsloth's 263.6 tok/s.
2. **T6 GQA-fold A/B** — the §8 commands (decode tok/s at pos ≈4,100 and the 4,098-token read at `--ctx 16384`, fold on/off). Expected: ~8x KV-traffic cut (actual H/HKV), deep-decode delta.
3. **T8 prefix-cache reuse measurement** — a two-request same-prefix session through the serve protocol; record tokens re-evaluated vs reused (expected: delta-only, proving the existing mechanism) and the divergence-reset behavior.
4. **Referee-evidence runs (Gemini, Unsloth side)** — screenshot the model-config context setting (Auto vs manual); capture any speculative/MTP telemetry the mix build exposes; optionally re-run the Unsloth side with 1 slot / 16k+ ctx to test the memory-budget claim directly.

Every recorded number carries: what, hardware (Apple M2 24 GB), build, date. Anything not run ships labeled "pending M2 run".

## Gotchas & Learnings for Future Agents

- The NockNock article's walk-back commit is `b7806f1` (2026-10-19); compare against it before re-flagging fixed claims. `git log` on that file is the fastest way to see what was retracted.
- Strata's measured record lives in `docs/QWEN36_METAL.md` §6–§10 and `bench/results/` (`2026-10-18-m2-q36-prefill` holds the pre-lever matrix). Any speedup number must be traceable to a doc § + build + date.
- `tools/qwen35/q36_prefill_bench.py` is the hours-class re-baseline instrument; `q36_solo_gate.py` / `q36_chunk_parity` are the parity gates; §6 and §9 record the exact ready-to-run commands.
- The implementation sandbox is Linux; M2 runs go through the user/Gemini. Deliver exact commands + expected-metric tables and record what comes back.
- GitHub API search via the fetch tool works for issue/PR provenance (no auth needed for public repos); commit diffs come from `<commit>.patch`.
- Env-knob pattern used throughout the engine: `static const bool v = env_flag("STRATA_Q36M_...");` read once per process so MTP verify windows never mix paths — T9/T10 knobs must follow it.
- Filenames uploaded from macOS can contain U+202F (narrow no-break space) — copy via shell glob before reading attachments.
