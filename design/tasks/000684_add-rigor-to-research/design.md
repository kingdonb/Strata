# Design: Add Rigor to Unsloth vs Strata Metal Qwen3.6 Research

## Deliverables

Two documents, both in the local Strata fork (one change, `[Docs]`-titled PR):

1. **`docs/QWEN36_METAL_REVIEW.md`** (new) — the full review: verdict tables for both documents, the mechanism analysis answering the three research questions, the combined-implementation feasibility with memory math, ready-to-run M2 command blocks, and the numbered NockNock corrections list.
2. **`docs/QWEN36_METAL_ROADMAP.md`** (edit) — Phase 2 (T8–T11) rewritten per the review; a pointer to the review doc for the baseline plan.

## Research Findings (verified against the tree on 2026-10-19)

### A. Claim verdicts — NockNock `how-to-strata-vs-unsloth-qwen36-metal-benchmarks.md`

| # | Claim | Verdict | Evidence / corrected fact |
|---|---|---|---|
| 1 | GDN WY scan: "169 ms → 11.4 ms, **14.8×**" (Layer 1 text) | **Misquoted** | Recorded: 167.730 → 11.476 ms at T=512 = **14.6×**; T=2048: 670.919 → 44.942 ms = **14.9×** (`docs/QWEN36_METAL.md` §10 table, build `4836ba99`, M2, 2026-10-18). The doc's own diagram says 14.6× — the text contradicts itself and the source. |
| 2 | Dense MMA: "106 → 7.1 ms (14.9×), 487 → 26.6 ms (**18.3×**)" (Layer 2 text) | **Misquoted / unsourced** | Recorded: 110.2 → 7.2 ms per chunk at the attn_qkv shape (**15.3×**) (§10, live session, build `3dca4b47`). The 487→26.6 ms / 18.3× pair matches nothing recorded; the 14.9× factor appears to be lifted from the recorded GDN T=2048 row. |
| 3 | Diagram speedups (14.6× GDN, 15.3× dense) | **Verified** | Matches §10 exactly. |
| 4 | T8: "Implement token-prefix hashing and state reuse" | **Already exists** | Prefix matching shipped in T0: `metal/src/engine/q36_metal.cpp` `run()` (~L2417) matches `live_tokens` prefixes, reuses S/conv/KV state, resets only on divergence; documented in `docs/QWEN36_METAL.md` §2.2. NockNock's own Test-2 table shows Strata "Cache Hits: 0 (Fresh prefill)" — the compared run was a fresh request, not a resumed session. Honest T8 = measure the existing reuse, add persistence across restarts, keep the common prefix on divergence (current code resets fully). |
| 5 | "8,192 budget, likely based on free system RAM at load" | **Unverified hypothesis** | Runtime identity/version unconfirmed; "Response hit the Max Tokens limit." is desktop-runtime wording. Also "macOS 26 / Sequoia" is internally inconsistent (26 is Tahoe; Strata benches recorded macOS 26.6.2). Needs the runtime name + version or stays hedged. |
| 6 | MTP as the decode-speed explanation | **Walked back upstream; corroborated** | llama.cpp Qwen3.x MTP PRs are unmerged (#19937 closed unmerged; #28051 closed not_planned, 2026-10). Decode physics: 100 GB/s × 1.0–1.2 GB/token (3.1B active @ ~2.5–3.0 bpw) → ~86–103 tok/s ceiling; 31.2 tok/s ≈ 30–36% bus efficiency — plausible with kernel efficiency alone. Remaining check: MTP support in the actual engine build used. |
| 7 | Strata "~25 tok/s prefill" / "~10× gap" | **Stale baseline** | Bringup token-by-token number. Current all-levers prefill is unrecorded — §10 explicitly skipped the hours-class `q36_prefill_bench.py` matrix; the recorded pre-lever matrix (T3) reads 2K: 14.7 → 22.3 tok/s (chunk 512), 8K: 10.0 → 12.7. The real gap vs Unsloth's 263.6 tok/s must be re-measured before any multiple is claimed. |
| 8 | "20,000+ dispatches per chunk" | **Direction right, count unverified** | The cited code quote (per-row `push_qsa_attention`, `q36_metal.cpp` L1274–1278) is accurate. Routed experts run `push_c_lpr8` per (token, expert) entry — the true count needs instrumentation; do not publish a count without one. |
| 9 | "GQA fold (Eliminates 8x KV bandwidth)" | **Assumption** | Roadmap T6 explicitly says the factor is the model's H/HKV, "to be read from the geometry, not assumed"; T6 kernels are built and host-parity green with the M2 measurement **pending** — the largest built-but-unmeasured lever, missing from Phase 2's ordering. |
| 10 | "40 layers" | **Minor discrepancy** | Recorded: 41 layers (31 GDN + 10 QSA, `docs/QWEN36_METAL.md` §1) + the `blk.40` MTP draft block. |
| 11 | "14+ custom `.metal` kernels" | **Undercount** | `metal/kernels/q36.metal` alone defines 38 `kernel void k_` functions (plus q36_dense, qsa*, gdn_prompt). Technically true, strangely modest. |
| 12 | "Unsloth's native Metal implementation", "batched SIMD-group matrix multiply" | **Mischaracterized hypothesis** | The engine is llama.cpp's Metal backend (Unsloth ships the quant; the shell is a desktop runtime or an `unslothai/llama.cpp` build). llama.cpp Metal does batch prefill, flash-attention and sorted MoE GEMM, but the specific mechanism attribution is unverified — verify against `ggml-metal` and the `unslothai` fork before writing. |
| 13 | Upstream verdict quote ("The Mac engine does not run this model") | **Verified** | `docs/QWEN36.md:19`. |
| 14 | T9 target "150–200+ tok/s"; hand-off §4's "1,500–3,000+ tok/s" | **Unmeasured projections; the §4 one is unphysical** | M2 GPU ≈ 3.6 TFLOPS fp32; Unsloth's 263.6 tok/s ≈ 2 × 3.1B × 263.6 ≈ 1.6 TFLOPS ≈ 45% of peak. 1,500+ tok/s is impossible on this hardware. Targets must come from the measured ≥5x bar, never from prose. |
| 15 | 263.6 tok/s prefill (5,862 / 22.24 s), 23.8 tok/s sustained decode | **Verified arithmetic, uninstrumented provenance** | Screenshots only; keep labeled as such, and record the exact runtime/build in the review. |

### B. Mechanism analysis (drafts to expand in the review)

- **Why Unsloth prefills faster:** whole-ubatch GEMM kernels (one dispatch per matrix per ubatch), fused dequant+matmul Metal kernels, flash-attention-style chunk attention, sorted-batch MoE, and a mature command-buffer pipeline. Strata's chunk path still dispatches attention per-row (parity decision `02d7aeec`) and routed experts per (token, expert) GEMV — Strata's own T3 measurement explains why its chunking alone didn't win: at depth, KV re-reads dominate (every query head re-reads the same cells), which is the T6 lever, not the batch lever.
- **What Strata has that they don't (verified):** split-K attention past the 8k threadgroup-memory ceiling with auto-engage; the startup working-set refusal with override; `--kv-f16` (0.34 → 0.17 GB @ 8k, 1.34 → 0.67 GB @ 32k, measured §9); an in-tree MTP implementation with an honest measured **negative** verdict on M2 (5.0–11.1 vs 17.5–21.4 tok/s base — accept ~15–25%, window-dominated); the 38-stage bit-parity harness culture; byte-identical defaults; the WY parallel scan and the MPP matrix-unit GEMM donor (`dense_mm.metal` → `q36_dense.metal`).
- **Combined implementation is feasible (answer: yes).** Memory math on 24 GB: 11.4 GB resident weights + 0.67 GB KV (f16 @ 32k) + scratch (~59 MB WY @ chunk 512, ~40–80 MB MMA arena) + app → ~12.5–13 GB working set, leaving ~10 GB for Chrome/OS — no "reaming". The prefill gap is dispatch structure (T9/T10), not memory; the deep-context decode gap is T6's pending measurement (T11's ≥6 tok/s @ 16k gate).

### C. Parity-contract resolution for T9 (the key design decision)

T2 deliberately forced chunk attention onto the decode path's per-row dispatch sequence for ladder token-identity; T9's fused flash-attention undoes that by design (online-softmax reassociation changes the accumulation order). The contract therefore moves down a level, following two in-repo precedents:
- the CUDA engine's chunked prefill (KL/top-1 methodology, `docs/QWEN36.md`);
- the MMA knob's rel-bound envelope (1e-3) + ladder token-identity (`docs/QWEN36_METAL.md` §10).

Gate set for T9 (and T10, same pattern): opt-in knob (`STRATA_Q36M_ATTN_FLASH=1` pattern, read-once-per-process), rel-bound envelope, 10-prompt greedy ladder token-identity (128-token), byte-identical no-flag default, and the measured ≥5x-on-every-size bar before any default flip.

## Gotchas & Learnings for Future Agents

- The NockNock article's walk-back commit is `b7806f1` (2026-10-19); compare against it before re-flagging fixed claims. `git log` on that file is the fastest way to see what was retracted.
- Strata's measured record lives in `docs/QWEN36_METAL.md` §6–§10 and `bench/results/` (`2026-10-18-m2-q36-prefill` holds the pre-lever matrix). Any speedup number must be traceable to a doc § + build + date.
- `tools/qwen35/q36_prefill_bench.py` is the hours-class re-baseline instrument; `q36_solo_gate.py` / `q36_chunk_parity` are the parity gates; §6 and §9 record the exact ready-to-run commands.
- The implementation sandbox is Linux — no Metal runtime. Deliver measurements as commands + expected-metric tables, and label everything unrun "pending M2 run" (the `docs/COMMUNITY_BENCHMARKS.md` convention applies to user-run numbers).
- GitHub API search via the fetch tool works for issue/PR provenance (no auth needed for public repos); commit diffs come from `<commit>.patch`.
- Env-knob pattern used throughout the engine: `static const bool v = env_flag("STRATA_Q36M_...");` read once per process so MTP verify windows never mix paths — T9/T10 knobs must follow it.
