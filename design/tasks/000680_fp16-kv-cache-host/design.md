# Design: FP16 KV Cache — `--kv-f16` for the Qwen3.6 Metal Engine

## Context & resume point

Base: `main` — rebased onto the Draft-Vocab Subset Head merge (PR #9, `0042bda5`) before the Mac
round, per the user: the branch sat on `d4213b5b` while 000682 landed. One conflict, in `run()`'s
arg loop (both tickets added a branch at the same `else if` chain — `--draft-vocab` and `--kv-f16`
kept side by side) and the adjacent declaration line; everything else applied clean, docs included
(000682's write-up went into §7 as a subsection plus a new roadmap T4.5, so §9's numbering and the
T5 state paragraph were untouched). Linux syntax passes re-run on the combined tree: engine, harness,
compile test all clean. The two flags compose on independent axes (the reviewer's note): the head
GEMV slicing never touches the KV caches `--kv-f16` halves. The engine is `metal/src/engine/q36_metal.cpp`, the kernels `metal/kernels/q36.metal`
(compiled at run time from the source tree — `STRATA_METAL_KERNELS_DEFAULT`), the parity harness
`metal/tests/q36_chunk_parity.cpp`, the compile test `metal/tests/q36_compile_test.cpp`, the ladder
gates `tools/qwen35/q36_solo_gate.py` / `q36_cmp_gate.py`. Measured baselines to beat: KV cache
40,960 B/token fp32 (10 QSA layers × 2 (K,V) × HKV 2 × head_dim 256 × 4 B); docs §6's deep-decode
term and T6's pending numbers are not this task's to move.

## Key decisions

**A. One extra runtime compile, defines through the existing `prelude` hole.**
`mtl::Context::compile(files, prelude = "", fast_math = false)` (`metal/src/mtl_rt.h` L106) already
prepends a defines string before `#include <metal_stdlib>` — the mechanism the plan needs; no
build-system change. `Pipelines` gains `bool kv_f16`, `int lib_f16 = -1`, the seven f16 pipelines
and a `void init_kv_f16(mtl::Context& cx)` that runs `cx.compile({"quant.metal", "q36.metal"},
"#define STRATA_KV_F16 1\n")` and creates the seven pipelines from `lib_f16`. `run()` calls it
right after `pipes.init(cx)` and only when the flag is set — the same only-when-needed pattern as
`init_prompt`, so the no-flag startup does less, not more (the second `newLibraryWithSource` costs
~1–2 s, flag runs only). Everything else keeps today's pipelines from the default lib; only the
seven KV-kernel pipelines come from `lib_f16` — `k_attn_sk_merge` reads partials, not K/V, and
stays put.

**B. The kernel edit is one typedef plus explicit conversions at the load/store sites.**

```msl
#ifdef STRATA_KV_F16
typedef half KV_T;
#else
typedef float KV_T;
#endif
```

The seven kernels' `kc`/`vc` params become `device (const) KV_T*` (buffer indices and arity
unchanged — dispatch binds positionally into typeless buffers, so the engine's arg lists do not
move). Every load converts explicitly at the load site (`float(kp[i])` — an identity cast in the
default build), every store converts once (`dst[i] = (KV_T)v` — round-to-nearest-even for half);
the fp32 chains between are untouched. No vector loads of `kc`/`vc` exist (the only `float4` in
q36.metal is the gemv x-staging, L106), so the unpack is scalar everywhere. The seven:

| Kernel | K/V access |
|---|---|
| `k_attn_prep` (L305) | writes `kc`, `vc` (the RoPE'd K row, the V row) |
| `k_attn_prep_chunk` (L1323) | writes both, T rows at `pos0 + t` |
| `k_attn` (L366) | reads both (score loop, P·V loop) |
| `k_attn_sk_part` (L549) | reads both |
| `k_attn_gqa_part` (L655) | reads `kc` (scores to the scratch) |
| `k_attn_gqa_merge` (L695) | reads `vc` |
| `k_attn_sk_part_gqa` (L753) | reads both (`k_attn_sk_merge` unchanged) |

The MSL enum-not-constexpr rule (docs §6) still applies to anything added near the program-scope
constants. MSL cannot be checked on Linux — the Mac compile test is the check.

**C. Selection: the variant table grows a second axis, all through the shared helpers.**
`push_qsa_attention` (`q36_metal.cpp` L380) already resolves {plain, split-K, GQA-fold, SK+GQA} ×
n_pos at the point of use for every caller — decode rows, chunk rows, MTP draft rows, MTP verify
windows. The f16 flag adds the second axis: when `pipes.kv_f16`, the four reader variants come from
the f16 pipelines. The three writer dispatch sites pick `p_attn_prep_f16` /
`p_attn_prep_c_f16` the same way: `forward_token` (~L599), `forward_prompt_chunk` (~L1049),
`push_mtp_block_row` (~L1361, the draft block's own cache `s.mtp_kc`/`s.mtp_vc`); the MTP verify
window rides `forward_prompt_chunk`. `init_kv_f16` runs before `init_prompt` so the chunk writer's
f16 pipeline exists when `init_prompt` creates `p_attn_prep_c`.

**D. Memory: the allocations halve, the gate's counted term halves, the flagged `est` learns the
main-KV term, one print line.**
- `cache_bytes` at the layer loop (~L1900) and the MTP block (~L1920):
  `n_head_kv * ctx * head_dim * (kv_f16 ? 2 : 4)` — host code has no `half`; use the byte count
  with a comment. `reset()`'s memsets run on `b.bytes` and stay correct (zero bytes are zero half).
  The host never reads or writes KV values — memsets only — so nothing else moves.
- The refusal's `mtp_bytes` draft-cache term (~L1878) gets the same 2-or-4.
- **Measured finding**: the gate's `est = cx.allocated() + mtp_bytes + 0.25 GB` (~L1884) runs
  *before* the per-layer KV caches and S/conv states are allocated (the layer loop is ~L1896), and
  `cx.allocated()` is a running sum of actual allocations (`mtl_rt.mm` L190) — so the main KV term
  has never been counted, and docs §6's "weights + KV + SSM state + conv state + …" overstates
  what the gate computes. Not fixed for the default path (the fp32 refusal behavior is frozen);
  when `--kv-f16` is set, `est` adds the main-KV projection
  (`n_qsa * 2 * HKV * ctx * D * 2`, `n_qsa` counted via `is_qsa_layer` — flagged users get honest
  refusals; the refusal message prints the numbers and `STRATA_Q36M_MEM_OK=1` still overrides).
- One stderr line after the caches are up: the real bytes for the QSA layers + draft cache and the
  fp32 would-be, e.g. `--kv-f16: KV caches fp16: 10 QSA layers x 2 (K,V) x 2 KV heads x 32768 ctx x
  256 dims x 2 B = 0.67 GB (fp32: 1.34 GB); draft block 0.07 GB (fp32: 0.13 GB)`. This line is
  gate 5's measurement. (Draft numbers corrected during implementation: the example first written
  here — 0.03/0.07 GB — was half the true values; 2 × HKV 2 × 32768 × 256 × 2 B = 67.1 MB f16.)

**E. The harness grows an f16 mode and one cross stage.**
`STRATA_Q36M_KV_F16=1` makes `q36_chunk_parity` compile both libs and route the attention stages'
pipelines from `lib_f16` (`p_prep`, `p_prep_c`, `p_sk_part`; `p_sk_merge` from the default lib —
same source, float partials). Every existing check must stay OK in this mode: stage 12's
decode-vs-chunk writer pair and stage 13's split-K row-form pair both round identically on both
sides. Two mechanical adaptations: stage 12's `kc1/kc2/vc1/vc2` buffers are half-sized (2 B/elem)
and compared byte-wise (the float `check()` would misread halves); stage 13's `kc`/`vc` seeds go
through the float→half rounding once so both row forms read identical halves (att outputs stay
float; `check()` unchanged). The new stage (f16 mode only, 39th line): on a cache seeded with
half-exact values, `k_attn` and the split-K pair produce **bit-identical** outputs from both libs —
the decisive "only storage changed" proof — plus a random-cache run whose rel-L1 is printed and
bounded at 1e-3 (the CUDA qsa_parity FP16 precedent). Default mode: untouched, 38/38, zero new
startup cost.

**F. Docs.**
`docs/QWEN36_METAL.md` gets §9 (after §8, which ends "Measured on the M2: pending" at ~L390): the
flag, the two-lib mechanism, the 7-kernel table, the memory table (8K/32K/64K, exact B and GB,
fp32 vs f16, the M2 allocation-line numbers + date), the text difference (the ladder's
first-divergence positions + the cross stage's rel-L1), the interaction notes (works with
`--prefill`/`--mtp`/both attention knobs; the draft cache halves; the flagged `est` term), the
gates as commands, and the ready-to-run (not-run) speed A/B command. Edits: §3.3's concession notes
the flag; §4's Priority 4 gets "(delivered — §9, FP16 only, opt-in)"; §6's memory-gate bullet is
rewritten to what the gate computes (and what it still omits on the fp32 path). Roadmap T5 gets
its state paragraph: KV half green with the numbers; sampling profile deferred (its ≥2 ms gate and
fixed-seed parity gate move with it); the hours-class benchmark matrix deliberately deferred until
the dimensional-improvement showcase.

**G. Mac rounds.** One round is expected: build, then gates 1–7 in order, paste the console blocks.
Failure tree: the cross stage's bit-diff ⇒ a broken fp32 chain in one reader (compare against the
host-sim structure, do not "fix" by reordering); ladder divergence at position 0–1 with garbage ⇒
a half cache met an fp32 pipeline (a missed selection site — sweep the three writer sites and
`push_qsa_attention`); the f16 mode failing only non-attention stages ⇒ the define leaked outside
the KV kernels; the compile test failing on a missing pipeline ⇒ name/define mismatch. Never mix
the two libs' pipelines for one cache: same arity, different pointee type — nothing in the dispatch
plumbing can catch it, the gates are the catch. Stale-binary hazard as in T2: a failed build that
leaves the old binary + fresh MSL under-binds; fix build errors before reading any run.

**Mac round 1 (2026-10-19)**: gate 1 failed exactly in the predicted class — an MSL type error the
Linux check cannot see: `k_attn`'s local `device const float* kp = kc + ...` no longer type-checks
once `kc` is `KV_T*` (the load site was wrapped; the pointer declaration was missed). Fixed
(`5bcf2485`) after a full audit of every `kc`/`vc` touchpoint — the seven kernels' params, the four
derived `kp`/`vp` locals, and the load/store conversions; that was the only mixed-type site left.
No rebuild is needed for a `q36.metal`-only fix (the MSL is runtime-compiled from the source tree),
so the rerun of gate 1 starts directly at the compile test.

**Mac round 2 (2026-10-19, same day)**: every gate green — gate 1's f16 lib creates its seven
pipelines; parity all-OK both modes with the cross stage's rel-L1 at **1.75e-4** (bound 1e-3) and
the half-exact cross bit-identical on both kernel pairs; the byte-identical proof 10/10 against the
pre-change base json; the flagged pair 10/10 (deterministic); the fp32-vs-f16 text difference is
mild — 7 of 10 prompts fully token-identical, the three divergent ones first differing at generated
tokens 100/69/46 (p00/p01/p03), never at token 0; the KV lines match the arithmetic exactly
(0.17/0.67 GB f16 at 8K/32K, fp32 would-be 0.34/1.34); SK/GQA/MTP cross-checks and the
`--mtp 2 --kv-f16 --draft-vocab 8192` triple all 10/10 — twice self-identical and 10/10 vs the
plain flagged run. Numbers recorded in docs/QWEN36_METAL.md §9 and the roadmap T5 state.

## What success looks like

```
$ cmake --build build-metal && ./build-metal/q36_compile_test
  ... pipeline k_attn_prep created ... (f16 lib) ...
  all q36 pipelines created
$ ./build-metal/q36_chunk_parity
  ... 38 stages OK ... all stages bit-identical          # exit 0
$ STRATA_Q36M_KV_F16=1 ./build-metal/q36_chunk_parity
  ... 38 stages OK ... kv f16 cross OK ...               # exit 0
$ python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
    --args "--native $Q36_MODEL --ctx 4096" --out /tmp/q36-base2.json
$ python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-base.json /tmp/q36-base2.json
  identical: 10 of 10
$ python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
    --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-f16a.json   # twice, then cmp a-vs-b 10/10
# engine stderr, --ctx 32768 --kv-f16:
  strata metal q36: --kv-f16: KV caches fp16: ... 0.67 GB (fp32: 1.34 GB) ...
```

## Notes for the implementer

- The flag parse goes in the `run()` arg loop (ends ~L1624) as one more `else if`; unknown args
  fall through silently today, so nothing else to clean up. Print the house-style line when set.
- The f16 ladder's divergence-vs-fp32 is expected and wanted (rounding); what would be a bug is
  divergence at the very first tokens (garbage-class) or nondeterminism between two f16 runs.
- Keep the `(KV_T)` conversions at the site, not in helpers that could tempt a later reassociation;
  the parity contract is chain-by-chain, and the cross stage is what proves it held.
- The f16 lib compiles the same two source files, so a q36.metal syntax error under the define
  surfaces at engine startup (or the compile test) on the Mac, not in CI — run the compile test
  first on every Mac round.

## Implementation notes (added while implementing)

- The typedef went directly before `k_attn_prep` (the first KV kernel), not next to the SK_ enums —
  those live at ~L517, after `k_attn_prep`, and the typedef must precede all seven uses. Typedefs
  have no `enum`-vs-`constexpr` problem; the note applies only to new numeric constants.
- Both prep kernels built their store target as `device float* dst = isq ? q + ... : kc + ...` —
  under the define that ternary mixes `float*` and `half*` (a type error), so the store became an
  `if (isq) q[...] = v; else kc[...] = (KV_T)v;` inside the same loop. Same math, same values.
- The split-K kernels' local `kp`/`vp` pointers are `KV_T*` now; every read site got the explicit
  `float(...)` wrap so the fp32 chain is visible in the source.
- The harness reuses `ref::f32_to_f16` / `ref::f16_to_f32` (ref_quant.h, already an include) for the
  round-trip seeding — no new converter written. Gotcha: `mtl::Buffer::as<T>()` returns `T*` (so
  `as<float>()[i]`, not `as<float*>()[i]`); the first draft hit this and the Linux syntax pass caught it.
- Linux static checking that works: `g++ -fsyntax-only -Imetal/src -Iinclude -Ithird_party/ggml
  -std=c++17 <file>` — clean on the engine and both tests (mtl_rt.h is plain C++; the ObjC lives in
  mtl_rt.mm). MSL itself still only checks on the Mac (gate 1).
- Spec-doc arithmetic correction found while writing §9: the draft-cache example numbers in design D
  and requirements gate 5 were half the true values (they read 67.1/33.5 MB fp32→f16 at 32K; the true
  pair is 134.2/67.1 MB — `2 × HKV 2 × ctx × D × B`). Both docs corrected with the note; the main-KV
  numbers were right all along.
- The KV stderr line format (implemented): `strata metal q36: --kv-f16: KV caches fp16: 10 QSA
  layers x 2 (K,V) x 2 KV heads x 32768 ctx x 256 dims x 2 B = 0.67 GB (fp32: 1.34 GB)[; draft
  block 0.07 GB (fp32: 0.13 GB)]` — HKV is printed explicitly (the design's example sketch omitted
  it).
- Handoff note for cloned runs: the user's shell (zsh) chokes on inline `#` comments in pasted
  command blocks — gate lists for Mac rounds go to the user as bare commands with the explanation
  in prose between blocks, not as trailing comments.
