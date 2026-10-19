# Requirements: FP16 KV Cache — `--kv-f16` for the Qwen3.6 Metal Engine

## Background

The card ("FP16 KV Cache & Host Sampling Profiling", spt_01m569y68yct2qg82awtcc2ngv) is roadmap T5
(`docs/QWEN36_METAL_ROADMAP.md`) as pasted — its text mixes in the T7 block (T7's slug/branch line
and gates rode along; see Open Questions 5). After the scoping conversation, this task is **the KV
half only**:

- **In this task**: the opt-in `--kv-f16` flag — the Metal engine's QSA-layer KV caches store K and
  V as fp16, the attention kernels unpack to fp32 in registers, the memory math and docs follow.
- **De-scoped (user decision, this session)**: the host-sampling profile and the conditional GPU
  argmax / top-k prefilter. They keep the roadmap's own gate (profile first; prefilter only at
  ≥2 ms/token, RNG stream and chosen tokens preserved) and move to their own ticket.

**The problem.** The Metal engine keeps every QSA layer's KV cache in fp32. The geometry is read
from the GGUF, never assumed (docs/QWEN36_METAL.md §8): 10 full-attention layers, 16 query heads
sharing 2 KV heads (HKV = 2), head_dim 256. Per generated token that is
10 layers × 2 (K,V) × 2 heads × 256 dims × 4 B = **40,960 B ≈ 40 KB/token** — 0.34 GB at an 8K
context, 1.34 GB at 32K, 2.68 GB at 64K, resident for the whole run in unified memory that the
expert cache and weights also need. It is Priority 4 of docs/QWEN36_METAL.md §4 and the §3.3
concession ("KV cache and activations use 2x the memory compared to FP16/BF16").

**The fix.** Store `kc`/`vc` as fp16 (`half`), unpack to fp32 at the load site inside the kernels;
every dot product, softmax and P·V chain keeps its exact fp32 arithmetic. Storage and the memory
traffic it drives halve: **20,480 B/token** (0.67 GB at 32K). The MTP draft block's own KV cache
(it is a full-attention layer, `s.mtp_kc`/`s.mtp_vc`) halves with it. Precedent: the main CUDA
engine's QSA KV pools are already fp16 by default (`include/strata/kernels/kv_q8.hpp`: "The FP16 KV
pools cost 2 x 12,288 bytes per token over the 12 QSA layers"); the CUDA q36 engine
(`src/qwen35/q36_engine.cu`) keeps fp32 KV — its fp16 use is scratch conversion for GEMMs — so this
flag is Metal-only and touches no shared headers.

**FP16, not BF16 (user-confirmed).** MSL has a native `half`; BF16 would need manual
bit-twiddling in every kernel for a range win this model does not need (K and V are norm-scaled,
|x| ≈ O(1)), and the rounding cost is measured and documented by this task's gates. BF16 stays a
possible follow-up if a measured need appears.

**Benchmarks (user directive, this session).** Benchmarks that take hours to run are skipped until
the dimensional improvements have a showcase moment. This task's speed A/B (the deep-decode
tok/s delta the halved KV traffic should buy) is therefore **documented as a ready-to-run command,
not a gate**. The gates below measure memory from the engine's own allocation lines and parity from
the standard short runs — minutes, not hours.

## User Stories

**US-1 — Long-context operator (on the M2).** As an operator reading long prompts on Apple
Silicon, I pass `--kv-f16` and the KV cache (plus the MTP draft cache) takes half the memory, so a
32K or 64K context that used to miss the working-set budget now fits, and the freed GB go back to
the expert cache.
- AC: with the flag, the engine prints the KV cache line with the real bytes (`--ctx 8192`: 0.17 GB,
  `--ctx 32768`: 0.67 GB over the 10 QSA layers; the fp32 would-be printed beside it), the run
  generates normally, and `--mtp 2 --kv-f16` halves the draft cache the same way.

**US-2 — Maintainer (default-path rule).** As a maintainer, I need the no-flag path byte-identical
to the last release — the project's opt-in rule — with the existing gates proving it, and the f16
path's rounding measured and documented rather than silently tolerated.
- AC: the base json from a no-flag run matches the pre-change build's base json 10/10
  (`q36_solo_gate.py` + `q36_cmp_gate.py`); `q36_chunk_parity` is 38/38 in its default mode.

**US-3 — Maintainer (f16 correctness).** As a maintainer, I need evidence that *only storage
changed*: the f16 kernels' arithmetic chains must be the default kernels' chains, and the f16
engine run must be deterministic.
- AC: in the parity harness's f16 mode, the f16 readers (`k_attn`, the split-K pair) produce
  **bit-identical** outputs to the default lib's kernels on a cache seeded with half-exact values;
  on random (non-representable) caches the measured rel-L1 is printed and stays within the 1e-3
  the CUDA qsa_parity harness uses for its FP16 paths (`src/kernels/qsa_parity.cpp`); two
  `--kv-f16` ladder runs are 10/10 identical to each other.

## Acceptance Gates

All measured on the M2 (macOS 26.6.2), same build, same day, the model file from §5
(`$Q36_MODEL`).

1. **Compile**: `./build-metal/q36_compile_test` green — now also compiles the
   `STRATA_KV_F16` library and creates the seven f16 pipelines (`k_attn_prep`, `k_attn`,
   `k_attn_sk_part`, `k_attn_gqa_part`, `k_attn_gqa_merge`, `k_attn_sk_part_gqa`,
   `k_attn_prep_chunk`).
2. **Parity harness, both modes**: `./build-metal/q36_chunk_parity` → 38/38 (the unchanged default
   gate); `STRATA_Q36M_KV_F16=1 ./build-metal/q36_chunk_parity` → all-OK (the same checks with the
   attention stages on half caches, plus the new cross stage from US-3).
3. **Default path byte-identical**: the no-flag base json vs the pre-change build's base json,
   10/10 (`q36_cmp_gate.py`).
4. **f16 ladder**: `--kv-f16` twice over the 10 parity prompts → 10/10 identical to each other
   (deterministic); the fp32-vs-f16 `q36_cmp_gate.py` first-difference positions recorded for §9
   (the documented text difference).
5. **Memory numbers**: the engine's KV line at `--ctx 8192` and `--ctx 32768` matches the
   arithmetic (20,480 B/token over the QSA layers; 0.17 GB / 0.67 GB; fp32 would-be 0.34 / 1.34 GB;
   the draft block's cache 134.2 MB fp32 → 67.1 MB f16 at 32K — corrected during implementation:
   the originally written 67.1/33.5 MB pair was half the true values, `2 × HKV × ctx × D × B` with
   HKV 2), written into docs/QWEN36_METAL.md §9 with hardware and date.
6. **Cross-checks under the flag** (each 10/10 self-identical twice — these catch a missed pipeline
   threading, the failure class where a half cache meets an fp32 pipeline and reads garbage):
   `STRATA_Q36M_ATTN_SK=1 --kv-f16`, `STRATA_Q36M_ATTN_GQA=1 --kv-f16`, `--mtp 2 --kv-f16`.
7. **Docs**: §9 added (the flag, the mechanism, the memory table, the text difference, the gates);
   §3.3 and §4's Priority 4 updated; §6's memory-gate wording corrected to what the gate computes;
   `docs/QWEN36_METAL_ROADMAP.md` T5 gets its state paragraph (KV half green; sampling profile
   deferred to its own ticket).

## Non-Goals

- The host-sampling profile and the GPU argmax/top-k prefilter — their own ticket, roadmap T5's
  second half, gates unchanged ("profile numbers measured; sampled parity with a fixed seed").
- BF16 storage. No default flip of `--kv-f16` (it can never be a default per the roadmap).
- No CUDA/HIP/SYCL file is touched, no shared header changes (the CUDA q36 engine keeps fp32 KV).
- No `setup.py` / config wiring for the flag (the T7 wrap-up owns config surfacing).
- No speed benchmark in this ticket: the deep-decode A/B command is documented in §9 as the
  ready-to-run follow-up; the full `q36_prefill_bench.py` matrix (the hours-class) is out.
- T6's pending M2 measurements (docs §8's "Measured: pending") stay T6's.
- Fixing the default path's pre-existing working-set `est` omission (see design D4) — the fp32
  refusal behavior is frozen; only the flagged path counts the main KV term.

## Constraints

- Sandbox is Linux: nothing Metal compiles or runs here. Every push to the task branch ends with
  the M2 build (`cmake --build build-metal`) + gate list and a request for pasted console blocks.
  Host C++ gets a `g++ -fsyntax-only` pass where headers allow; MSL is checked only by the Mac
  compile test.
- One change per pull request (the contributing rule): kernels + engine + tests + docs for this one
  flag, nothing else. The default path must stay byte-identical — say how you checked (gate 3).
- Docs style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.

## Open Questions

1. **The flagged path's `est` gains the main-KV term (assumption — veto at review).** The startup
   refusal's `est` (`q36_metal.cpp` ~L1884) runs before the per-layer KV caches are allocated and
   has never counted them (the docs' §6 wording overstates; design D4 has the reading). This task
   adds the main-KV projection to `est` **only when `--kv-f16` is set** — the flag's whole point is
   fitting bigger contexts, so its refusals should count the thing it halves. Default-path refusal
   behavior stays byte-identical. If you'd rather leave `est` untouched entirely and only print the
   KV line, say so before Step 2 lands.
2. **Harness knob is an env var** (`STRATA_Q36M_KV_F16=1`, the `STRATA_Q36M_*` pattern), not argv —
   `q36_chunk_parity` takes no arguments today.
3. **f16-mode stage count**: the same 38 checks (stages 12–13 adapted to half-sized cache buffers)
   plus one new cross stage → 39 lines in f16 mode, 38 in default mode. Flag if you want the cross
   stage named differently or counted differently.
4. **The cross stage covers `k_attn` and the split-K pair** (the harness plumbing for both exists).
   The GQA-folded trio's f16 unpack rides the identical two-line edit and is covered engine-level
   by gate 6's knob cross-checks; staging the folded kernels f32-vs-f16 would need new harness
   plumbing for pipelines T6 deliberately left to the host-sim + ladder gates.
5. **The card text is a mangled paste** (T5's scope + T7's slug/branch `000681_qwen36-upstream-batch-pr`,
   T7's gates; T5's own roadmap gates dropped). This task's branch is `feature/000680-fp16-kv-cache`
   (base: `main`); the sampling half gets its own card. Correct the card's slug/branch field at
   review if the board should carry this task's real branch.
