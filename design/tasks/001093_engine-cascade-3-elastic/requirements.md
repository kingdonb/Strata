# Requirements: Cascade-3 Elastic Quantized KV Cache (Q8/FP8, 512K Context)

## Problem (measured / read on main)

`strata-cascade3 --serve` allocates the GPU KV cache **flat and upfront** at `--ctx`
(`engine/src/cascade3/gpu/c3_gpu_engine.cu` L1437-1439: `d_kv_` = `slots × 6 layers × 2 (K,V) ×
2 KV heads × kv_capacity × 128 × 2 B`; pool sizing in `c3_main.cpp` `compute_resident_slots`
L2894 subtracts the **full-ceiling** KV before counting expert slots):

| ctx per slot (n_slots=1) | BF16 KV today | Q8/FP8 KV (this task) | VRAM freed for Q4G32 experts (5.35 MiB each) |
|---|---|---|---|
| 16K tier (elastic start) | 96 MiB | 48.8 MiB | — |
| 128K (`--ctx 131072`, today's default) | **0.75 GiB** | 0.381 GiB | 0.37 GiB ≈ +70 experts |
| 256K | 1.5 GiB | 0.762 GiB | 0.75 GiB ≈ +141 experts |
| 512K | 3 GiB | 1.52 GiB | — (bf16 impossible) |

Per-slot numbers from the code's own constants: `KV_BYTES_PER_TOKEN = 6144`
(`plan/c3_memory_plan.hpp` L100-101; `docs/CASCADE3.md` L28 "About 6 KiB per token in BF16",
L265 "KV 0.75 GiB" at full 131,072 — matches the plan line). Q8/FP8 = 24 planes × (128 B data
+ 2 B scale) = **3,120 B/token** (0.508×).

Consequences on chudmax (RTX 5060 Ti 16 GB) and the Helix RTX 4000 SFF Ada:

- A typical 8K-32K chat pays the full 128K KV cost: **~0.7 GiB of VRAM sits idle** instead of
  hosting ~130 routed experts (the difference between the shipped 131072-token BF16 allocation
  and a 16K-token quantized tier).
- Context above 128K is refused (`--ctx` clamps to `cfg.context_length = 131072`,
  `c3_main.cpp` L2018-2021) — yet nothing in the architecture needs that ceiling: the 6
  attention layers are NoPE (no positional encoding, `docs/CASCADE3.md` L70) and the 23
  Mamba-2 mixers are a pure recurrence. The ceiling is purely the flat-allocation cost.
- Cascade-3 is the highest-ROI KV-quant target in the fleet: 6 attention layers × 2 KV heads
  means the cache is small enough to quantize with two kernels, and the freed VRAM buys whole
  resident experts at 5.35 MiB each.

Dependency notes: the host-RAM conversation snapshot cache (`c3_host_snap_cache.hpp`, PR #148)
stores `kv_pos × KV_BYTES_PER_TOKEN` raw plane bytes — its byte rate and dtype tag must follow
the active KV dtype. PR #147 (fused RMSNorm + batched MoE decode) is already merged; this task
does not touch that code.

## User Stories

1. **Typical chats get more resident experts.** A user chatting at 8K-32K tokens on a 16 GB
   card gets the VRAM the flat 128K BF16 KV allocation was wasting turned into resident
   Q4G32 experts (about +130 on the startup plan line) — fewer PCIe expert streams per token.
2. **Long prompts don't blow up the budget.** When a conversation grows past the current KV
   tier, the engine evicts the tail expert-pool slots cleanly, grows the KV tier
   (16K → 32K → 64K → …), and keeps the conversation state — no dropped context, no restart.
3. **512K context becomes servable.** With Q8/FP8 KV, `--ctx 524288` costs 1.52 GiB per slot
   and fits a 16 GB card with ~2,300 experts resident; today it is clamped away at 131072.
4. **The exact path stays exact.** `--kv-dtype bf16` (the default this task) is byte-for-byte
   today's behavior — same kernels, same allocations, same outputs.
5. **Snapshots survive the new dtypes.** A host-RAM snapshot saved under q8 restores under q8;
   the snapshot byte bookkeeping uses the active per-token rate, not a hardcoded 6144.

## Acceptance Criteria

**Correctness (must all hold):**
- [ ] The BF16 path is untouched: existing ctest parity binaries
      (`c3_gpu_attn_prefill_cuda_test`, `c3_gpu_sample_cuda_test`, `c3_gpu_moe_batch_cuda_test`,
      `c3_attn_*` CPU tests) pass unchanged; the bf16 kernels' source is not edited.
- [ ] Quantized-KV GPU parity vs BF16-KV attention on synthetic caches, per dtype (q8, fp8),
      at cache lengths 4K, 8K, 16K, 32K: cosine ≥ 0.999 (q8) / ≥ 0.995 (fp8) and max abs diff
      within the quantization envelope; both the decode (split-K) and prefill (tiled) kernels,
      plus the append path. Runs as a card-skipping ctest binary; verified once on the Helix
      RTX 4000 SFF Ada (sm_89).
- [ ] KV quant/dequant CPU unit tests: q8 row round-trip error ≤ 1/127 of the row max; fp8
      (E4M3FN) decode matches the pinned bit-math spec exactly on a value sweep; byte geometry
      pinned (3,120 B/token; plane data rows 128 B, scale rows 2 B).
- [ ] Elastic tier math unit-tested: ladder 16K→32K→64K→128K→256K→512K, next-tier clamp at the
      ceiling, plan bytes at the initial tier, expert-count deltas.
- [ ] Growth never loses state: a GPU test grows a slot past a tier boundary mid-conversation
      and the continued decode matches an un-grown run bit-for-bit; growth past `--ctx`
      still fails cleanly (today's "slot is full" error); `restore_slot_kv_prefix` grows
      first when the snapshot's `kv_pos` exceeds the current tier.
- [ ] Host snap cache: `C3HostSnap` carries the KV dtype; byte functions take the active rate;
      a dtype-mismatched snapshot is never restored (lookup treats it as a miss).
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] CUDA 13.0.2 Docker compile at sm_89 and sm_120, `-Wall -Wextra`, 0 warnings; ptxas
      reports 0 spill for every new/modified kernel (both tile heights where templated).
- [ ] All cascade3 standalone CTest suites pass (plan, quant, gpu, attn, snap cache) — no
      `tools/check --only py-tests` (per project rules).

**Memory (must hold):**
- [ ] `vram_bytes_allocated()` at `--kv-dtype q8 --elastic-kv on --ctx 131072` shows the
      initial-tier KV (~49 MiB) and the enlarged pool; the startup PLAN line reports the tier,
      ceiling and pool delta; static bf16 at the same flags shows today's numbers.

**Performance (measured on chudmax, same-day ABBA, decode + prefill both reported):**
- [ ] q8 vs bf16 at 8K/32K context: decode tok/s and chunk prefill tok/s measured; the KV-read
      bandwidth halves by construction — the report shows the net effect including the
      dequant ALU cost. No claim published without the measurement.
- [ ] Growth cost measured once: the pause at a tier crossing (pool re-stream amortized over
      the following chunks), reported as ms per crossing.

**Docs:**
- [ ] `docs/CASCADE3.md`: flag table (`--kv-dtype`, `--elastic-kv`), the tier table, the
      changed "Plan KV for the full 131072 tokens up front" note (L140), snapshot bytes.

## Non-Goals

- No CPU-backend KV quantization (the CPU engine's `C3KVCache` stays F32/BF16).
- No Python control-plane changes (`strata_control/cascade3_fit.py` keeps planning the static
  BF16 default until the engine default flips — follow-up).
- No VRAM-prefix-ring changes (ring entries hold Mamba-2 device states + `kv_pos` ints, not
  KV bytes).
- No benchmark sweeps on Helix (one parity/smoke run only; official numbers on chudmax).

## Open Questions

1. **Baseline arithmetic of the request's numbers.** The request cites "~1.5 GiB @ 128K",
   "~3.0 GiB @ 256K", "~560 evicted experts", "+220 experts" — exactly 2× the per-slot code
   math (0.75 GiB @ 128K, 1.5 GiB @ 256K; the plan line and `docs/CASCADE3.md` agree). Consistent
   with `n_slots=2` (the default is 1) or a K/V double-count. Should the headline targets be
   pinned against `--slots 2` chudmax runs, or re-derived per-slot (+130 at the 128K→16K-tier
   baseline, +263 vs a 256K BF16 baseline)? This spec uses the per-slot numbers.
2. **`--elastic-kv` flag shape:** tri-state `on|off|auto` (default `auto` = on at
   `--ctx ≥ 65536`) as specced, or a plain boolean that simply defaults on for large ctx?
3. **Default dtype flip:** the brief says "default q8 or fp8 opt-in → flip default once
   parity-verified". Proposed: this task ships default `bf16`; the flip to `q8` happens as a
   gated follow-up after chudmax live verification (per the wolf cadence rules, not a silent
   default change inside this PR). Confirm.
4. **Context ceiling:** raise `--ctx` acceptance to 524288 with a log note that 131072 is the
   trained context (NoPE + Mamba-2 are mechanically unbounded but output quality beyond 131072
   is unverified), or keep the 131072 clamp until a quality measurement exists? The task title
   promises 256K-512K, so the spec assumes the raised ceiling.
5. **FP8 scale granularity:** the brief's parenthetical says per-head scale for FP8; the spec
   proposes per-row scale for **both** q8 and fp8 (identical layout, one dequant path, uniform
   accuracy). Confirm per-row is acceptable for fp8.
