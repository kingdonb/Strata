# Implementation Tasks: FP16 KV Cache — `--kv-f16` for the Qwen3.6 Metal Engine

Branch: `feature/000680-fp16-kv-cache` (base: `main` at `d4213b5b`). One change per PR:
kernels + engine + tests + docs for this one flag. Sandbox is Linux — steps 1–5 get whatever
static checking the headers allow (`g++ -fsyntax-only` where it applies); every gate runs on the
M2 (step 6).

## Step 1 — The kernels (`metal/kernels/q36.metal`)

- [~] The `STRATA_KV_F16` typedef block (`KV_T` = `half` / `float`) near the program-scope
      constants (`enum`, not `constexpr` — docs §6's MSL note)
- [ ] The seven kernels' `kc`/`vc` params → `device (const) KV_T*` (indices/arity unchanged):
      `k_attn_prep` (L305), `k_attn` (L366), `k_attn_sk_part` (L549), `k_attn_gqa_part` (L655),
      `k_attn_gqa_merge` (L695), `k_attn_sk_part_gqa` (L753), `k_attn_prep_chunk` (L1323)
- [ ] Loads convert at the load site (`float(kp[i])`), stores once (`(KV_T)v`); the fp32 chains
      between untouched; no other kernel's params change; no vectorization introduced
- Accept: the default build's source diff is casts-only (reviewable by eye); MSL checked on the
  Mac in step 6 (gate 1–2)

## Step 2 — The engine (`metal/src/engine/q36_metal.cpp`)

- [ ] Arg loop (~L1585–1624): `else if (a == "--kv-f16")` → `kv_f16`, + the house-style stderr line
- [ ] `Pipelines`: `kv_f16`, `lib_f16`, the seven f16 pipeline members, `init_kv_f16(cx)` —
      `cx.compile({"quant.metal", "q36.metal"}, "#define STRATA_KV_F16 1\n")` + the seven
      `cx.pipeline(lib_f16, ...)`; called from `run()` right after `pipes.init(cx)`, flag-gated,
      before `init_prompt`
- [ ] Selection: `push_qsa_attention`'s four reader variants × f16; the three writer sites
      (`forward_token` ~L599, `forward_prompt_chunk` ~L1049, `push_mtp_block_row` ~L1361)
- [ ] Allocation: `cache_bytes` at the layer loop (~L1900) and the MTP block (~L1920) use
      2-or-4 B/elem; `reset()` untouched (memsets on `b.bytes`)
- [ ] The gate: `mtp_bytes`' draft term (~L1878) 2-or-4; when `kv_f16`, `est` += the main-KV
      projection (`n_qsa` via `is_qsa_layer`) — default path's `est` untouched (requirements OQ1)
- [ ] The KV line after the caches are up (real bytes + fp32 would-be; the design's example)
- Accept: `g++ -fsyntax-only` where the headers allow; the no-flag code path reads as today

## Step 3 — The compile test (`metal/tests/q36_compile_test.cpp`)

- [ ] Compile the f16 lib (the prelude define) and create the seven f16 pipelines, printed like
      the rest
- Accept (M2): gate 1 — green, f16 pipelines listed

## Step 4 — The harness (`metal/tests/q36_chunk_parity.cpp`)

- [ ] `STRATA_Q36M_KV_F16=1`: compile both libs; attention-stage pipelines from `lib_f16`
      (`p_prep`, `p_prep_c`, `p_sk_part`; `p_sk_merge` from the default lib)
- [ ] Stage 12: half-sized `kc1/kc2/vc1/vc2` + byte-wise compare
- [ ] Stage 13: `kc`/`vc` seeded through the float→half rounding once; att compares unchanged
- [ ] New cross stage (f16 mode only, the 39th line): half-exact cache → `k_attn` and the split-K
      pair bit-identical across libs; random-cache rel-L1 printed, bounded 1e-3
- Accept (M2): gate 2 — default mode 38/38, f16 mode all-OK incl. the cross stage

## Step 5 — The docs

- [ ] `docs/QWEN36_METAL.md`: new §9 (flag, mechanism, kernel table, memory table with the M2
      numbers + date, text difference, interactions, gates as commands, the not-run speed A/B
      command); §3.3 + §4 Priority 4 updates; §6's memory-gate bullet rewritten to what the gate
      computes
- [ ] `docs/QWEN36_METAL_ROADMAP.md`: T5's state paragraph (KV half green, numbers, date; sampling
      half deferred with its gates; the hours-class matrix deferred to the showcase)
- Accept: gates 5 and 7 (the numbers filled from step 6's run)

## Step 6 — Mac round (user runs; evidence pasted back)

Build first, then in order (fix build errors before interpreting anything — the stale-binary
hazard):

```bash
cmake --build build-metal && ./build-metal/q36_compile_test                 # gate 1
./build-metal/q36_chunk_parity                                              # gate 2, default 38/38
STRATA_Q36M_KV_F16=1 ./build-metal/q36_chunk_parity                         # gate 2, f16 mode + cross
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096" --out /tmp/q36-base2.json         # gate 3
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-base.json /tmp/q36-base2.json # 10/10 required
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-f16a.json   # gate 4, run a
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-f16b.json   # gate 4, run b
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-f16a.json /tmp/q36-f16b.json   # 10/10 (determinism)
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-base2.json /tmp/q36-f16a.json  # divergence positions -> §9
STRATA_Q36M_ATTN_SK=1 python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-skf16a.json     # gate 6, run a
STRATA_Q36M_ATTN_SK=1 python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-skf16b.json     # gate 6, run b
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-skf16a.json /tmp/q36-skf16b.json   # 10/10
STRATA_Q36M_ATTN_GQA=1 python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-gqaf16a.json    # gate 6, run a
STRATA_Q36M_ATTN_GQA=1 python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --kv-f16" --out /tmp/q36-gqaf16b.json    # gate 6, run b
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-gqaf16a.json /tmp/q36-gqaf16b.json # 10/10
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --mtp 2 --kv-f16" --out /tmp/q36-mtpf16a.json  # gate 6, run a
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 4096 --mtp 2 --kv-f16" --out /tmp/q36-mtpf16b.json  # gate 6, run b
python3 tools/qwen35/q36_cmp_gate.py /tmp/q36-mtpf16a.json /tmp/q36-mtpf16b.json       # 10/10
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 32768 --kv-f16" --out /tmp/q36-32kf16.json  # gate 5: the KV line
python3 tools/qwen35/q36_solo_gate.py --exe ./build-metal/strata \
  --args "--native $Q36_MODEL --ctx 8192 --kv-f16" --out /tmp/q36-8kf16.json    # gate 5: the KV line
```

Paste back: the compile test's pipeline list, both parity runs' tails, every cmp verdict, the two
KV lines, and the two cross-check self-consistency verdicts. `/tmp/q36-base.json` = the
pre-change build's base json (regenerate it first if the working tree moved).

## Step 7 — Land

- [ ] Fill §9's measured numbers (gates 5 + the divergence positions) and the roadmap T5 state
- [ ] PR `feature/000680-fp16-kv-cache` → `main`, description: what changes, what it leaves alone,
      the byte-identical proof (gate 3), the measured memory + rounding numbers
- [ ] Note for the board: the sampling half needs its own card (the ≥2 ms prefilter gate and the
      fixed-seed parity gate move with it); the card's slug/branch field still shows T7's paste
      (requirements OQ5)
