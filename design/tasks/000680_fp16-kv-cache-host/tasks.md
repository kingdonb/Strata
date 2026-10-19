# Implementation Tasks: FP16 KV Cache — `--kv-f16` for the Qwen3.6 Metal Engine

Branch: `feature/000680-fp16-kv-cache` (base: `main` at `d4213b5b`). One change per PR:
kernels + engine + tests + docs for this one flag. Sandbox is Linux — steps 1–5 get whatever
static checking the headers allow (`g++ -fsyntax-only` where it applies); every gate runs on the
M2 (step 6).

## Step 1 — The kernels (`metal/kernels/q36.metal`)

- [x] The `STRATA_KV_F16` typedef block (`KV_T` = `half` / `float`) near the program-scope
      constants (`enum`, not `constexpr` — docs §6's MSL note) — placed directly before `k_attn_prep`
      (the first KV kernel; the SK_ enums live later in the file, after the split-K preamble)
- [x] The seven kernels' `kc`/`vc` params → `device (const) KV_T*` (indices/arity unchanged):
      `k_attn_prep` (L305), `k_attn` (L366), `k_attn_sk_part` (L549), `k_attn_gqa_part` (L655),
      `k_attn_gqa_merge` (L695), `k_attn_sk_part_gqa` (L753), `k_attn_prep_chunk` (L1323)
- [x] Loads convert at the load site (`float(kp[i])`), stores once (`(KV_T)v`); the fp32 chains
      between untouched; no other kernel's params change; no vectorization introduced.  One forced
      structural note: both prep kernels built their store target as a ternary over `q` and `kc`
      (`device float* dst = isq ? q + ... : kc + ...`) — under the define that ternary mixes `float*`
      and `half*`, so the store became an `if (isq) q[...] = v; else kc[...] = (KV_T)v;` inside the
      same loop (same math, same values stored; the local `kp`/`vp` pointers in the split-K kernels
      are `KV_T*` now, their loads wrapped where read)
- Accept: the default build's source diff is casts-only (reviewable by eye); MSL checked on the
  Mac in step 6 (gate 1–2)

## Step 2 — The engine (`metal/src/engine/q36_metal.cpp`)

- [x] Arg loop (~L1585–1624): `else if (a == "--kv-f16")` → `kv_f16`, + the house-style stderr line
- [x] `Pipelines`: `kv_f16`, `lib_f16`, the seven f16 pipeline members, `init_kv_f16(cx)` —
      `cx.compile({"quant.metal", "q36.metal"}, "#define STRATA_KV_F16 1\n")` + the seven
      `cx.pipeline(lib_f16, ...)`; called from `run()` right after `pipes.init(cx)`, flag-gated,
      before `init_prompt`
- [x] Selection: `push_qsa_attention`'s four reader variants × f16; the three writer sites
      (`forward_token` ~L599, `forward_prompt_chunk` ~L1049, `push_mtp_block_row` ~L1361)
- [x] Allocation: `cache_bytes` at the layer loop (~L1900) and the MTP block (~L1920) use
      2-or-4 B/elem; `reset()` untouched (memsets on `b.bytes`)
- [x] The gate: `mtp_bytes`' draft term (~L1878) 2-or-4; when `kv_f16`, `est` += the main-KV
      projection (`n_qsa` via `is_qsa_layer`) — default path's `est` untouched (requirements OQ1)
- [x] The KV line after the caches are up (real bytes + fp32 would-be; the design's example)
- Accept: `g++ -fsyntax-only` where the headers allow — DONE: `g++ -fsyntax-only -Imetal/src -Iinclude
  -Ithird_party/ggml -std=c++17 metal/src/engine/q36_metal.cpp` exits 0 on Linux (mtl_rt.h is plain C++);
  the no-flag code path reads as today (every f16 reference is flag-gated)

## Step 3 — The compile test (`metal/tests/q36_compile_test.cpp`)

- [x] Compile the f16 lib (the prelude define) and create the seven f16 pipelines, printed like
      the rest
- Accept (M2): gate 1 — green, f16 pipelines listed (Linux: syntax pass only)

## Step 4 — The harness (`metal/tests/q36_chunk_parity.cpp`)

- [x] `STRATA_Q36M_KV_F16=1`: compile both libs; attention-stage pipelines from `lib_f16`
      (`p_prep`, `p_prep_c`, `p_sk_part`; `p_sk_merge` from the default lib)
- [x] Stage 12: half-sized `kc1/kc2/vc1/vc2` + byte-wise compare (`check_bytes`, new helper — the
      float `check()` would misread half pairs as one float)
- [x] Stage 13: `kc`/`vc` seeded through the float→half rounding once (`ref::f32_to_f16`, already
      linked into this harness); att compares unchanged
- [x] New cross stage (f16 mode only, the 39th line): half-exact cache → `k_attn` and the split-K
      pair bit-identical across libs (memcmp on the float outputs); random-cache rel-L1 printed,
      bounded 1e-3 — the qsa_parity metric `sum|a−b|/sum|a|`, max over both kernel pairs
- Accept (M2): gate 2 — default mode 38/38, f16 mode all-OK incl. the cross stage.  Linux notes:
  both test files syntax-pass with the same include set the engine needs; the seeding helpers are
  `ref::f32_to_f16`/`ref::f16_to_f32` (ref_quant.h, already a harness include)

## Step 5 — The docs

- [x] `docs/QWEN36_METAL.md`: new §9 (flag, mechanism, kernel table, memory table with the M2
      numbers + date, text difference, interactions, gates as commands, the not-run speed A/B
      command); §3.3 + §4 Priority 4 updates; §6's memory-gate bullet rewritten to what the gate
      computes
- [x] `docs/QWEN36_METAL_ROADMAP.md`: T5's state paragraph (KV half green, numbers, date; sampling
      half deferred with its gates; the hours-class matrix deferred to the showcase) — written with
      the code-side facts and explicit **pending** markers; the green marker + measured numbers are
      step 7's edit after the Mac round
- Accept: gates 5 and 7 (the numbers filled from step 6's run) — §9's measured slots are marked
      **pending** and listed as step-7 fills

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
