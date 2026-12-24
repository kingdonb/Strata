# Nemotron-Labs-Cascade-3 on the Wolf and `mbp.rtx` trains

**Shipped (2026-12-21):** `v0.2.36-mbp.rtx.8` and `v0.2.36-wolf.12` ship **`strata-cascade3 0.1.88.1`** (portable
multi-arch Linux x86_64 CUDA 13 `sm_75;80;86;89;120`), full `strata launch` integration, and the owner's public Q4G32
pack (`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`, 19.51 GiB `.c3q`, OpenMDW-1.1). Live measurements on
`chudmax` (RTX 5060 Ti 16 GB, PCIe Gen3 x8) are in the `0.1.88.1` shipping section below.

**The goal.** Serve `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` from a Wolf install on the `rtx` box (RTX 5060 Ti
16 GB, Intel i5-10400, 76 GB RAM), fast enough to be the everyday model for Hermes. Then add it to the Wolf
train's catalog ([WOLF.md](WOLF.md)).

The brief this follows was written on 2026-12-20 for ticket T-0056 in the owner's chudmax ticket repo
(`plans/prompt-strata-fork-nemotron-cascade-3.md` there). This page is the fork's working copy of it, with what a
reading of the source here added.

## Why this model

The two Wolf families both disappoint on that card (T-0056 has the numbers, measured on the `rtx` box,
2026-12-19/20):

- Inkling-2-Mini GSQ-RCO-IQ3_S decodes at 64-69 tok/s at small context. With 8 slots only 18,944 tokens of KV fit
  on the card, and a 107K-token conversation then decoded at 3.1 tok/s from host RAM.
- NemoChonk Ultra decodes at about 22 tok/s, Compact at 26-32 tok/s. Both wait on expert copies over the PCIe
  link, which this board runs at Gen3 x8 (6.5-7 GB/s under load).

Why Cascade 3 should do better here. This is arithmetic from its `config.json`, not a measurement:

- **Small KV.** Only 6 of 52 layers are attention, each with 2 KV heads of 128. About 6 KiB per token in BF16,
  about 0.75 GiB for 128K tokens.
- **Experts that may nearly fit.** About 29 B parameters of experts, roughly 13-17 GB at 3.5-4.5 bits per weight.
- **Fewer active parameters.** About 3 B per token, against NemoChonk's 7 B.
- **Small, fixed recurrent state.** About 2 MiB per Mamba layer in FP32, about 46 MiB per sequence at any length.

## Where the weights come from

NVIDIA (United States) made it. Its card says it is post-trained from
`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16`. The owner ruled it in on 2026-12-20. The fork brings it up
without waiting for upstream Strata, as it did for Qwen3.6
([WOLF.md](WOLF.md#weights-only-from-sources-the-owner-has-vetted)).

- **Who quantizes it is open, and non-blocking.** The fork has never quantized or trained a model; it serves
  weights from third parties. Either a quant from a source the owner has vetted, or the fork quantizes NVIDIA's
  BF16 files itself. The owner has not signed up for the second. First find out whether the node can do it and how
  long it would take. Only the 16 GB shipping pack (step 8) waits on this decision; the reference run and the
  BF16 bring-up (steps 1-6) go ahead meanwhile on NVIDIA's own files.
- A quant from a publisher the owner has not vetted is out, however convenient. Several community GGUFs exist;
  none is vetted today.
- Never the abliterated or "Heretic" variants.
- License: **OpenMDW-1.1** (`https://openmdw.ai/license/1-1/`), not Apache. The modeling code is Apache-2.0. The
  owner read the license and approved it on 2026-12-20.

## The architecture

`nemotron_h`, `NemotronHForCausalLM`. Facts from `config.json`, `modeling_nemotron_h.py`, `chat_template.jinja`
and the model card on Hugging Face, read 2026-12-20.

- **Layout.** 52 blocks set by `hybrid_override_pattern`
  `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`: 23 `M` (Mamba-2), 23 `E` (MoE), 6 `*` (attention).
  Hidden size 2688, vocabulary 131072, untied `lm_head`, final norm `backbone.norm_f`.
- **Every block** is pre-norm, `x + mixer(RMSNorm(x))`, eps 1e-5, with one mixer: Mamba, attention or MoE. One
  residual stream.
- **Mamba-2.**
  - 64 heads of dim 64 (inner width 4096), `n_groups` 8, state size 128, causal conv width 4 with bias, SiLU.
  - `in_proj` gives 10304 = 2x4096 + 2x8x128 + 64 channels: the gate `z`, `xBC` (conv width 6144) and `dt`.
  - `A = -exp(A_log)` per head, `dt = softplus(dt + dt_bias)`, a `D` skip per head.
  - Gated RMSNorm (`MambaRMSNormGated`), group size 512, gated by `z`, then `out_proj`.
  - Reference prefill: `mamba_chunk_scan_combined`, chunk 128. Reference decode: `selective_state_update`.
  - Per sequence: a conv state and an SSM state.
  - Tensors: `mixer.{in_proj,out_proj,conv1d,A_log,D,dt_bias,norm}`.
- **Attention.** 32 query heads, 2 KV heads (GQA), head dim 128, no biases, causal. **No positional encoding:**
  the rotary hook is a `TODO` in the modeling code, although `rope_theta` is in the config. Tensors
  `mixer.{q,k,v,o}_proj`.
- **MoE.**
  - 128 routed experts, 6 per token, plus one shared expert.
  - Non-gated experts: `down(relu(up(x))^2)`. Routed 2688→1856→2688; shared 2688→3712→2688.
  - Routing: `sigmoid(x @ gate.weight^T)` in FP32; top 6 by `scores + e_score_correction_bias`; weights are the
    chosen **unbiased** scores, normalized to sum 1, times `routed_scaling_factor` 2.5. `n_group` = `topk_group`
    = 1, so the group step does nothing.
  - Output: routed sum plus `shared_experts(x)`.
- **Tokens.** BOS 1, EOS `[2, 11]`, pad 0.
- **Chat template.** Reasoning in `<think>…</think>`, `enable_thinking` on by default, `truncate_history_thinking`.
  Tool calls `<tool_call>…</tool_call>` with `<function>` and `<parameter>` inside.
- **Sampling.** The model card's server example sets temperature 1.0, top_p 0.95 and no top_k (read 2026-12-23).
  Strata uses these when nobody names a value: not the request, not the Chat settings, not the run config. The
  releases up to `v0.2.38-mbp.rtx.1` used temperature 0.6 there, and called it the card's. To keep 0.6, put
  `"sampling": {"temperature": 0.6}` in the model's run config.
- **Weights.** BF16 safetensors, 13 shards, 6,243 tensors, under `backbone.layers.N.mixer.*`.

## What the fork has, from reading the source

Read on this branch, 2026-12-20. This is static reading, not a build or a run.

Confirmed:

- The NemoChonk engine is in `engine/src/nemochonk/`, with its configuration in `nc_config.hpp`. It reads a hybrid
  pattern string of `M`, `*`, `E` and `-`. It has NoPE attention, a squared-ReLU FFN, an MoE with one shared
  expert, sigmoid-plus-bias routing (`router_bias_in_score_space`), and the 16 GB plan with a VRAM expert pool and
  a pinned-RAM tier (`ncx/`).
- The vendored gguf-py (`engine/third_party/strata-gguf-py/gguf/constants.py`) names `nemotron_h`,
  `nemotron_h_moe` and `mamba2`, with tensor lists for each.
- No Mamba-2 scan exists in `engine/src`. The GDP code does have a Mamba-2 style gated RMSNorm followed by the
  output projection (`gdp_mamba2_gated_rmsnorm_wo` in `pack/nemochonk_gdp.cu`), which may be reusable.

Not in the brief, and they matter for the design:

- **NemoChonk has three residual streams** (hyper-connections: `num_residuals`, `wide_max_forget`,
  `nemochonk.hyper_connection.count`), mixed in `nc_engine.cu`. Cascade has one ordinary residual.
- **NemoChonk groups a mixer and the FFN after it into one block** (the pattern parser in `nc_config.hpp` turns
  `ME` into one block). Cascade's pattern parses that way too, but each of its letters is a block of its own with
  its own norm.
- **The GGUF loader accepts only `general.architecture = nemochonk`** and reads `nemochonk.*` keys.
- **The tokenizer is Mistral's Tekken** (`nc_tekken.hpp`). Cascade has its own tokenizer.
- **NemoChonk carries MTP and a DSA indexer**, which Cascade has none of.

So the plan is **a sibling engine that borrows NemoChonk's pieces** — decided 2026-12-20, in review — not a
Cascade mode inside NemoChonk: the evidence above says a mode would bend NemoChonk out of shape (three residual
streams against one, `ME` block merging against per-letter blocks, the Tekken tokenizer, the `nemochonk`-only
loader, the MTP and DSA baggage Cascade lacks). The sibling borrows the pieces that fit: the expert pool and its
plan, the squared-ReLU and routing kernels, and the server glue.

## The plan, in order

1. **A reference first.** Run the model once with `transformers` and the model's own modeling code on a short
   prompt. Save the token ids, the logits for the first positions and the hidden states of every layer. Every later
   step is checked against these. Keep the files out of the release and out of git.
2. **The input format.**
   - A: a `nemotron_h_moe` GGUF. Names and metadata are defined; likely the shortest path.
   - B: a `.strata` pack like NemoChonk's, which the expert pool may need for its exact-size slots.
   - Whose file it is follows the rule above: a vetted source, or our own quant if the owner chooses that. For
     correctness work before then, the engine can load NVIDIA's BF16 files directly, or a plain conversion of them
     with no quantization.
3. **The engine.** A sibling of NemoChonk — decided, see above: its own tree and binary, borrowing NemoChonk's
   expert pool and its plan, the squared-ReLU and routing kernels, and the server glue. It needs: a Mamba-2 block
   beside GDP; GQA with 2 KV heads and no indexer; plain up/down experts; unclamped squared ReLU; the routing
   above; one residual stream. Read the layout from the pattern string.
4. **The Mamba-2 layer.** Decode first (the one-token state update and the conv state shift). Then prefill: a
   plain sequential scan first, matched against the reference before anything faster; the chunk-128 SSD scan and
   the fused kernels come after it, as measured optimizations. Each step matches the reference hidden states to
   BF16 tolerance before the next. States are per slot: a conv state and an SSM state per Mamba layer per
   sequence (about 49 MiB per sequence in FP32), indexed by slot from the first version so parallel slots work,
   and counted in the context-fit math the way the KV is.
5. **Memory plan for 16 GB.** Trunk, the KV of the 6 attention layers, the Mamba states and as many experts as fit
   on the card; the rest in pinned RAM. Log the plan as `[ncx] PLAN` does, with the number of resident experts.
   Plan KV for the full 131072 tokens up front (static), or let `--elastic-kv` start it at a 16K tier and grow on
   demand (see the serving section below).
6. **Serving.** The chat template as shipped. `<think>` into the reasoning stream, as for NemoChonk
   (`serve/nemochonk_dialect.py` is the model to follow). Tool calls in the template's format. Stop on 2 and 11.
7. **Correctness gates before any release.** First-token logits match the reference. 64 greedy tokens on three
   prompts match exactly, or the difference is explained. Serve-path tests like NemoChonk's
   (`terminal/tests/terminal/test_nemochonk_*.py`) pass for the new family.
8. **The Wolf catalog.** The family in `tools/fork/trains/wolf.policy.json` and its shape in `wolf.json`, with
   download and memory sizes as the menu shows for the others. The owner's ruling is already in WOLF.md's table.

Not in scope: a drafter, vision (Cascade 3 has none), multi-GPU, any change to the `mbp.rtx` train.

## Where the work runs

One GPU node does the heavy work and the serving; this page calls it the `rtx` box and (from SSH) `chudmax` — the
same machine: Intel i5-10400, 76 GB RAM, RTX 5060 Ti 16 GB. The reference run loads a 30 B model in BF16 (about
60 GB) and engine work needs CUDA, so both run there, not on the MacBook. Work on the Mac stays light: reading,
writing, small CPU checks. The owner's Hermes agent runs on whatever model the node serves; it migrates to the
next model when a new one is loaded.

## Quantizing it ourselves: an estimate

Not agreed: the owner has not signed up for this. It is here so the choice can be made with numbers. All of it is
*estimate*, arithmetic from the config and the machine's parts, nothing run.

**The machine** (read over SSH on 2026-12-20): `chudmax`, Intel i5-10400 (6 cores, 12 threads, AVX2, no AVX-512),
76 GB RAM with about 53 GB available while a model serves, 299 GB free on its NVMe disk, RTX 5060 Ti 16 GB with
15.5 GB in use by the served model.

**The model.** About 31.6 B parameters: routed experts 29.4 B, shared experts 0.46 B, Mamba 0.9 B, attention
0.14 B, embedding and head 0.70 B. About 63 GB in BF16.

**The likely route** is a `nemotron_h_moe` GGUF made with llama.cpp's converter and quantizer, run as a separate
tool on chudmax. Its tree never goes into this repository (`tools/check_no_ggml.py` fails on one), and the engine
does not link it. Strata's own `.strata` pipeline (`tools/squant/`) is built for Hy4-Flash on four large GPUs and
does not fit here. Check that the llama.cpp version used knows `nemotron_h_moe`.

| Step | Time on chudmax | Notes |
| --- | --- | --- |
| Download NVIDIA's BF16 files, 63 GB | 10-30 min | at 1 Gbit/s to 300 Mbit/s; the link was not measured |
| Build llama.cpp's CPU tools | 5-10 min | |
| Convert to a BF16 GGUF | 10-20 min | about 126 GB read and written on NVMe |
| Importance matrix over ~150K calibration tokens, on the CPU | 40-90 min | 3 B active parameters per token at an assumed 30-60 tok/s. With the card freed and a Q8_0 copy partly on it, about 20 min plus 10 min to make the Q8_0 |
| Quantize: Q4_K_M, no importance matrix | 10-20 min | about 19 GB: does not fit on the card whole |
| Quantize: IQ4_XS or IQ3_S with the importance matrix | 20-60 min | about 13-17 GB: most or all experts on the card |
| Perplexity check against BF16 on a short text | 30-60 min | on the CPU |

- **Quick route** (Q4_K_M, no importance matrix): about 1 hour, most of it download and disk.
- **Fitting route** (importance matrix plus an IQ quant sized for 16 GB): about 2.5-4 hours, all on the CPU, with
  the served model left running. A person needs to be there for a few minutes of it.
- **Disk:** 63 + 63 GB, plus 15-19 GB per quant, plus 33 GB if a Q8_0 is made: 145-180 GB of the 299 GB free.
  Delete the BF16 GGUF when done.
- **RAM:** the converter and the quantizer work a tensor at a time; 53 GB is enough.
- A GPTQ-style quant, the line of ISTA-DASLab's research, would need the card free for some hours and code we do
  not have. It is not costed here.

## What to measure on the `rtx` box

In the terms of T-0056's table:

- prefill and decode tok/s at about 1K, 16K, 64K and 120K tokens of context;
- the share of experts resident on the card;
- PCIe traffic during decode (`nvidia-smi dmon -s ut`);
- whether two Hermes sessions batch.

Decode decides it. The bar is clearly better than NemoChonk Compact's 26-32 tok/s. Near Qwen4 Compact's 77-113
tok/s on the same card, the Wolf train has an everyday model.

## The bring-up, 2026-12-20 (pull requests #74-#91)

The plan above ran as child tickets, merged one pull request at a time, all on 2026-12-20 on kingdonb/Strata:
the sibling skeleton (#75), the serve dialect (#76), the reference harness (#77), the engine pieces — Mamba-2,
weight table, MoE, attention, 16 GB planner, 52-block driver, unified CMake (#78-#84) — the serve line protocol
(#85), the safetensors loader (#86), the container (#87), the Mamba-2 fix (#88), the real-weights parity runner
(#89), the post-norm_f compare (#90) and the `strata-cascade3` binary (#91).

Everything below was measured on chudmax (RTX 5060 Ti 16 GB, sm_120, CUDA 13.0.88) on 2026-12-20.

- **Weights.** NVIDIA's BF16 files downloaded to chudmax, ungated: 31 files, 13 safetensors shards, 63.18 GB.
  The engine reads them directly, no conversion.
- **License.** OpenMDW-1.1 read and approved by the owner (see "Where the weights come from" above).
- **Two real bugs caught.**
  1. The fork's Mamba-2 CPU reference and CUDA kernels updated the state as `h = decay * h + B * x`. NVIDIA's
     `modeling_nemotron_h.py` (lines 585-595) discretizes `dB = dt * B`, `dBx = dt * B * x`. PR #88 fixed the
     reference and the kernels; the CUDA decode then matched the CPU reference bitwise.
  2. A bug in NVIDIA's own file: `torch_forward`'s prefill spreads B over the head groups with
     `B.repeat(1, 1, 8, 1)` instead of `repeat_interleave(8, dim=2)`, scrambling the 8 groups against the 64
     heads. With the file as shipped, the reference run put `' Paris'` at 5.594; patched to `repeat_interleave`,
     it was the top token at 18.625. The Step-1 reference files were captured with the patched file.
- **Tests.** 10/10 ctest passed inside `nvidia/cuda:13.0.2-devel-ubuntu24.04`: the unified tree's 8 tests plus
  the standalone loader and serve tests.
- **Real-BF16 parity, all 52 blocks** (`c3_parity_check`, built `-Wall -Wextra -Werror`): EXIT 0 / PARITY OK.
  Minimum per-block cosine 0.999099704 (block 6), post-norm_f cosine 0.999841109, all-vocab logits cosine
  0.999560655; the top 5 tokens match exactly, led by token 6993 (`' Paris'`, 18.5826 against the reference's
  18.6250). Peak RSS 15.64 GB; 4.0 s to load, 30.6 s for 6 tokens.
- **Mamba-2 CUDA decode** against the CPU reference, live on the card: max_abs_diff 0.000e+00, bitwise exact.
- **`strata-cascade3`** built with `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`: all three CUDA
  kernel archives probed OK on the hardware, and `--serve` answered `<s>The capital of France is` with ` Paris`
  over the line protocol. That run went through the CPU reference path, about 12.8 s/token; the GPU cuBLAS trunk
  and expert pool are in flight.
- **The container.** The multi-stage CUDA 13.0 build (`engine/src/cascade3/docker/Dockerfile`) is ready for work
  deployment; no weights are baked in.


## Live Q4G32 benchmarks on `chudmax` (2026-12-20, PRs #93-#102)

Measured on `chudmax` (RTX 5060 Ti 16 GB, `sm_120`, Intel i5-10400, PCIe Gen3 x8, CUDA 13.0.88 + cuBLAS),
real `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` weights, zero `ggml` / `llama.cpp`:

- **Native Q4G32 pack** (`c3_quantize --keep-bf16-trunk`, PR #98): 6,243 tensors -> 237 FP32 (0.03 GiB) +
  118 BF16 (4.09 GiB) + 5,888 Q4G32 routed experts (15.39 GiB, **3.56x smaller** than 54.71 GiB BF16) =
  **19.51 GiB** total (`cascade3-q4g32-bf16trunk.c3q`).
- **Q4G32 CUDA GEMV parity** (`1856x2688` on `sm_120`): `max_abs_diff = 1.740e-05` vs CPU ref;
  PR #102 (4 warps/block, `__restrict__`, `__ldg()`, hardware `__half2float()`, `float2` reads) matched
  the previous kernel with 0 bitwise diffs across 6,700+ rows.
- **Quality check** (`is_prime(n)` chat prompt, 256 tokens greedy): clean `<think>...</think>` reasoning
  and correct working Python `is_prime(n)`.

| Build | Context | Prefill | Decode tok/s | Hit rate | H2D MiB/tok |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 ref | 4K | 114,137 ms (6 tok) | 0.08 tok/s | - | - |
| GPU BF16 (PR #96) | 4K | 1,375 ms (6 tok) | 4.12 tok/s | ~12% | ~2,300 |
| GPU Q4G32, 1,229 slots (PR #99/#100) | 4K | 1,571 ms (25 tok) | 20.45 tok/s | 75.0% | 184.99 |
| GPU Q4G32 + pool fix, 1,875 slots (PR #101) | 131K | 978 ms (25 tok) | 29.51 tok/s | 88.8% | 83.02 |
| **GPU Q4G32 + fast GEMV, 1,875 slots (PR #102)** | **131K** | **893 ms (25 tok)** | **32.85 tok/s** | **88.8%** | **83.02** |

At **full 131,072 context** (KV 0.75 GiB, Mamba-2 states 0.05 GiB, expert pool 9.80 GiB = 1,875/2,944 slots
resident, 15.39 GiB pinned host RAM), decode is **422x faster than CPU**, ahead of NemoChonk Ultra (22 tok/s)
and matching/beating NemoChonk Compact (26-32 tok/s) on the same card.

## Serving it: prefill progress and a mid-prompt stop

While the prompt is being read, the engine prints the family's `PP <read> <total> <ms> <tok_s>` line on stdout
every 64 prompt tokens and once when the prompt ends (the server reads it as the live prompt counter in the
Monitor tab, and as a heartbeat), with a `[c3] pp: <read>/<total> (<ms> ms, <tok_s> tok/s)` twin on stderr.
A `STOP` that arrives while a prompt is being read ends the read at the next chunk of 64 tokens and the request
answers `DONE 0 <total> <ms> 0.00 stopped` - a cancel does not wait out a long prompt any more. The engine reads
its commands from a reader thread while a request runs (the family's `nc_main.cpp` shape), which is what lets a
STOP arrive mid-request at all; `QUIT`/`EXIT` cancel the running request first, then end the session.
`--serve` is put on the command line by the launcher (server.py's spawn), so the kind's `engine_args` returns
the config's arguments without it - a config that stores the flag does not get it doubled.

The engine samples with `temperature`, `top_p`, `top_k` and `seed` only, so `logprobs`, a `min_p` above 0 and a
repetition, frequency or presence penalty are refused with an error that names the option, whether the request or
the run config's `sampling` block asks for it; a value that changes nothing (`min_p` 0, a penalty of 0,
`repetition_penalty` 1) passes.

When a request resumes from the prefix cache (a ring or host-snapshot hit), the engine also prints the family's
`RESUME <n>` line on stdout before its first `PP`/`T` line (`n`: the prompt tokens the cache already held; a
miss prints nothing), and the request's `DONE` line carries the family's appended fields: `DONE ... <finish> 0 0
<n>`. The server reads `n` out of the DONE line into `usage.prompt_tokens_details.cached_tokens` and
`timings.cache_n` (with `timings.prompt_n` the prompt minus the reused prefix), and reads the `RESUME` line
into the live Context gauge while the request runs. A miss, and the Metal serve until its wiring follows, keep
the old short `DONE` line.

A long prompt also saves one checkpoint in the middle of its read: the last multiple of 1,024 tokens below the
prompt's end (the Metal serve's checkpoint grid shape). A client that sends the same long request again (a
retry, a regenerate button) or asks a different question about the same document shares that beginning but not
the prompt's tail, and the strict-extension rule can never reuse the end-of-prompt checkpoint for it - the
interior one is the longest reuse the rule allows, so those requests read only the last few hundred tokens
instead of the whole prompt. The interior hit reports through the same `RESUME` line and `DONE` fields as any
ring hit, and a slot never gives up a turn checkpoint for it: when the checkpoint ring is full the interior
save is skipped (one stderr line says so).

## Serving it: the host snapshot cache (a side request no longer costs the main chat its prefill)

Cascade-3 serves one slot by default, so every request lands on slot 0. A short side request (a title, a
sub-prompt) ring-misses there, and the engine resets the slot before it prefills - which used to throw away the
main chat's whole state and made the chat's next turn re-read the entire history (observed 2026-12-21: a 14,634
token chat, a 333 token side request, then a full 38.3 s re-prefill).

The engine now stashes that state to host RAM before the reset destroys it, and gives it back when the chat's
next turn arrives. A snapshot is about 6 KiB per context token of KV plus a fixed 47.6 MiB of Mamba-2 state
(52 MiB at 1K, 144 MiB at 16K, 816 MiB at 128K), and the swap over PCIe takes milliseconds, not seconds:

    [c3] prefix_cache: host_snap saved 799 tokens (52.3 MiB)   <- at the side request's start
    [c3] prefix_cache: host_snap saved 768 tokens (52.1 MiB)   <- the main chat's checkpoint
    [c3] prefix_cache: miss lcp=0/832 tokens                   <- the chat's next turn
    [c3] prefix_cache: host_snap hit 768/832 (5.9 ms)          <- restored; only the new suffix is prefilled

The VRAM prefix cache is untouched and still serves the consecutive turns of one chat for free; the host cache
only answers the requests the ring cannot. The restore is bitwise-exact (the saved bytes come back unchanged),
so the interrupted run's output is identical to an uninterrupted one - measured with
`tools/fork/cascade3_host_snap_parity.py` on a real pack (32 generated tokens bitwise equal after an
interrupt-and-restore at 768 tokens, 5.9 ms restore, 224 ms request vs 1866 ms uninterrupted).

Host RAM is bounded by `STRATA_C3_HOST_SNAP_MB` (default 2048, at most 4 snapshots, oldest evicted first);
`STRATA_C3_HOST_SNAP_MB=0` turns the feature off entirely, and no card memory is used at any setting.

## Serving it: quantized + elastic KV (the tier ladder)

The KV cache gets two knobs on the CUDA backend, both opt-in while the defaults stay the exact path:

- `--kv-dtype bf16|q8|fp8` (default `bf16`) - the KV planes' storage. `q8` stores one symmetric int8 code per
  element plus one FP16 scale per (plane, token) row (the row is the 128 head_dim elements); `fp8` stores E4M3FN
  bit patterns with the same per-row FP16 scale. Both take one token's cache from 6,144 B to **3,120 B** (24 planes
  x (128 data bytes + 2 scale bytes)), which halves both the KV's VRAM and attention's KV read; the kernels
  dequantize on the fly, folding the row scale into the score (K) and the accumulator (V). `bf16` is untouched,
  byte for byte.
- `--elastic-kv on|off|auto` (default `auto`: on from `--ctx 65536`) - the KV tier ladder. Instead of allocating
  the whole ceiling up front, the engine starts at a **16K tier** and doubles it (16K -> 32K -> 64K -> ... -> the
  ceiling) the first time a slot's `kv_pos` would pass the allocated rung. The VRAM the small tier frees goes to
  the expert pool at startup (per slot, vs the static BF16 allocation at 131072: 0.75 GiB - 0.05 GiB ~= 0.70 GiB ~=
  +130 resident Q4G32 experts on the plan line). A growth pauses the request once: it allocates the new tier,
  copies every slot's written prefix plane-by-plane, gives the old pool and planes back, and re-pools what is left
  (the old pool minus the tier delta, in whole experts); the hot experts re-stream from the pinned store on demand.
  Nothing is dropped - the prefix moves byte-for-byte (the kvq CUDA test proves the untouched slot's prefix
  survives a growth bit-exactly).

The context ceiling moves with it: `--ctx` is accepted to **524288** (512K). The arch's 131072 is the trained
context, not a mechanical limit - the 6 attention layers are NoPE (no positional encoding) and the Mamba-2 mixers
are a pure recurrence - so serving beyond it works; output quality there is unverified, and the startup log says
so. A q8/fp8 KV at 512K costs 1.52 GiB per slot, where BF16 would cost 3 GiB.

The host snapshot cache (above) rides along: a snapshot carries the dtype it was saved with and sizes its bytes
from the active dtype's rate (3,120 B/token for q8/fp8); a snapshot is never converted between dtypes - a
mismatched one is treated as a lookup miss.

Measured so far (RTX 4000 SFF Ada 20 GB, `sm_89`, CUDA 13.0.2, synthetic caches, `c3_gpu_kvq_cuda_test`): the
append's bytes match the host quantizer's bit-for-bit for both dtypes; prefill and split-K decode parity against
the exact bf16 path over the dequantized cache at 4K/8K/16K/32K tokens lands at min cosine 0.99996+ for q8 and
0.99997+ for fp8 (lines: 0.999 / 0.995); every new kernel reports 0 ptxas spill at `sm_89` and `sm_120`.
Decode/prefill tok/s vs bf16 on `chudmax` is the next measurement (same-day ABBA, before any default flip);
until then `bf16` stays the default.

## The VRAM the engine leaves free: `--vram-reserve-mib`

The expert pool is sized to fill the card, and the plan keeps 512 MiB of it free for the rest
of the computer. The settings page's "VRAM in MiB the engine leaves free for other programs"
(`vram_reserve_mib`) reaches the engine as `--vram-reserve-mib N` (engine 0.1.93.3 and newer):
the pool and the plan line then size with that number, so `--plan` and the serve agree, and 0
keeps the whole card but the scratch. A number that leaves no room for a single expert ends
the start with one sentence that names the option, the number and what the card has. On Metal
the option is accepted and one line says it does nothing. A Terminal newer than the engine on
disk asks the engine program what it is (`--version`) and starts an older one without the
option, with one log line. While the conversation's memory grows, the engine needs the old
and the new room for a moment, so the free memory can dip below the reserve until the copy
is done.

The number is a target and not exact. On an RTX 5060 Ti 16 GB, after a prompt of 3,000 tokens,
`nvidia-smi` showed 1,941 MiB free with `--vram-reserve-mib 2048` and 405 MiB without the option.

## Picking it from the Terminal (launch, TUI, setup)

The Terminal picks these knobs up, so you never hand-edit a run config to use them:

- `strata launch --family cascade-3 --context 256k` (or `512k`) installs and serves that context. The menu
  (the context screen in the TUI) lists 256K and 512K too. The default stays 128K, the trained context.
- The family name is enough: Cascade-3 has one build (`Q4G32`), so `--model` is not needed. With the family name
  alone, on a computer where Strata finds no NVIDIA card (a Mac, an AMD or Intel PC), the launch says that the model
  is not offered there and stops. It does not take another model.
- With no format named, a serve **above** the trained 131K runs the quantized KV (`--kv-dtype q8 --elastic-kv on`
  in the run config: the BF16 planes would cost 1.5-3 GiB there). At 131K and below nothing changes - the exact
  flags the measured numbers used.
- The format is a choice: `strata launch --family cascade-3 --kv q8` (also `fp8`, `bf16`, `q8_0`, `fp16` - the
  words other families use map onto it), or press `m` on the context screen and cycle BF16 / Q8 / FP8. Changing it
  re-runs setup and rewrites the run config, like a context change does. setup.py also takes `--kv-dtype` directly.
- What you add to the run config yourself stays when setup runs again: MCP servers, API keys, the address and port,
  sampling, and engine options such as `--vram-experts-mb`. The context, the KV format, the KV ladder and the path of
  the model file are the setup run's choice, also when you changed them in the file. The earlier file is kept as
  `<name>.json.bak`, and setup says what it kept.
- You have the pack already? `strata launch --family cascade-3 --model-path FILE.c3q` (or setup's `--gguf-dir FILE.c3q`;
  the folder works too) uses your file where it is. Strata reads its header and checks that the file is whole, then says
  that it uses it. It never moves, changes or deletes it. A later setup run finds it again through the run config. Only
  the small tokenizer files are downloaded.
- The conversation-snapshot budget scales itself on high-RAM hosts: from 32 GB of RAM, setup writes
  `STRATA_C3_HOST_SNAP_MB=4096` into the run config, so a 512K snapshot (about 1,608 MiB on q8, 3,120 MiB on
  bf16) fits cleanly instead of being refused by the 2,048 default. If you have exported your own
  `STRATA_C3_HOST_SNAP_MB` when setup runs, setup writes none, and the engine reads what is exported when the
  server starts. Once the run config holds a value, that value wins: exporting another one later changes nothing.
  To change it then, name it at the start: `strata launch --family cascade-3 --set STRATA_C3_HOST_SNAP_MB=8192`.
  Or run setup again with yours exported. The numbers: 128K 0.75 GiB / 0.38 GiB, 256K 1.50 / 0.76, 512K
  3.00 / 1.52 (bf16 / q8, per slot).
- Quality past the trained 131K is unverified (the engine and the TUI say so); no speed claim exists yet for
  q8/fp8 or for 256K/512K.

## Shipping release: `strata-cascade3 0.1.88.1` (PRs #107–#126, 2026-12-20/21)

Everything needed for everyday use on a 16 GB card shipped across PRs #107–#126 and was verified live on `chudmax`
(RTX 5060 Ti 16 GB, `sm_120`, Intel i5-10400, 76 GB RAM, PCIe Gen3 x8, CUDA 13.0):

- **Public model pack:** `https://huggingface.co/kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`
  - `cascade3-q4g32-bf16trunk.c3q`: `20,948,321,024` bytes (`19.51 GiB`), SHA-256
    `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09` (BF16 trunk + Q4G32 routed experts, quantized
    directly from NVIDIA's BF16 safetensors via `c3_quantize --keep-bf16-trunk`, zero `ggml`).
  - Tokenizer converter (`terminal/tools/cascade3_tokenizer.py`, PR #117): converts HF `tokenizer.json` +
    `chat_template.jinja` into `serve_tokenizer/` (`PRE = "nemochonk"`, 131,072 vocab, 269,443 merges).
- **Engine optimizations in `0.1.88.1` (PRs #118–#126):**
  1. **Scan-resistant expert cache + async H2D double-buffering** (`c3_gpu_engine.cu`): pure LRU suffered Belady
     cyclic-scan thrashing across 23 MoE layers (`8.8%` hit rate even with 63% VRAM capacity). `prefill_chunk` now
     fills empty VRAM pool slots once and never evicts resident experts on prefill scans; cold misses stream through a
     2-slot ping-pong buffer on a dedicated `h2d_stream_` overlapped with compute (lifting hit rate to `68%–83%` and
     cutting H2D traffic 10–15×).
  2. **Q4G32 dequant-to-BF16 + cuBLAS Tensor Core GEMM** (`c3_q4g32_cuda.cuh`, `c3_gpu_engine.cu`): replaces the
     per-token prefill GEMV loop with coalesced dequantization into a 19 MiB reusable BF16 scratch buffer + batched
     `cublasGemmEx` (`n_g >= 2`), keeping direct Q4G32 GEMV for decode and `n_g == 1`.
  3. **512-token prefill chunks** (`kC3ServePrefillChunk = 512`, `kGpuScratchBytes = 240 MiB`): amortizes off-card
     expert PCIe transfers 4× over 128-token chunks while keeping ~1 s Monitor `PP` updates.
  4. **GQA-shared KV-tiled attention prefill + FlashDecoding Split-K decode** (`c3_gpu_engine.cu`): loads 16-token KV
     tiles once across all 16 Q heads per KV head; decode splits `cache_pos > 256` across up to 32 splits (reusing dead
     `d_attn_heads_chunk_`, 0 extra VRAM) to keep decode flat past 21K+ context.
  5. **Full serving UX:** multi-turn prompt prefix & device Mamba-2/KV checkpoint cache (`c3_prefix_cache.hpp`, PR #121),
     GPU sampling (`temperature=0.6`, `top_p=0.95`, `top_k`, `seed`, PR #123), live `PP` progress & mid-prefill `STOP`
     (PR #119), `INFO engine=0.1.88.1` banner fix (PR #120, #124), and full `strata launch` wiring (`home()` run config,
     `model_shape() -> "cascade3"`, on-disk `.c3q` size check in `modelstate.py` / `catalog.py` / `discovery.py`, PR #125).

### Measured on `chudmax` (RTX 5060 Ti 16 GB, `sm_120`, PCIe Gen3 x8, CUDA 13.0, 2026-12-21)

Direct `--serve` benchmark across genuinely diverse vocabulary tokens (activating all 128 experts/layer):

| Workload | `0.1.88` (before PR #126) | `0.1.88.1` (PR #126) | Speedup |
| --- | ---: | ---: | ---: |
| 646 tok English prefill | ~120 tok/s | **564.1 tok/s** (1.15 s) | **4.7×** |
| 5,662 diverse tok cold prefill | 45.6 tok/s (~124 s) | **463.5 tok/s** (12.2 s) | **10.2×** |
| 13,692 ctx (+8,030 new, prefix hit) | ~44 tok/s (~182 s) | **453.1 tok/s** (17.7 s) | **10.3×** |
| 21,367 ctx (+7,675 new, prefix hit) | 40.0 tok/s (191.9 s) | **388.0 tok/s** (19.8 s) | **9.7×** |
| Decode @ 5.6K / 13.7K / 21.4K ctx | 18.8 / 13.4 / 10.8 tok/s | **43.0 / 44.0 / 47.4 tok/s** | **2.3×–4.4×** |
| Expert cache hit rate | 8.8%–47.4% | **67.9%–83.0%** | **+36–60 pp** |
| PCIe H2D traffic/tok | 100.2 → 37.4 MiB/tok | **9.88 → 2.46 MiB/tok** | **10–15× less** |
| Parity (`--prefill-parity 16`) | hidden cos 0.9998 | **hidden cos 0.999977, ssm cos 0.9999993, argmax + 8/8 match** | tighter |

Live Strata Web UI + Monitor run (`v0.2.36-mbp.rtx.8`, `engine v0.1.88.1`, 5,662-token tool-calling prompt, `temperature=0.6`, `top_p=0.95`): **415 tok/s** live prefill (`381 tok/s` avg), **24.7 tok/s** decode avg, 15.5/16 GB VRAM, 62–76 W at 51–52 °C, back-to-back tool calls working cleanly.

## The `--prefill-parity` conv gate and the sm_89 drift (2026-12-22)

During the PR-#131-era GPU validation on the Helix RTX 4000 SFF Ada (`sm_89`, CUDA 13.0.2, real
`.c3q` pack), `--prefill-parity 16` failed only the conv gate: argmax MATCH, the 8-token greedy
continuation MATCH, hidden cos 0.999862, ssm cos >= 0.999, but **conv pool cos 0.9980805** against
a 0.999 gate (the same run passed on `chudmax`, `sm_120`). Diagnosis (static analysis plus one
measured run, 2026-12-22, on the current tree):

- **Not a kernel bug.** The chunk conv kernel's math is the decode kernel's (same tap order, silu
  and state shift), and layer 0's conv state - the one block whose inputs are identical on both
  paths - measures cos 1.000000000, max_abs 5.6e-05: the pure cuBLAS kernel-drift floor. A wrong
  state write, an off-by-one or an uninitialized state shows nowhere near that.
- **Pure GEMM-vs-GEMV drift is tiny.** The in_proj-shaped probe (`c3_gpu_cublas_drift_test`,
  gemm_bf16 n=16 vs per-token gemv_bf16 n=1, identical BF16 inputs, unit-scale activations,
  0.02-std weights, 23 layer rounds) measures pool cos 1.000000000 (9 decimals), max_abs 2.3e-05,
  mean_abs 2.6e-06 on `sm_89`.
- **The drift is the two paths' standing tolerance compounded with depth.** Every block's
  GEMM-vs-GEMV rounding (and the SSM y dot's different reduce order, and the chunked attention's
  tiling) nudges the residual stream the next block reads; the conv state - the raw in_proj xBC of
  the last 3 tokens, with no decay damping - is the readout most sensitive to it. Per-layer conv
  cos: layer 0 at 1.000000000, then degrading through the trunk (worst layers ~0.9980-0.9983
  mid-trunk); the top deltas are x-region channels flipping sign at depth. The hidden cos agrees
  across both measurements (0.999862 then, 0.9998607 now) - the drift level is the same; the conv
  pool cos is the knife-edge quantity (0.9980805 then, 0.9994558 now).
- **Gate change:** the conv pool's gate is 0.998 (hidden and ssm keep 0.999; argmax and the
  continuation equality unchanged). The margin below the worst tolerance-level measurement
  (0.9980805) is the point: a gate the paths' own designed tolerance can trip mislabels a healthy
  build on some runs/archs. `--parity-detail` prints the per-layer conv/ssm rows and the top
  diverging conv elements so the next diagnosis starts from the numbers.

## Serving it: CUDA Graphs on the decode loop (2026-12-22)

One decode step used to enqueue roughly 300 kernels, memcpy and cuBLAS calls and then
synchronize 24 times (23 MoE routing readbacks + the tail readback). The GEMVs are small, so
the card often finishes a launch faster than the host can enqueue the next one - the decode
loop was partly launch-bound. The fix captures the static stretches BETWEEN the routing syncs
as CUDA Graphs and replays each with one `cudaGraphLaunch`:

- **What is captured.** The trunk cuts at the 23 MoE routing syncs into 23 segments plus a
  tail. A segment's launches never depend on the token or the KV position: the four per-token
  scalars (the token id, the KV position, the attention split count) ride one 16-byte device
  block the kernels read back, moved with a single tiny host-to-device copy per step - so no
  graph is ever recaptured while `kv_pos` advances. The tail captures per mode (the no-logits
  early return, the greedy argmax, the host-logits staging; the sampled path's three sampler
  kernels take per-token draw values and launch outside the graph, before the same sync).
- **What stays outside.** The routing syncs, the host's expert-cache decisions, the miss
  copies on the H2D stream with their events and the CPU-miss dispatch are exactly where they
  were - the stream order is the direct road's, byte for byte; only the enqueue count
  collapses (about 300 launches to about 25 graph launches plus the dynamic expert work).
- **The attention split kernel** captures once with the max split grid (32); the kernel reads
  the split count from the device block and the splits past it exit through the same
  start-past-end path the direct kernel already has, whose empty partials the reduce never
  reads - the captured reduction is the direct road's, bit for bit, at every KV position.
- **Opt-out and safety.** `STRATA_C3_CUDA_GRAPHS=0` runs today's direct road untouched (the
  env parses like `STRATA_CPU_EXPERTS`: unset or garbage on, `0/off/false/no` off). Any capture
  failure logs once (`[c3] graphs: capture failed ...`) and the engine finishes that step and
  every later step on the direct road - a request never fails because of graphs, and the
  fallback restores the handle's direct-road cuBLAS workspace. The extra VRAM is the graphs'
  metadata plus a 4 MiB cuBLAS capture workspace (released if the graphs fall back).
- **Proving it.** `strata-cascade3 --graphs-parity N` runs the same greedy decode twice
  (graphs forced on, then forced off - one engine per road) and compares the token streams,
  the hidden state, the Mamba-2 states and the logits row; PASS is bitwise only. On the
  sandbox RTX 4000 SFF Ada (`sm_89`, CUDA 13.0.2, a synthetic Q4G32 pack): PASS at 64 prompt
  tokens (1728 = 72 steps x 24 graph launches) and at 320 (7872 = 328 x 24, which crosses the
  attention split-branch boundary) - every comparison bitwise identical. The smoke run (256
  prompt + 128 generated tokens, same card and pack): decode 275.9 tok/s with the graphs
  against 245.0 without (+12.6%), prefill 3245.9 vs 3267.5 tok/s (unchanged, the prefill path
  is not graphed). Published numbers still come from `chudmax`.

## Comparing two packs

The quality harness measures how far one pack's output moves from another's on the same inputs, so a quant
ticket can put a quality number next to its speed number. Two commands do it.

Dump the per-position logits for a token file (`engine/src/cascade3/c3_logits_dump.hpp` is the format; slice
1, PR #164, added it). Rows come out in token-file order, one per teacher-forced input token — the token file
is consumed verbatim, no sampling:

```
strata-cascade3 --logits-dump base.c3logits --pack shipped.c3q --parity-tokens-file tools/cascade3_prompts/prose-01-short.ids --backend cpu
strata-cascade3 --logits-dump cand.c3logits --pack new.c3q     --parity-tokens-file tools/cascade3_prompts/prose-01-short.ids --backend cpu
```

Then compare the two dumps:

```
python3 tools/cascade3_pack_compare.py base.c3logits cand.c3logits        # a fixed-width table
python3 tools/cascade3_pack_compare.py base.c3logits cand.c3logits --json # one JSON object, for the ticket's notes
```

The numbers, all in nats:

- **mean KL** — the average per-position KL divergence, baseline → candidate. Bigger is further from the pack
  you ship. Identical packs give exactly 0 (see below).
- **p99 KL** — the 99th percentile across positions: how bad the bad tail is, without one outlier hiding it.
- **max KL** and its position — the single worst position.
- **top-1 agreement** — the percent of positions where both packs' argmax is the same id (ties go to the
  lower id, the engine's own greedy tie-break). This is the number closest to "does the model say the same
  thing".
- **the 5 worst positions** — position, KL, and both top-1 ids, for looking at what actually moved.

Sizes: a dump is a 256-byte header plus one FP16 row per position — 256 KiB per row at the full 131,072
vocab — so a 64-position dump is about 16 MiB and 2,000 positions about 500 MiB. The compare streams one row
at a time in float64, so its own memory stays flat.

The tool refuses to compare dumps that are not comparable, with a one-line reason: different token files
(the header carries the token file's sha256 — the conservative rule is that even a reformatted copy of the
same ids counts as different), different backends, different vocab or row counts, wrong format, or a
truncated file. Two dumps of the same pack and token file are byte-identical (the header has no timestamp),
so `cmp` clean or KL exactly 0 with 100% top-1 is the determinism check.

The prompt files the tickets share live in `tools/cascade3_prompts/` (six prompts, prose/code/JSON, plus a
64-id `-short` variant of each — see that directory's README for what they are and how the ids were made).

## Pack statistics

`c3_pack_stats` reads a `.c3q` pack and counts how its bits are used. It runs no model, needs no GPU and does not
change the pack. Build it with `cmake -S engine/src/cascade3/quant`:

```
c3_pack_stats cascade3-q4g32-bf16trunk.c3q --tsv stats.tsv     # the whole pack
c3_pack_stats cascade3-q4g32-bf16trunk.c3q --only .layers.3.   # one block
```

The lines on the screen are the summary. The file has 51 columns and one row per tensor, expert, side of a block,
block and kind, and one for the total.

**What was read:** the shipped pack, 20,948,321,024 bytes, sha256
`7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`, on 2026-12-24 on `chudmax` (Core i5-10400, one
thread per run). Two whole runs gave the same table, byte for byte. Each took 178 seconds, next to each other and next
to another job on the same PC, and 17 MB of memory. A separate count with numpy gave the same unit numbers for every
routed expert of blocks 3, 6 and 51 and for all 23 shared pairs.

**The routed experts by side.** `up` is the matrix into an expert, `down` the one out of it. Each group is 32 weights
with one scale.

| | routed `up` | routed `down` |
|---|---:|---:|
| tensors | 2,944 | 2,944 |
| weights | 14,687,404,032 | 14,687,404,032 |
| size | 7.69 GiB | 7.69 GiB |
| weights that decode to zero | 13.95% | 13.67% |
| groups that are all zero | 0.30% | 0.00% |
| information in one 4-bit code (`h_code`) | 3.619 of 4 bits | 3.615 of 4 bits |
| different levels a group uses, average | 11.64 of 16 | 11.65 of 16 |
| groups with 8 levels or fewer | 1.69% | 1.61% |
| groups with one large weight (the second largest code is 3 or less) | 0.74% | 0.68% |
| information in one scale (`h_scale`) | 7.28 of 16 bits | 7.23 of 16 bits |
| `alloc_gain`: spread of the scales as bits | 0.065 bits | 0.060 bits |
| variance of log2(scale) by row / by column position / rest, octaves squared | 0.0132 / 0.0004 / 0.0779 | 0.0095 / 0.0002 / 0.0765 |
| rows that are all zero | 16,577 | 0 |
| columns that are all zero | 4,520 | 16,589 |

`alloc_gain` is half the log2 of the mean squared scale, minus the mean log2 of the scale. The spread and variance rows
are worked out inside each matrix and then averaged; differences between matrices are not in them. No code is -8 and no
scale is broken.

**By block.** "Scale spread" is the standard deviation of log2(scale) inside one matrix, in octaves, averaged over the
block's matrices.

| block | zero weights, `up` | `down` | bits in a code, `up` | `down` | levels, `up` | `down` | scale spread, `up` | `down` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.75% | 13.83% | 3.538 | 3.616 | 11.35 | 11.66 | 0.311 | 0.282 |
| 3 | 16.72% | 16.43% | 3.663 | 3.593 | 11.64 | 11.57 | 0.297 | 0.286 |
| 6 | 14.67% | 14.69% | 3.641 | 3.607 | 11.66 | 11.61 | 0.299 | 0.289 |
| 8 | 13.89% | 13.86% | 3.626 | 3.614 | 11.66 | 11.63 | 0.301 | 0.291 |
| 10 | 13.68% | 13.69% | 3.622 | 3.614 | 11.67 | 11.63 | 0.303 | 0.290 |
| 13 | 13.58% | 13.59% | 3.618 | 3.613 | 11.65 | 11.63 | 0.311 | 0.301 |
| 15 | 13.50% | 13.55% | 3.618 | 3.613 | 11.66 | 11.62 | 0.312 | 0.296 |
| 17 | 13.56% | 13.55% | 3.615 | 3.613 | 11.64 | 11.63 | 0.312 | 0.299 |
| 20 | 13.49% | 13.47% | 3.614 | 3.614 | 11.64 | 11.64 | 0.308 | 0.303 |
| 22 | 13.63% | 13.52% | 3.609 | 3.612 | 11.61 | 11.63 | 0.313 | 0.297 |
| 24 | 13.47% | 13.47% | 3.615 | 3.614 | 11.65 | 11.64 | 0.310 | 0.303 |
| 27 | 13.51% | 13.45% | 3.613 | 3.615 | 11.64 | 11.65 | 0.309 | 0.303 |
| 29 | 13.58% | 13.48% | 3.610 | 3.614 | 11.62 | 11.64 | 0.312 | 0.296 |
| 31 | 13.47% | 13.44% | 3.615 | 3.615 | 11.65 | 11.65 | 0.304 | 0.296 |
| 34 | 13.43% | 13.40% | 3.616 | 3.617 | 11.65 | 11.66 | 0.300 | 0.293 |
| 36 | 13.39% | 13.38% | 3.618 | 3.618 | 11.67 | 11.67 | 0.296 | 0.294 |
| 38 | 13.35% | 13.36% | 3.620 | 3.619 | 11.68 | 11.67 | 0.292 | 0.298 |
| 40 | 13.35% | 13.36% | 3.619 | 3.619 | 11.68 | 11.67 | 0.292 | 0.302 |
| 43 | 13.34% | 13.33% | 3.620 | 3.620 | 11.68 | 11.68 | 0.291 | 0.290 |
| 45 | 13.34% | 13.32% | 3.620 | 3.621 | 11.68 | 11.68 | 0.289 | 0.287 |
| 47 | 13.35% | 13.34% | 3.620 | 3.620 | 11.68 | 11.68 | 0.291 | 0.286 |
| 49 | 13.36% | 13.38% | 3.621 | 3.619 | 11.68 | 11.68 | 0.295 | 0.283 |
| 51 | 13.36% | 13.49% | 3.622 | 3.615 | 11.68 | 11.65 | 0.296 | 0.286 |

Block 1 has 4,520 all-zero columns in its `up` matrices; no other block has one.

**Units.** One unit of an expert is a row of `up` and the same column of `down`. A routed expert has 1,856 units, the
shared expert of a block 3,712. The strength of a unit is the sum of squares of its `up` row times the root of the sum of
squares of its `down` column. *Zero* means strength 0. *Dead* means below 1/4,096 of the expert's median strength, *weak*
below 1/64; zero units count as dead, and dead ones as weak. "Could free" is in bytes: what a pack without the dead units
would save. The routed experts are Q4G32, which gives up units only in groups of 32; the shared pairs are BF16, which can
lose single ones.

| block | routed: zero | dead | weak | worst expert, zero units of 1,856 | could free | shared: dead | weak | could free | router bias, lowest to highest |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 1 | 1,372 | 1,372 | 1,372 | 1.45: 116 | 2,322,432 | 1 | 1 | 10,752 | 57.214 to 57.227 |
| 3 | 8,575 | 8,575 | 8,575 | 3.101: 723 | 20,030,976 | 608 | 608 | 6,537,216 | 66.940 to 66.985 |
| 6 | 3,494 | 3,504 | 3,532 | 6.20: 266 | 7,257,600 | 533 | 535 | 5,730,816 | 56.993 to 57.020 |
| 8 | 1,277 | 1,278 | 1,278 | 8.84: 113 | 1,838,592 | 98 | 98 | 1,053,696 | 47.012 to 47.040 |
| 10 | 738 | 738 | 738 | 10.19: 159 | 1,257,984 | 6 | 6 | 64,512 | 44.421 to 44.458 |
| 13 | 359 | 359 | 359 | 13.45: 98 | 483,840 | 0 | 0 | 0 | 45.358 to 45.399 |
| 15 | 203 | 203 | 203 | 15.122: 68 | 387,072 | 1 | 1 | 10,752 | 44.218 to 44.245 |
| 17 | 193 | 193 | 193 | 17.6: 67 | 290,304 | 0 | 0 | 0 | 45.880 to 45.941 |
| 20 | 18 | 18 | 18 | 20.25: 3 | 0 | 0 | 0 | 0 | 43.805 to 43.885 |
| 22 | 30 | 30 | 30 | 22.100: 12 | 0 | 0 | 0 | 0 | 49.740 to 49.792 |
| 24 | 38 | 38 | 38 | 24.126: 17 | 0 | 0 | 0 | 0 | 44.531 to 44.577 |
| 27 | 17 | 17 | 17 | 27.32: 9 | 0 | 0 | 0 | 0 | 46.086 to 46.137 |
| 29 | 12 | 12 | 12 | 29.18: 7 | 0 | 0 | 0 | 0 | 48.973 to 49.007 |
| 31 | 9 | 9 | 9 | 31.54: 3 | 0 | 0 | 0 | 0 | 46.585 to 46.664 |
| 34 | 4 | 4 | 4 | 34.61: 2 | 0 | 0 | 0 | 0 | 44.708 to 44.749 |
| 36 | 6 | 6 | 6 | 36.12: 4 | 0 | 0 | 0 | 0 | 47.593 to 47.646 |
| 38 | 3 | 3 | 3 | 38.7: 1 | 0 | 0 | 0 | 0 | 47.823 to 47.847 |
| 40 | 4 | 4 | 4 | 40.31: 1 | 0 | 0 | 0 | 0 | 49.367 to 49.389 |
| 43 | 7 | 7 | 7 | 43.4: 2 | 0 | 0 | 0 | 0 | 48.749 to 48.772 |
| 45 | 8 | 8 | 8 | 45.5: 2 | 0 | 0 | 0 | 0 | 46.701 to 46.719 |
| 47 | 12 | 12 | 12 | 47.117: 4 | 0 | 0 | 0 | 0 | 48.768 to 48.789 |
| 49 | 96 | 96 | 96 | 49.32: 64 | 193,536 | 0 | 0 | 0 | 51.102 to 51.119 |
| 51 | 114 | 114 | 114 | 51.67: 55 | 193,536 | 0 | 0 | 0 | 59.029 to 59.053 |
| all | 16,589 | 16,600 | 16,628 | 3.101: 723 | 34,255,872 | 1,247 | 1,249 | 13,407,744 |  |

- 0.30% of the routed units are zero: 3.61% in block 3, 1.47% in block 6. A third-party scan of
  a sibling model, Nemotron 3 Nano 30B A3B in FP8 (`gdevenyi/ffn-neuron-audit`), reports the same shares and the same
  worst count, 723.
- The routed experts could free 34,255,872 bytes (32.7 MiB, 0.21% of them), the shared pairs 13,407,744 bytes (12.8 MiB,
  1.46% of them).
- **Nothing of this is freed today.** It would cost: the `down` matrices quantized again from the BF16 files, the quality
  measured again (KL and top-1), and pool slots of more than one size in the engine.
- No shared unit is exactly zero.
- **Routers.** An expert can never be picked when six others have a bias more than 1 above its own, because a sigmoid lies
  between 0 and 1. No router has such an expert: within one block the biases differ by 0.013 to 0.080.

## Prefill path vs decode path

The chunked prefill trunk (batched GEMMs) and `decode_step` (per-token GEMVs) sit inside the standing cuBLAS
tolerance, which an argmax survives most of the time but not always — the suffix drafter's measurements hit it
on real chat prompts (2 of 6 diverged once one position flipped). `--path-parity` measures it directly: the
`--parity-tokens-file` ids go through the engine twice — once token-by-token (`decode_step`, the full logits
row staged per token) and, from a reset slot, once through the chunked prefill at the serving chunk size with
the lm_head tail on every position (`prefill_chunk_rows`) — and every position's two rows are compared on the
host (`c3_path_parity.hpp`): the top-1 ids (ties to the lower id, the engine's greedy rule, both sides), each
path's top-2 gap, the row's max abs difference, and the overall max and mean abs. A measurement, not a
verdict: a completed run exits 0 whatever the flips.

```
strata-cascade3 --path-parity --pack cascade3-q4g32-bf16trunk.c3q --parity-tokens-file tools/cascade3_prompts/prose-01.ids
```

Measured on the sandbox RTX 4000 SFF Ada (`sm_89`, CUDA 13.0.2, driver 590.48.01), the
`kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` pack, 2026-12-22; the serving chunk size on this card
is 512, so every file prefilled in one chunk (the `n=...` line prints the shape it used). First runs below;
prose-02 and chat-02 also ran reruns — see the run-to-run note. The two chat rows were measured with
`STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0` — both paths pure-GPU streaming, the decode-side
CPU-miss MoE and the prefill CPU hybrid out; the six harness rows are the #169 runs on the default env. The
ids: the six harness prompts
(above) and two chat-template conversations captured with the repository's own renderer —
`tools/cascade3_prompts/README.md`, "The two chat-template prompts" — not a hand-written template.
The two chat files hold the chat markers as plain text, with a `<s>` in front, and serving sends neither (found
2026-12-23), so the two chat rows are not measurements of a served prompt. The served form was not measured.

| file | positions | top-1 flips | flip % | flip min-gap (min..max) | all-position min-gap p50 | overall max_abs | overall mean_abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prose-01 | 330 | 10 | 3.03% | 0.0016 .. 0.380 | 1.189 | 2.759 | 0.141 |
| prose-02 | 263 | 9 | 3.42% | 0.0124 .. 0.212 | 0.900 | 3.213 | 0.169 |
| code-01 | 250 | 13 | 5.20% | 0.0013 .. 0.299 | 1.125 | 2.082 | 0.132 |
| code-02 | 278 | 13 | 4.68% | 0.0082 .. 0.204 | 1.184 | 2.595 | 0.136 |
| json-01 | 315 | 19 | 6.03% | 0.0000095 .. 0.252 | 1.405 | 4.595 | 0.204 |
| json-02 | 344 | 6 | 1.74% | 0.00027 .. 0.114 | 2.606 | 5.515 | 0.220 |
| chat-01 | 180 | 7 | 3.89% | 0.0018 .. 0.263 | 1.214 | 3.299 | 0.165 |
| chat-02 | 75 | 5 | 6.67% | 0.0294 .. 0.229 | 0.736 | 4.872 | 0.154 |

A position's "min-gap" is the smaller of the two paths' top-2 gaps there — the margin an argmax flip has to
cross. From the numbers only: the flips are concentrated at near-ties. The margin at a flip position has a
median of 0.045 logits and 66 of the 82 flips (80%) sit below 0.1, against a median margin of 0.74–2.61 over
all 2,035 positions — the flip margins run 10–50x below what a typical position carries (json-01 position 211
flipped on a prefill margin of 0.0000095). Every one of the 82 flips sits below 0.5 logits (the widest:
0.380), two orders below the widest margins the same files carry (9.1–14.6); the two chat rows' 12 flips all
sit below 0.27. The rows themselves differ well past float noise (overall mean abs 0.13–0.22 logits, max
2.1–5.5), so the top-1 agreement is the argmax surviving a systematic per-path difference, not the two paths
computing one row. (The default-env chat runs had shown two flips at 0.52 and 0.57 that disappear with the
CPU hybrid out of both paths; which part of the hybrid carried them is a question for the cause-hunt ticket,
not a result this measurement settles.)

The two paths also differ in how they repeat. The decode side's rows reproduced exactly in every rerun
(prose-02 twice, chat-02 five times: every decode id, gap and the whole min-gap distribution identical every
time). The chunked prefill's rows repeated within stretches and differed across others: prose-02's second run
(same build) flipped 8 positions instead of 9 (position 87 joined the top-1s, position 142 left it), four
prefill top-2 gaps moved by 0.002–0.03 and the overall max_abs went 3.213 → 3.532 with the mean_abs unchanged
to the four printed decimals; chat-02's first two runs (that same build) printed identical numbers end to
end, and after the tree picked up PRs #167/#168 and a rebuild, its three further runs were identical to each
other and different from the first two (5 flips instead of 4, max_abs 3.262 → 3.841, mean_abs 0.158 → 0.135).
Every run's flips sat in the same near-tie band (the widest flip margin seen in the default-env runs:
0.380). Under the env, chat-02 ran twice and printed identical rows both times — the chunked prefill's first
exact cross-load repeat on this card — and the env'd rows differ from the default-env rows on both sides (a
different configuration, not a repeatability failure). The load lines
(the 15.39 GiB expert pool, the plan shape) are identical across all runs, so the carrier is not the pool
size; what varies per load or per build is unidentified, and this measurement ticket did not chase it
further — that hunt is its own ticket.

Not measured here: the RTX 5060 Ti (`chudmax`), sm_120 hardware, the Metal build (the mode is CUDA-only —
`--backend metal` refuses it). If a fix is ever wanted, the shape the numbers suggest is an epsilon guard —
where the two paths disagree and the winner's margin sits under ~0.5 logits, take the decode path's pick (the
serving path's own) — that would have covered all 82 measured flips; it is a serving-behaviour change
and needs its own ticket, measurements and review. This ticket builds no fix.

## The Q8G32 trunk pack (2026-12-23)

The v1 pack keeps the trunk and lm_head as BF16: 118 tensors, 4,388,536,320 bytes (4.09 GiB) of the
19.51 GiB file. Q8G32 (container dtype 3) is an 8-bit group-32 format for those tensors: every group of 32
weights stores a 2-byte FP16 scale plus 32 symmetric int8 values — 34 bytes per group, 8.50 bits per
weight. By arithmetic alone the same weights take 4,388,536,320 × 8.5/16 = 2,331,409,920 bytes; what that
costs in output quality is what this section measures.

Build a Q8G32-trunk pack from the BF16 checkpoint:

```
c3_quantize <model-dir> --q8-trunk --out cascade3-q8g32-trunk.c3q
c3_quantize <model-dir> --q8-trunk --q8-trunk-no-embed --out cascade3-q8g32-trunk-noembed.c3q
```

`--q8-trunk` quantizes the trunk role to Q8G32 (the same 118 tensors `--keep-bf16-trunk` keeps), leaves
the routed experts Q4G32 and the exact tensors FP32, and never changes what a no-flag run builds.
`--q8-trunk-no-embed` keeps the embedding table exact so the embeddings decision can be reversed. The tool
prints the per-dtype buckets and the per-tensor relative-RMS reconstruction error (dequantized vs source),
worst 10, with the embedding table always on its own row.

Reading one: the CPU pack road dequantizes a Q8G32 tensor to FP32 at load — the same weights the CPU
reference always used, no new CPU kernel. A build that does not know dtype 3 (the shipped engines, the
Metal engine) refuses the pack with a clear line instead of misreading it. The CUDA trunk upload refuses a
Q8G32 pack for now; the CUDA loader and kernels are the next ticket.

Measured on the sandbox (i5-13500, 62 GB RAM, CPU backend only; pack built from
`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` BF16 shards at revision `69f8b672dd1512d2c3025183798d2276ef400c52`):

- **Pack size:** the Q8G32-trunk pack is **18,891,194,624 bytes (17.59 GiB)** beside the v1 pack's
  20,948,321,024 (19.51 GiB). Buckets: 237 FP32 (0.03 GiB), 5,888 Q4G32 routed experts (15.39 GiB, the
  same bytes as the v1 pack), 118 Q8G32 (2.171 GiB = 2,331,409,920 bytes, the arithmetic exactly). The
  embedding table alone is 374,341,632 bytes of the Q8G32 bucket.
- **Reconstruction:** the worst of the 118 Q8G32 tensors is 6.6e-3 relative RMS (shared_experts.up_proj
  tensors lead the list); the embedding table sits at 5.4e-3, below the worst 10.
- **Quality, on the fixed prompt set** (`tools/cascade3_prompts/`, the six `-short` files, 6 × 64 = 384
  teacher-forced positions, CPU backend, v1 pack vs Q8G32-trunk pack, `tools/cascade3_pack_compare.py`): 
  mean KL 0.0186, p99 KL 0.1139, max KL 0.3373 (json-02, position 4), top-1 agreement 96.6% (371 of 384).
  Per prompt file (mean KL / p99 / max / top-1): prose-01 0.0283 / 0.1466 / 0.2115 / 93.8%; prose-02
  0.0165 / 0.0895 / 0.0925 / 96.9%; code-01 0.0055 / 0.0298 / 0.0300 / 98.4%; code-02 0.0129 / 0.0734 /
  0.0936 / 96.9%; json-01 0.0168 / 0.1104 / 0.1407 / 95.3%; json-02 0.0314 / 0.2234 / 0.3373 / 98.4%.
- **Quality against NVIDIA's BF16 files** (2026-12-24, RTX 5060 Ti machine, CPU backend, the same six prompts): mean KL
  0.0680, top-1 agreement 88.8%. The shipped pack has 0.0670 and 88.8% in the same test, so the 8-bit trunk adds nothing
  that 384 positions can show. The table and the method are in
  [CASCADE3_QUANT_ROADMAP.md](CASCADE3_QUANT_ROADMAP.md#the-order-of-work), step 0.
- **The France check:** "The capital of France is" teacher-forced, the next-token argmax is id 6993 =
  " Paris" on both packs, with the same top-5 order.

No speed number and no VRAM-fit number exists for a Q8G32-trunk pack: this work measured bytes and output
quality only.

The follow-up ticket (PR 170's review thread, 2026-12-23) chased both effects. Its capture lives behind
`--path-parity` (`--parity-dump-dir DIR` writes the rows, the 53-point per-block residual streams and the
MoE routing ids as raw binaries; `--parity-prefill-twice` reruns the prefill pass in-process; the mode forces
`STRATA_C3_CUDA_GRAPHS=0` for the decode-side capture, which the graphs-parity mode shows is bitwise the
same road). `tools/cascade3_block_compare.py` does the comparisons. The experiments ran on the same sandbox
Ada and pack as the table above; 45+ fresh-process runs in total.

**Run to run: the spread did not come back.** Prose-02-short (64 ids), prose-02 (263 ids) and a 4,608-id
nine-chunk prompt tiled from prose-02 each ran five times in fresh processes with the default env and five
times with `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0` (the switches PR 170 used): every setting's
prefill rows came back bitwise identical across processes, and the in-process second prefill (from a
`reset_slot`) was bitwise identical to the first in every run. The pre-170 binary (the tree this section's
table was measured on, `4f55c250f`) also ran five fresh processes on prose-02 — all five identical (flips 8,
max_abs 4.018, mean_abs 0.1613), inside the band the original two runs spanned (flips 9 then 8, max_abs 3.213
then 3.532). Miss-heavy pool pressure (`--vram-experts-mb 200`, hit rate ~0.1%) and the dump capture's extra
device-to-host copies (a deliberate timing perturbation) changed neither the values nor the run-to-run
behaviour. Graphs on or off, pool on or off, one chunk or nine: no drift. What differs between settings is
deterministic: pool on vs pool off give different rows (see the single-expert A/B below), and the default
pool's flips/max_abs sit elsewhere in the same near-tie band (263 ids: pool on 7 flips / max_abs 4.075 /
mean_abs 0.1609; pool off 11 / 3.301 / 0.1641).

So the measured spread (flips 9 then 8) is not reproduced by this harness on a quiet card, in either
binary. The five named suspects:

| suspect | experiment | outcome |
| --- | --- | --- |
| CPU-miss pool thread order | the single-expert A/B below, pool at 8 threads vs 1 (bitwise equal); the default-env runs vs the both-switches runs (different rows, each stable) | **ruled out** as a run-to-run carrier |
| expert cache eviction / promotion order | the in-process double prefill (state that survives `reset_slot` rides pass 2) — bitwise identical; routing ids identical in all 23 MoE blocks, pass to pass and across processes | **ruled out** in this build |
| cuBLAS non-deterministic algorithms | the in-process double prefill is exact and fresh processes repeat bitwise, so per-process algo picks cannot be the carrier | **ruled out** |
| reads of scratch memory not fully written | the 64-id chunk (in a 512-token scratch) is bitwise stable run to run; the 64-id run's rows differ from the 263-id run's first 64 rows starting at block 0 at 2e-5 (reduction-order scale, the GEMM shape's K-split), the input row exactly equal — a shape effect, not garbage reads | **ruled out** |
| atomics or scatter-adds in the expert grouping | the trunk has 3 `atomicAdd` sites, all in the on-card sampler; the MoE combine sums each token's six rows in selection order; the routing top-k ids read back identically every run | **ruled out** |

A correction to the routing-id evidence (2026-12-23, found by reading the code, not by a new run): when a prompt
was longer than one chunk, each chunk's ids overwrote those of the chunk before, from the start of the routing-id
file, and the rest of the file stayed zero. The nine-chunk prompt is nine full chunks, so that comparison covered
its last 512 positions, not all 4,608; the one-chunk prompts were complete. The logits rows were compared at every
position, and the outcomes above rest on those. `--parity-dump-dir` now writes every chunk's ids. The nine-chunk
comparison was not repeated.

**The single-expert A/B** (the reviewer's cleanest proof, throwaway test under `.scratch/ab/`, one random
Q4G32 expert + one activation row through both roads): the card chain (`c3_q4g32_cuda_gemv` up ->
`c3_moe_cuda_squ_relu` -> down gemv) and the CPU pool (`C3CpuMoePool::run_experts`) give **different rows for
the same expert and the same input** — max abs 1.37e-2, mean abs 2.9e-3 on outputs of magnitude ~9e3
(relative ~1.5e-6, f32 reduction-order scale), bitwise different; the pool at 8 threads and at 1 thread is
bitwise identical. Both stages keep f32 `h`, so the difference is the dot-product reduction order (warp-lane
order vs the pool's AVX2 chunk order), deterministic per path. This is the pool-vs-card arithmetic
difference PR 170 reported, now pinned to one expert: any change in which experts ride the pool changes the
prefill's rows by exactly this kind of small, plausible-looking amount.

**Part B — where the prefill-vs-decode difference enters** (prose-02-short, 53 capture points: point 0 is
the trunk's input row, point 1+b is after block b; the block kinds follow
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`). Pool off (the clean card-vs-card compare; pool on
moves the table only slightly — first block past 1e-3 is point 3 either way, the final mean 0.340 pool on vs
0.376 pool off). The difference enters at the very first block (the Mamba-2 in_proj/out_proj GEMMs vs the
decode GEMVs' reduction order), passes 1e-3 at block 2, and grows fastest through the MoE blocks (block 4's
routed GEMV-vs-grouped-GEMM step jumps max_abs from 0.004 to 0.14) and the late trunk, reaching mean 0.38 by
block 51:

| block | kind | max abs | mean abs |
| --- | --- | --- | --- |
| input row | - | 0 (exact) | 0 (exact) |
| 0 | Mamba-2 | 3.69e-05 | 4.641e-07 |
| 1 | MoE | 0.0003693 | 1.449e-05 |
| 2 | Mamba-2 | 0.002758 | 2.864e-05 |
| 3 | MoE | 0.004291 | 7.278e-05 |
| 4 | Mamba-2 | 0.1418 | 0.0001059 |
| 5 | attention | 0.1416 | 0.0001614 |
| 6 | MoE | 0.07191 | 0.0002469 |
| 7 | Mamba-2 | 0.01771 | 0.0002913 |
| 8 | MoE | 0.043 | 0.0004637 |
| 9 | Mamba-2 | 0.1477 | 0.000529 |
| 10 | MoE | 0.2552 | 0.001457 |
| 11 | Mamba-2 | 0.2999 | 0.001718 |
| 12 | attention | 0.2821 | 0.00304 |
| 13 | MoE | 0.5233 | 0.00474 |
| 14 | Mamba-2 | 0.746 | 0.004929 |
| 15 | MoE | 0.5058 | 0.007134 |
| 16 | Mamba-2 | 0.505 | 0.007665 |
| 17 | MoE | 0.5888 | 0.01101 |
| 18 | Mamba-2 | 0.657 | 0.01148 |
| 19 | attention | 0.8367 | 0.01678 |
| 20 | MoE | 1.086 | 0.02501 |
| 21 | Mamba-2 | 0.5865 | 0.02506 |
| 22 | MoE | 0.8877 | 0.0337 |
| 23 | Mamba-2 | 1.306 | 0.03471 |
| 24 | MoE | 1.083 | 0.04381 |
| 25 | Mamba-2 | 1.245 | 0.04613 |
| 26 | attention | 1.067 | 0.04647 |
| 27 | MoE | 0.947 | 0.06938 |
| 28 | Mamba-2 | 2.762 | 0.07106 |
| 29 | MoE | 2.814 | 0.0884 |
| 30 | Mamba-2 | 3.62 | 0.0881 |
| 31 | MoE | 2.73 | 0.1033 |
| 32 | Mamba-2 | 2.581 | 0.1061 |
| 33 | attention | 3.119 | 0.1097 |
| 34 | MoE | 3.866 | 0.1256 |
| 35 | Mamba-2 | 5.776 | 0.1279 |
| 36 | MoE | 5.266 | 0.1523 |
| 37 | Mamba-2 | 6.131 | 0.1537 |
| 38 | MoE | 5.881 | 0.1746 |
| 39 | Mamba-2 | 8.214 | 0.1784 |
| 40 | MoE | 6.494 | 0.2029 |
| 41 | Mamba-2 | 9.013 | 0.2051 |
| 42 | attention | 8.249 | 0.2088 |
| 43 | MoE | 5.529 | 0.2349 |
| 44 | Mamba-2 | 7.266 | 0.2408 |
| 45 | MoE | 7.13 | 0.2698 |
| 46 | Mamba-2 | 7.727 | 0.2753 |
| 47 | MoE | 7.092 | 0.2954 |
| 48 | Mamba-2 | 8.935 | 0.3053 |
| 49 | MoE | 11.5 | 0.3233 |
| 50 | Mamba-2 | 19.31 | 0.3552 |
| 51 | MoE | 13.02 | 0.3764 |

**Cause, stated as strongly as the experiments support:** not found — the five suspects above are ruled
out, and the drift itself did not reproduce (45+ fresh-process runs, two binaries, five prompt shapes,
every pool/graph/dump setting bitwise-stable). What the experiments did establish: the pool's CPU-vs-card
arithmetic difference is real, per-expert, deterministic, and of exactly the magnitude that moves near-tie
top-1 picks; and everything measured here is deterministic once the pool setting is fixed. The surviving
explanation for the original spread is timing-dependent — the H2D-overlap promote path (a non-resident
expert's copy racing its first use) or any other effect that only fires under GPU contention, which the
quiet-card reruns could not exercise. Unconfirmed: no experiment here caught it firing.

**What a fix would look like — upstream's two precedents, read not implemented.** Upstream v0.2.39 met the
same problem in two engines and chose policy over bit-equality. The DeepSeek V4.1 engine picks the prompt's
path from the prompt length alone against one fixed number (`engine/src/dsv41/ds4_pick_rule.hpp`:
`prompt_uses_flow(tokens, kPromptFlowMin = 96)`, an env-overridable constant — "the two paths round
differently", so one prompt always takes one path on every box and gives the same bits). The nemochonk SYCL
engine instead pinned one accumulation order for the grouped MoE across all prefill rounds, hits and
staged misses alike (commit `5e70083d2`: K_SPLIT always false — "prefill FP32 accumulation order is 100%
invariant to VRAM residency & expert pool size (zero 1-ULP drift)").

The SYCL shape fits Cascade-3: the run-to-run carrier here is residency (the single-expert A/B pins the
pool-vs-card rounding difference at max abs 1.37e-2 per expert), and one FP32 accumulation order shared by
the CPU pool and the card would make the result stop depending on which experts are resident — the same
guarantee upstream bought there. The dsv41 shape does not map: Cascade-3 cannot pick one path per prompt,
because a served request runs BOTH paths (the prompt must prefill in chunks for speed and the generation
decodes token by token), so the prefill-vs-decode near-tie flips stay the documented standing tolerance;
a dsv41-style rule could only pin which experts ride the pool per request — a variant of the same
residency-invariance goal, weaker than fixing the order itself. Neither is implemented here: bit-equal
dot products across warp-lane and AVX2-chunk orders is a design change needing its own ticket,
measurements and review.

## Host syncs in prefill (2026-12-23)

How much of a prefill's wall time the host spends blocked in the sync call sites of
`c3_gpu_engine.cu`, measured with a local profiler patch (not committed; default off) that wraps
each of the 20 sync call sites with `CLOCK_MONOTONIC` under `STRATA_C3_SYNC_PROF=1`. One cold
greedy prefill of a 4,608-token LCG prompt (the parity-prompt LCG shape, seed `0x5eedc0de`), a
fresh process per run, `STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0`, chunk 512 (9
chunks). Engine at `main` `78b1b5539`; sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, driver
580.126.09, CUDA runtime 13.0.2). The command:

    STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0 STRATA_C3_SYNC_PROF=1 \
      strata-cascade3 --serve --pack cascade3-q4g32-bf16trunk.c3q
    # stdin: GEN 1 seed=77 <the 4,608 ids>; the window runs from READY to the final "PP 4608 4608"

Five runs: prefill 5133, 5144, 5149, 5133, 5142 ms; blocked in syncs 4808, 4837, 4851, 4829,
4838 ms — a 93.7-94.2% share. The sites that fired:

| site | calls per prefill | ms each | share of blocked |
| --- | --- | --- | --- |
| the MoE routing-ids readback (prefill_chunk, one per block per chunk) | 207 | ~23.2 | 99.6% |
| the greedy tail's argmax readback (prefill_chunk, last chunk only) | 1 | 14-15 | 0.3% |
| the interior checkpoint's state save (save_slot_states, grid 4096) | 1 | 11.3-11.6 | 0.2% |

`ensure_kv_capacity` never fired (the KV tier is sized at load) and the checkpoints save states
only, so `save_slot_kv_prefix` did not fire either; the end-of-prompt save (0.35 ms) lands after
the final PP line. Chunk 1's blocks block 44-66 ms each (the cold-expert streaming drain); later
chunks settle at ~12-23 ms with a growing share (the attention prefill's KV cost grows with
position).

**The blocked time is drain, not idle.** `nvidia-smi` sampled at 200 ms during run 5: 24
consecutive samples at 98-99% SM utilization = the ~4.8 s prefill window, while the request
streamed 17.5 GiB of cold experts (3,276 misses, 85.1% hit rate, 3.81 MiB/token). The removable
part — sync/wake overhead and the host's post-copy bucketing gap — is bounded at ~1-2% of
prefill, under the 3% gate: no engine change.

Upstream `421e3dc85`'s two prefill-sync fixes have no target here: the greedy argmax already
rides its one sync (copy and sync in one round trip; intermediate chunks skip the tail entirely —
the serve passes `need_logits` only on the last chunk), and the between-chunk host syncs are the
two checkpoint saves (11.5 + 0.35 ms). The 207 routing readbacks are required by the host-side
bucketing. The one idea worth a future ticket, with no number promised: keep the GPU fed across
each routing sync by enqueuing the id-independent shared-expert chain before the readback.

Not run: RTX 5060 Ti (`chudmax`, the official-benchmark card), Metal build, sm_120 hardware,
sampled requests. Pack: `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`
`cascade3-q4g32-bf16trunk.c3q`, sha256 `7078e81d…d6b09`.

## Where prefill time goes, by block kind (2026-12-23)

Machine: the Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, CUDA 13.0.2) — not the 5060 Ti. The
question came from the 5060 Ti (`docs/chudmax-sessions/2026-12-23.md`): there a 44,303-token
Cascade-3 prompt averaged 356 tok/s over its first 32,768 tokens and then ran out of memory.
NemoChonk Compact read the same conversation (39,982 tokens in its tokenizer) at about 1,130 tok/s,
and prompts of 2,999 and 12,057 tokens at 1,092 and 1,233 tok/s. NemoChonk activates more parameters
per token (A7B vs A3B), so "less work" is not the explanation.

Measured on the engine of `main` `0f6fb4ce5` (0.1.90.1; the commit is from the ticket's notes on
the `helix-specs` branch, not from the runs' output) with local patches that are not in the tree: a
profiler for the per-kind and per-chunk numbers, and changed constants for Table 3's 1,024 row. So
these tables cannot be made again from a commit alone. The driver version was not written down.
Command:
`STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0 strata-cascade3 --serve --pack
cascade3-q4g32-bf16trunk.c3q --ctx 65536`, then stdin `GEN 1 seed=77 <ids>`; ids are the engine's
own parity LCG (the default prompt of `--prefill-parity`, seed `0x2545F4914F6CDD1D`), 4,608 and
32,768 long. The profiler patch (`STRATA_C3_BLOCK_PROF=1`, a switch no committed build has) wraps
every block kind's segments in CUDA events on the engine's stream and prints one line per chunk.
Events measure queue-to-finish on the stream, not pure kernel time; copy events ride
whichever stream the copy is on, so copy time overlaps compute and shares need not add to 100%.
Three fresh-process runs per number below (medians); the profiler costs +1.4% (unset 5,072 /
5,103 / 5,082 ms, set 5,173 / 5,144 / 5,155 ms on the 4,608-token prompt) — under the 2% gate, so
the shares stand. Timeouts sized from untimed smoke runs and stated: 300 s for the 4,608 runs
(smoke ~20 s wall incl. load), 600 s for the 32,768 runs (smoke ~83 s).

### Table 1 — per-kind GPU time per chunk (median of 3; ms, share of the chunk wall)

| chunk | wall | Mamba-2 | MoE resident GEMMs | MoE cold + shared + router | attention |
| --- | --- | --- | --- | --- | --- |
| 4,608-tok prompt, chunk 1 (pool cold fill) | 1,335 | 78 (6%) | 1,197 (90%) | 41 (3%) | 12 (1%) |
| 4,608-tok prompt, chunk 9 | 552 | 91 (16%) | 210 (38%) | 58 (11%) | 185 (33%) |
| 32,768-tok prompt, chunk 17 (pos 8,704) | 728 | 89 (12%) | 206 (28%) | 66 (9%) | 360 (49%) |
| 32,768-tok prompt, chunk 64 (pos 32,768) | 1,716 | 85 (5%) | 196 (11%) | 52 (3%) | 1,376 (80%) |

Whole-prompt totals (sum of per-chunk medians): at 4,608, resident GEMMs 57%, attention 18%,
Mamba-2 15%; at 32,768, attention 64%, resident GEMMs 22%, Mamba-2 8%. Idle (the routing
readback's wake + bucketing) is 7.6-10 ms per chunk, 1-2% — the host-sync section's bound. Within
Mamba-2 the SSM scan is ~62-67 of the block's ~85-91 ms (in_proj ~11); within attention the kernel
is nearly all of it (1,373 of 1,376 ms at chunk 64).

### Table 2 — expert traffic per chunk (median of 3)

| run | pool the engine printed | chunk | hit rate | GiB streamed in the chunk |
| --- | --- | --- | --- | --- |
| stock 20 GB card | 2,592 slots × 5.35 MiB | 1 | 5.5% | 12.33 (the pool fill) |
| stock 20 GB card | 2,592 slots | 2 | 92.1% | 1.01 |
| stock 20 GB card | 2,592 slots | 9 | 94.6% | 0.70 |
| room-limited (16 GB shape) | 1,784 slots × 5.35 MiB | 1 | 5.5% | 12.33 |
| room-limited (16 GB shape) | 1,784 slots | 2 | 70.6% | 3.78 |
| room-limited (16 GB shape) | 1,784 slots | 9 | 69.9% | 3.87 |

The room-limited run is the 4,608-token prompt repeated with `vram_hog 0 4096 3600`
(`tools/release_grid/vram_hog.cu`) holding 4,096 MiB: 15,369 of 20,475 MiB free at start, and
the engine printed pool 9,548.93 MiB = 1,784 slots — near the 16 GB card's field shape (1 slot,
15,546 of 16,311 MiB held). Whole-prompt: stock streams 18.1 GiB at an 85% hit rate; the
room-limited run streams 41.7 GiB at 63.3% and prefills 28% slower (6,863 / 7,103 / 7,046 ms =
671 / 649 / 654 tok/s vs 903-908 stock); the 32,768 stock prompt streams 65.7 GiB total.

### Table 3 — the curve, and the chunk-size knob

Per-chunk tok/s across the 32,768-token prompt (stock chunk 512, median of 3): 1,194 (chunk 2) →
961 (8) → 723 (16) → 493 (32) → 373 (48) → 298 (64). Only attention grows with position (35
ms/chunk at position 1,024 → 1,376 at 32,768, linear); Mamba-2 (85-91) and the resident GEMMs
(196-242) stay flat.

At that commit the chunk knob was three compile-time constants with no flag:
`kC3ServePrefillChunk = 512` (`c3_main.cpp`), `kC3GpuPrefillMaxTokens = 512`
(`c3_gpu_engine.hpp`), and the serve loop's 1,024-token checkpoint grid clip. (It is an option now:
the next section.) Testing 1,024 meant locally patching those constants (plus the scratch budget
192 → 384 MiB and `kGpuScratchBytes` 240 → 432 MiB), uncommitted like the profiler:

| chunk | 4,608 median | tok/s | 32,768 | tok/s | pool slots the engine printed |
| --- | --- | --- | --- | --- | --- |
| 512 (stock) | 5,082 (profiler off) | 907 | 69,656 | 470 | 2,592 |
| 1,024 (constants patched, uncommitted) | 4,703 | 980 | 61,974 | 529 | 2,510 |

+8.1% at 4,608 (4,703 against 5,082 ms) and +12.4% at 32,768 for 82 fewer pool slots. This section
said +9.6% at 4,608 before: that is against 5,155 ms, the 512 median with the profiler on. The
ticket's plan had the profiler on for every run, but its results do not say whether it was on for
the 1,024 runs or for the two 32,768 medians. If it was on for the 1,024 runs, +9.6% is the
like-for-like figure.
NemoChonk runs 1,024-4,096 chunks on this class of card.

### How NemoChonk does the same three things (read, not copied)

- **Grouped MoE prefill on tensor cores.** The grouped prefill experts path
  (`ncx_expert_grouped.inc`, TF32 mma grouped by expert; `ncx_expert_grouped_i8.inc`, INT8
  mma.sync m16n8k32; `ncx_iq_experts.cuh` was not in the tree then and was not read) runs all
  experts' rows for a chunk through one grouped mma pass instead of per-group GEMM calls. Upstream
  measured it where it applies: 3090 4096-token prefill 745 → 1,192 tok/s, DGX Spark 181 → 884
  (`ncx_arch.hpp`, measured table). Cascade-3 has no equivalent: it runs a dequant pass plus two
  cuBLAS BF16 GEMMs per resident expert group per chunk. Table 1 sizes what a grouped pass could
  attack at most: the resident-GEMM share (57% of a 4,608 prefill, 22% at 32,768).
- **Prefill chunk auto-scaling by VRAM headroom.** NemoChonk picks a per-class `default_tmax`
  (2,048 for Ada and small Blackwell, measured "prefill 32K +15%, decode -2%" on the 5060 Ti
  class) and clamps it down when the plan is tight (`plan_tight` in `ncx_main.cu`: auto Q8_0 KV →
  Tmax 512 → auto Q4_0 KV → Tmax 256); its pool prefill defaults to 4,096 (`NCX_PP_CHUNK`).
  Cascade-3's chunk was one fixed 512 with no headroom coupling at that commit. Table 3's knob row
  sizes the ceiling of the simplest version: +8.1% / +12.4% measured for a fixed 1,024.
- **Borrowing hot expert slots for prefill staging ("[pp-pool]").** For a prefill, NemoChonk
  evicts the coldest hot slots and carves the big-chunk row scratch out of their VRAM, so every
  expert streamed over PCIe serves 4,096 rows instead of the decode-time Tmax, and the first
  decode step puts the same slots back (`Engine::pp_begin` and `Engine::pp_end` in `ncx_main.cu`).
  Cascade-3 allocates its row scratch once at init and never borrows pool VRAM for it; on a
  16 GB-shaped pool the streaming cost is the measured room-limited delta (28% at 4,608), which
  a borrow path plus a bigger chunk attacks.

### Is part of the gap architecture-forced? Yes — attention

The 6 attention blocks are full causal attention over everything so far; the engine has no DSA
indexer (NemoChonk caps its attention at top-2048 KV per token, `dsa_topk = 2048`). The measured
curve is linear in position and attention is 64% of the whole 32,768-token prefill (80% of the
last chunk). The growth with position is forced by the model: sparse attention would change
outputs. The constant is not shown to be forced: this section did not compare the attention
kernel's speed with the card's memory bandwidth or with another full-attention kernel, so a
faster kernel for the same math is an open question, not a ruled-out one. The Mamba-2 scan, by contrast, is sequential in time only in this kernel (the `for t`
loop in `c3_gpu_ssm_chunk_kernel`); the reference formulation (chunk-128 scan) and NemoChonk's
WY-style recurrence prefill (`gdp_wy`) parallelize over time, so it is a kernel-design gap, not
an architecture force — its ceiling is the Mamba-2 share, 8% at 32,768 / 15% at 4,608.

Follow-up tickets, ranked by the share of prefill time they attack (no speed promise in any):

1. Raise or auto-scale the serving chunk (the constants above; measured +8.1% / +12.4% as a
   local patch). Attacks the per-chunk overheads and the streaming amortization.
2. Grouped/tensor-core resident-expert prefill (or dequant-once per chunk). Attacks the
   resident-GEMM share: 57% at 4,608, 22% at 32,768.
3. Chunked-scan Mamba-2 SSM kernel (WY-style). Attacks the Mamba-2 share: 15% at 4,608, 8% at
   32,768.

Not ranked, because nothing here sizes it: a look at the full-attention prefill kernel itself
(64% of a 32,768-token prefill). It needs its own measurement first.

Not run: RTX 5060 Ti, Metal.

### What limits the attention kernel: measured (2026-12-24, no kernel change)

The "not ranked" item above, sized. Machine: the Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`,
6,144 CUDA cores by NVIDIA's datasheet, so 48 SMs of 128; driver 590.48.01, CUDA 13.0.2), ncu 2025.3.1.0. The kernel is the
shipped `c3_gpu_attn_prefill_tiled_kernel<4>`: one block per (KV head, 4-token query tile), 512
threads, grid (2, 128) for a 512-token chunk. `c3_gpu_attn_prefill_cuda_test` drives it once per
case on a synthetic cache; counting matching launches from 0, launch 31 is position 4,096 with 512
tokens and launch 39 is position 16,384 with 512 (the sector counts below confirm both). Full
profiling is refused on this sandbox — `ERR_NVGPUCTRPERM - The user does not have permission to
access NVIDIA GPU Performance Counters on the target device 0` (fix needs an administrator, see
https://developer.nvidia.com/ERR_NVGPUCTRPERM) — so the numbers below come from ncu's
permission-free source metrics plus timed runs. The card ran at its power envelope during the
measurements: 68 W drawn, SM 1,860 of 3,105 MHz, memory 6,801 of 7,001 MHz (272 of 280 GB/s).

Registers (`ptxas --resource-usage`, CUDA 13.0.2, Release; both heights are always compiled, the
shipped one is 4):

| arch | height 4 | height 8 |
| --- | --- | --- |
| `sm_89` (this card) | 72 regs | 128 regs |
| `sm_120` (5060 Ti) | 64 regs | 96 regs |

No spill in any row, 8 KiB shared memory per block. The `sm_120` rows reproduce the earlier
report; `sm_89` was never recorded before. At height 4 on `sm_89` one block takes 36,864 of the
SM's 65,536 registers — one block per SM, 16 of 48 warps resident (33% occupancy, 4 warps per
scheduler).

Counters per launch (one profile each; a sector is 32 bytes):

| case | warp instructions | L2 sectors | K/V read volume | predicted |
| --- | --- | --- | --- | --- |
| pos 4,096, 512 tok | 4.884 G | 18.358 M | 0.587 GB | 0.57 GB |
| pos 16,384, 512 tok | 18.668 G | 68.690 M | 2.198 GB | 2.18 GB |

The instruction count grows 3.82x with position — the same factor as the time (next table), so
the kernel's cost is its instructions, not its memory traffic: the 2.198 GB of requests over
~115 ms is 19 GB/s, 7% of the card's 272 GB/s, and the launch's unique bytes are only ~16 MB.

Timed twin runs (same kernel body, but the K/V token index wrapped so every read lands in L2, or
in L1; 10 launches each, two passes, sync around every launch; means of 20, spread in parens):

| pos 16,384 | mean ms | vs shipped | pos 4,096 | mean ms | vs shipped |
| --- | --- | --- | --- | --- | --- |
| shipped | 114.8 (110.7-119.0) | — | shipped | 30.6 (28.0-34.5) | — |
| reads land in L2 (wrap 1,024) | 113.7 (111.1-116.1) | -1.0% | wrap 1,024 | 29.5 | -3.6% |
| reads land in L1 (wrap 16) | 111.7 (110.3-113.3) | -2.7% | wrap 16 | 29.3 | -4.2% |

The twin instruction counts match the shipped kernel's within 1% (18.685 G and 18.549 G against
18.668 G), so the compiler did not drop the wrapped reads. Time ratio 16,384/4,096 = 3.75x
(arithmetic said 3.8x).

**Which reading holds: the second one — the kernel is limited inside the core, not by memory.**
Wrapping every K/V read into L1 (the strongest possible memory fix) saves only ~3%. Issue slots
are not saturated either: 18.668 G warp-instructions over 114.8 ms against 48 SMs x 4 schedulers
x the measured 1.86 GHz is ~46% busy (derived from measured time and clock — the profiled
"issue slots busy" was refused, so treat 46% as arithmetic, not a counter). It is an average over the
whole launch: 256 blocks on 48 SMs, one at a time, leave part of the card idle in the last round. The
rest of the time the core waits, and only one block (16 warps) is there to fill the gap.

**What to try next: raise occupancy — fewer registers per thread or smaller blocks, so more warps
are resident.** This is the best candidate, not a proven cause: nothing here ran with more warps, and
46% lies between the ticket's two marks (under "mostly idle" it wanted less, for an instruction diet 70% or
more). A taller tile is ruled out on this card: with every read served from L1 the kernel is only ~3% faster.
**On the RTX 5060 Ti the case is different already:** `sm_120` needs 64 registers, so by arithmetic two blocks
fit on an SM there. Time the kernel on that card before changing it for that card. Any change that follows from this still needs the
full quality gates — Golden-36 KLD/top-1 and greedy parity — because a shape change moves the
floating-point order.

Commands (from the repository root; the `sm_120` build is compile-only and never runs):

```sh
mkdir -p .scratch/cudalibs
for A in 89 120; do docker run --rm -v "$PWD:/w" -w /w nvidia/cuda:13.0.2-devel-ubuntu24.04 sh -c "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build >/dev/null && cmake -S engine/src/cascade3/gpu -B .scratch/attn-$A -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$A -DCMAKE_CUDA_FLAGS=--resource-usage && cmake --build .scratch/attn-$A --target c3_gpu_attn_prefill_cuda_test && cp -a /usr/local/cuda/lib64/libcudart.so.13* /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/libcublasLt.so.13* /usr/lib/x86_64-linux-gnu/libstdc++.so.6* .scratch/cudalibs/"; done
export LD_LIBRARY_PATH="$PWD/.scratch/cudalibs"
timeout 120 .scratch/attn-89/c3_gpu_attn_prefill_cuda_test
timeout 600 .scratch/ncu/ncu -k c3_gpu_attn_prefill_tiled_kernel -s 31 -c 1 --clock-control none --metrics inst_executed,thread_inst_executed,memory_l2_theoretical_sectors_global --log-file .scratch/fallback-4096.txt .scratch/attn-89/c3_gpu_attn_prefill_cuda_test
# again with -s 39; the twin-timing harness is throwaway scratch and is not committed
```

Not run: the full ncu section set (refused, needs an administrator), the RTX 5060 Ti (`sm_120`,
compile-only here), Metal, a served model (no pack was downloaded), height 8 execution, and the
KV-quant kernels.

## Serving prefill in 1,024-token chunks, opt-in (2026-12-23)

The chunk knob from the ranked list above is now a real option: `strata-cascade3 --serve
--prefill-chunk N` (env `STRATA_C3_PREFILL_CHUNK`), `N` is 512 (the default — with no flag the
serving path is byte-for-byte what it was) or 1024. The engine sizes its row scratch from the
ask at init (165.4 MiB of chunk scratch at 512, 330.9 MiB at 1024, plus the step scratch and
the cuBLAS workspace), and the pool sizing and the `[c3] PLAN` line subtract the same number
(one source: `plan::c3_serve_scratch_bytes`; static_asserts pin both sums), so the printed slot
count is the truth. The `[c3] PLAN` line now subtracts the scratch at the default too — 16 GiB
nominal scenario: experts 2,717 (main) → 2,672 (this build, no flag) → 2,641 (`--prefill-chunk
1024`). The 1,024-token checkpoint grid is untouched; with chunk 1024 every full chunk ends on
a grid point anyway.

Fallback: when the plan says 1024 would push the expert pool below 90% of the 512 plan's pool,
the serve falls back to 512 with one line and never fails startup:
`gpu: --prefill-chunk 1024 would leave the expert pool at 107 slots (512's plan holds 138);
serving with 512` — shown live with a 13 GiB `vram_hog` holding VRAM (the serve then completed
a full GEN on the 107-slot pool). Why 90: the measured cost of the bigger scratch on this card
class is about 2-3% of the pool (1,860 → 1,829 slots room-limited), so three times the measured
loss is the guard; a card that would lose a tenth of its pool to a scratch resize is starved
for the knob.

Machine: the Helix sandbox RTX 4000 SFF Ada 20 GB (`sm_89`, CUDA 13.0.2), pack sha256
`7078e81d…d6b09`. Commands: the serve as in the section above plus `--prefill-chunk 1024` (or
not), stdin `GEN 200 <ids>` (the decode is the first 200 tokens after the prefill);
`vram_hog 0 4096 3600` for the room-limited 16 GB shape. Fresh process per run; `STRATA_CPU_EXPERTS=0
STRATA_CPU_PREFILL_MAX_TOKENS=0`; every run reported, none picked.

Prefill ms, three fresh runs per cell (median in parens):

| prompt, shape | chunk 512 | chunk 1024 | median Δ |
| --- | --- | --- | --- |
| 4,608, stock | 5569 / 5339 / 5374 (5374) | 4610 / 4532 / 4608 (4608) | **+16.6%** |
| 4,608, room-limited | 6745 / 6572 / 6572 (6572) | 5206 / 5197 / 5169 (5197) | **+26.5%** |
| 32,768, stock | 71493 / 71993 / 72682 (71993) | 62913 / 63120 / 62829 (62913) | **+14.4%** |
| 32,768, room-limited | 80267 / 80770 / 81619 (80770) | 68643 / 67868 / 67920 (67920) | **+18.9%** |

Decode tok/s over the same runs (first 200 tokens; 512 then 1024): 39.13/39.10/38.97 vs
38.06/38.95/38.89 (4,608 stock), 38.37/38.48/38.59 vs 38.62/37.96/38.80 (4,608 room-limited),
31.25/31.18/31.20 vs 30.63/30.69/30.64 (32,768 stock), 31.67/31.58/31.63 vs 31.15/31.18/31.13
(32,768 room-limited). Decode is 0.5-1.8% slower at 1024 — the pool is ~31 slots smaller (hit
rate 93.3 → 92.3% and 84.1 → 85.6% at 4,608, 93.7 → 90.6% and 75.7 → 73.6% at 32,768).

Parity (`--path-parity --pack … --parity-tokens-file ids --parity-dump-dir D`, rows compared
with a small host tool; max abs / mean abs / top-1 agreement of the per-position next-token
logits). The ids are generated, not real text: the engine's parity LCG (the default recipe
behind `--parity-tokens-file`, seed `0x2545F4914F6CDD1D`), uniform over the 131,072-token vocab
- a real-text prompt routes the experts unevenly and would make its own float noise:

- No flag vs `main` at 4,608: all 4,609 rows byte-identical on both paths (rows_prefill and
  rows_decode) — max abs 0, top-1 agreement 1.0. The default path is exactly main's.
- Chunk 1024 vs 512, 4,608: max abs 8.107, mean abs 0.0755, top-1 agreement 93.0% (322 of
  4,609 rows pick a different argmax). Chunk 1024 vs 512, 8,192: 7.574 / 0.0821 / 91.6%.
  The difference does not accumulate along the prompt (per-half means 0.073 and 0.078) and is
  the same order as the chunked-vs-sequential path delta the engine already tolerates (the
  within-run `--path-parity` reports: 6.3-7.8 max abs at 512, 7.6-8.6 at 1024). Greedy
  generation after the prefill: the first token agrees at 32,768 in both shapes (stock and
  room-limited), and the 200-token continuations match tok/s to noise.
- 32,768: the full-rows dump does not fit this sandbox (the dump vectors plus the 15.4 GiB
  pinned store need ~89 GB of host RAM; the OOM killer stops the run). What ran: the
  within-run reports at both chunks (above) and the first-token agreement.

Plain answer: on this card, 1,024 chunks prefill faster in every shape measured — bigger gains
where the pool is tighter (the 16 GB-like shape) — and pay 0.5-1.8% on decode. This cross-chunk
difference is the same effect the "Prefill path vs decode path" section above already measured
between the chunked and sequential shapes - different GEMM batch shapes over the same math, not
a new defect. Whether 1,024 should become the default waits for the same runs on the RTX 5060
Ti (`chudmax`) AND a quality comparison of both chunk sizes against the sequential path - the
default stays 512 in this PR.

Not run: RTX 5060 Ti, Metal, the 32,768 full-rows dump compare (RAM; the within-run pair plus
the first-token agreement stand in).

## Smaller routed experts: the quality cost (2026-12-23)

The routed experts are 15.39 GiB of the 19.51 GiB v1 pack (2,944 experts x 5,612,544 B at Q4G32's
4.5 bpw). This section measures what two smaller **affine** expert formats cost in output quality.
Part 2 (the Lloyd-Max table format and the mixed-by-role packs) is its own ticket and will use the
per-block table below. No GPU kernels were written, and no speed or VRAM-fit number exists for a
smaller-expert pack: this work measured bytes and output quality only.

The two formats (container dtype 4 and 5): groups of 64 weights, unsigned 3-bit (Q3G64A) or 2-bit
(Q2G64A) codes, affine `w = min + q * scale` with the group's FP16 min and scale — 28 bytes per
group (3.5 bpw) and 20 bytes (2.5 bpw). The quantizer computes `q` against the stored FP16 pair
(dequant-exact), a deliberate departure from Q4G32/Q8G32's q-from-float-scale. Rows are fixed
strides a GPU kernel could read in place; each expert's two matrices stay back to back.

Build commands (the trunk stays BF16 in every pack, so the comparison isolates the experts):

```
c3_quantize <model-dir> --keep-bf16-trunk --expert-dtype q3g64a --out cascade3-q3g64a.c3q
c3_quantize <model-dir> --keep-bf16-trunk --expert-dtype q2g64a --out cascade3-q2g64a.c3q
```

Pack bytes, measured (the v1 pack's numbers beside them):

| pack | pack bytes | routed-expert bytes | expert bpw | pack GiB |
| --- | --- | --- | --- | --- |
| v1 (Q4G32 experts) | 20,948,321,024 | 16,523,329,536 | 4.5 | 19.51 |
| Q3G64A experts | 17,276,470,016 | 12,851,478,528 | 3.5 | 16.09 |
| Q2G64A experts | 13,604,619,008 | 9,179,627,520 | 2.5 | 12.67 |

All three exactly match the byte arithmetic (a Q3G64A expert slot is 2 x 2,182,656 B, a Q2G64A one
2 x 1,559,040 B).

Reconstruction, per MoE block — relative RMS (dequantized vs source, the block's 128 matrices
pooled per role), the `c3_quantize` summary over the three expert formats:

| block | Q4G32 up | Q4G32 down | Q3G64A up | Q3G64A down | Q2G64A up | Q2G64A down |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0046e-01 | 9.7506e-02 | 2.0272e-01 | 1.9343e-01 | 4.8301e-01 | 4.5347e-01 |
| 1 | 9.8117e-02 | 9.7149e-02 | 1.9423e-01 | 1.9543e-01 | 4.5499e-01 | 4.6125e-01 |
| 2 | 9.7765e-02 | 9.7734e-02 | 1.9352e-01 | 1.9459e-01 | 4.5309e-01 | 4.5708e-01 |
| 3 | 9.7750e-02 | 9.7653e-02 | 1.9352e-01 | 1.9334e-01 | 4.5315e-01 | 4.5323e-01 |
| 4 | 9.7745e-02 | 9.7774e-02 | 1.9353e-01 | 1.9306e-01 | 4.5313e-01 | 4.5233e-01 |
| 5 | 9.7992e-02 | 9.7957e-02 | 1.9393e-01 | 1.9343e-01 | 4.5404e-01 | 4.5300e-01 |
| 6 | 9.7861e-02 | 9.8038e-02 | 1.9365e-01 | 1.9349e-01 | 4.5338e-01 | 4.5307e-01 |
| 7 | 9.8211e-02 | 9.8058e-02 | 1.9429e-01 | 1.9374e-01 | 4.5488e-01 | 4.5365e-01 |
| 8 | 9.8229e-02 | 9.7948e-02 | 1.9433e-01 | 1.9357e-01 | 4.5496e-01 | 4.5319e-01 |
| 9 | 9.8844e-02 | 9.8233e-02 | 1.9538e-01 | 1.9419e-01 | 4.5743e-01 | 4.5463e-01 |
| 10 | 9.8082e-02 | 9.7943e-02 | 1.9405e-01 | 1.9356e-01 | 4.5431e-01 | 4.5318e-01 |
| 11 | 9.8312e-02 | 9.7883e-02 | 1.9444e-01 | 1.9358e-01 | 4.5522e-01 | 4.5322e-01 |
| 12 | 9.8687e-02 | 9.8075e-02 | 1.9511e-01 | 1.9393e-01 | 4.5675e-01 | 4.5402e-01 |
| 13 | 9.8205e-02 | 9.7925e-02 | 1.9426e-01 | 1.9367e-01 | 4.5476e-01 | 4.5340e-01 |
| 14 | 9.8052e-02 | 9.7752e-02 | 1.9398e-01 | 1.9341e-01 | 4.5410e-01 | 4.5281e-01 |
| 15 | 9.7841e-02 | 9.7645e-02 | 1.9362e-01 | 1.9323e-01 | 4.5327e-01 | 4.5241e-01 |
| 16 | 9.7610e-02 | 9.7548e-02 | 1.9320e-01 | 1.9304e-01 | 4.5231e-01 | 4.5195e-01 |
| 17 | 9.7584e-02 | 9.7522e-02 | 1.9316e-01 | 1.9300e-01 | 4.5220e-01 | 4.5185e-01 |
| 18 | 9.7551e-02 | 9.7419e-02 | 1.9309e-01 | 1.9284e-01 | 4.5203e-01 | 4.5148e-01 |
| 19 | 9.7505e-02 | 9.7365e-02 | 1.9301e-01 | 1.9275e-01 | 4.5185e-01 | 4.5127e-01 |
| 20 | 9.7597e-02 | 9.7425e-02 | 1.9316e-01 | 1.9285e-01 | 4.5219e-01 | 4.5153e-01 |
| 21 | 9.7519e-02 | 9.7535e-02 | 1.9303e-01 | 1.9306e-01 | 4.5189e-01 | 4.5204e-01 |
| 22 | 9.7490e-02 | 9.8127e-02 | 1.9298e-01 | 1.9409e-01 | 4.5178e-01 | 4.5455e-01 |

The two roles sit at nearly the same error in every format (the worst-10 tensors: Q4G32 all
up_proj at 1.02-1.04e-1, Q3G64A's worst 2.271e-1 and Q2G64A's worst 5.665e-1, both block 3
down_proj), so the mixed-by-role choice in part 2 will rest on the logits-level numbers below more
than on a per-role reconstruction gap.

Quality, on the fixed prompt set (`tools/cascade3_prompts/`, the prose-01, prose-02, code-01 and
json-01 `-short` files, 4 x 64 = 256 teacher-forced positions per pair, CPU backend, every
candidate measured against the Q4G32-experts v1 pack with `tools/cascade3_pack_compare.py`):

| prompt file | mean KL | p99 KL | max KL | top-1 agreement |
| --- | --- | --- | --- | --- |
| prose-01 | 0.2986 (q3) / 1.1582 (q2) | 1.2758 / 4.8126 | 1.3380 / 4.9832 | 76.6% (q3) / 53.1% (q2) |
| prose-02 | 0.1816 (q3) / 0.5943 (q2) | 1.4755 / 3.3010 | 2.6650 / 4.2190 | 71.9% (q3) / 56.2% (q2) |
| code-01 | 0.1287 (q3) / 0.5057 (q2) | 0.6947 / 3.4660 | 0.7722 / 5.1536 | 82.8% (q3) / 57.8% (q2) |
| json-01 | 0.1897 (q3) / 0.7456 (q2) | 1.6832 / 4.6837 | 1.7365 / 4.8202 | 81.2% (q3) / 56.2% (q2) |

Every row is Q4G32-experts v1 -> the affine pack on the same teacher-forced ids. For scale: the
**Q8G32 trunk** change (a trunk-only quant, the same harness and prompt set, 384 positions,
`docs/CASCADE3.md`, "The Q8G32 trunk pack") measured mean KL 0.0186 and **96.6%** top-1 agreement
(371 of 384). Against that scale, even the best affine row (code-01, Q3G64A, 82.8%) disagrees on
3-5x more positions, and Q2G64A disagrees on more positions than it agrees on.

The France check: "The capital of France is" teacher-forced, the next-token argmax is id 6993 =
" Paris" on all three packs (v1's from the Q8G32 section's measurement above; the Q3G64A and
Q2G64A packs' measured here, top-2 1261 and 2880). One strong-prior token is not sensitive
evidence against a large KL — the table above is the evidence.

Machine and commands: the sandbox (i5-13500, 62 GB RAM, CPU backend only), 2026-12-23. Packs built
from `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` BF16 shards; the v1 pack is the shipped
`cascade3-q4g32-bf16trunk.c3q` (SHA-256 `7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09`).
Per position row:

```
strata-cascade3 --logits-dump <out>.c3logits --pack <pack> \
    --parity-tokens-file tools/cascade3_prompts/<name>-short.ids --backend cpu --expert-cache-mb 16384
python3 tools/cascade3_pack_compare.py <v1-dump> <cand-dump> --json
```

The dumps ran one at a time (three concurrent dump processes OOM-killed a first attempt at the
62 GB host RAM); 523-714 s per 64-position dump (0.09-0.12 tok/s). The compare is streaming and
deterministic; the same two dumps byte-compare identical.

Not run: the code-02 and json-02 dumps for all three packs (six more) and the v1 France dump.
The first four prompts' answer was already clear when the plan was cut down (the prose, code and
JSON pairs agree with each other within the same 72-83% / 53-58% bands), so the remaining two
prompt pairs were dropped as unlikely to change the verdict; the v1 France answer comes from the
Q8G32 section's measurement above.

On these numbers the two affine formats do not earn GPU kernels: even the 3.5-bpw format moves
17-28% of top-1 picks and the 2.5-bpw one 42-47%, against 3.4% for the Q8G32 trunk change. What
would have to change before trying again is the code assignment, not the machinery: a format whose
codes fit these weight distributions better (the Lloyd-Max table format, part 2's experiment) and
- if that lands close - a mixed-by-role split judged on part 2's own numbers. No promise.

What we measure first, and the plan for our own quantization: [CASCADE3_QUANT_ROADMAP.md](CASCADE3_QUANT_ROADMAP.md).

## Page-aligned routed experts: `--align-experts` (2026-12-23)

`c3_quantize --align-experts 16384` starts each routed expert (its two matrices, back to back) on a file
offset that is a multiple of 16,384 bytes. 16 KiB is one memory page on Apple Silicon, so the Metal engine,
which maps the pack and wraps its matrices without copying them, can wrap one buffer per expert that
starts at the expert's first byte; it is also a multiple of Linux's 4 KiB page. The flag is off by default,
and the default pack is the same file as before, byte for byte. With it only zero bytes are added. The pack
header keeps its 8 zero reserved bytes - nothing about the flag is recorded - because a reader needs none
of it: every tensor's offset comes from the table. An engine built before the flag therefore loads an
aligned pack unchanged. Proof, on the sandbox: a `strata-cascade3` built from main before the branch
(`f0a607099`, the strict 8-reserved-bytes reader the releases ship) opened both test packs - plain and
aligned - past header and table, and stopped only at the first tensor's shape, which the synthetic pack
deliberately gets wrong. (The v0.2.38 reader could not take this road: its CPU binary predates
`--logits-dump`, the flag the test drives it with.)

Cost, by arithmetic, not measured: under 16 KiB of padding per expert and 2,944 routed experts, so under
46 MiB on the 19.51 GiB pack. Likely about 20 MiB: one Q4G32 expert is 5,612,544 B (342 pages and 9,216 B),
so an expert that follows another one pads 7,168 B. `--dry-run` prints the exact figure. **Not run:** the
real pack with the flag, and any GPU run of an aligned pack. The Metal reader does not use the alignment yet.

## Status

| Step | State |
| --- | --- |
| Branch, plan, owner's ruling recorded | done, 2026-12-20 (PR #74) |
| License (OpenMDW-1.1) | read and approved by the owner, 2026-12-20 |
| Engine shape | decided: a sibling engine borrowing NemoChonk's pieces (2026-12-20) |
| Public Q4G32 `.c3q` pack | live, 2026-12-20: `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata` (19.51 GiB, `c3_quantize --keep-bf16-trunk`) |
| CPU + GPU bring-up (`engine/src/cascade3/`) | done, 2026-12-20 (PRs #75–#102) |
| Packaging, `strata launch`, Wolf + `mbp.rtx` wiring | done, 2026-12-20/21 (PRs #107–#117, #125) |
| Prefill, prefix cache, GPU sampling, FlashDecoding (`0.1.88.1`) | done, 2026-12-21 (PRs #118–#124, #126); 388–564 tok/s prefill, 43–47 tok/s decode @ 5.6K–21.4K ctx on RTX 5060 Ti 16 GB |
| CUDA Graphs on the decode loop (dense segments between the routing syncs) | done, 2026-12-22; bitwise parity vs the direct road, decode +12.6% on the sandbox smoke (RTX 4000 SFF Ada, synthetic pack); `STRATA_C3_CUDA_GRAPHS=0` is the opt-out |
| The prefill-vs-decode top-1 measurement (`--path-parity`) | done, 2026-12-22: 82 top-1 flips in 2,035 positions over 8 prompts, all at near-tie margins (see "Prefill path vs decode path") |
| Shipped releases | `v0.2.36-mbp.rtx.8` (`Latest`) and `v0.2.36-wolf.12` + rolling `wolf` |

## For the agent who picks this up

The plan on this page is final (decided 2026-12-20 in review); the engine work runs as separate child tickets off
it. What a ticket needs to know that is not in the code:

- **Where work goes.** This is the kingdonb/Strata fork. Push to kingdonb/Strata and open pull requests there,
  against `main`. Never open an issue or a pull request against upstream (Niko1221/Strata). A pull request title
  starts with its area, for example `[Engine] Nemotron-H: Mamba-2 decode`.
- **Weights.** Only NVIDIA's own files (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`). No community GGUF or other quant,
  however handy, until the owner vets its publisher (see above).
- **No ggml or llama.cpp code in the engine.** `tools/check_no_ggml.py` fails a release on copied or adapted ggml
  code and on a llama.cpp tree in the repository. Write the kernels; llama.cpp may be used outside the repository as
  a reference to compare outputs against.
- **Where heavy work runs.** The reference run, engine builds and model runs go on the GPU node (chudmax; the
  same machine this page elsewhere calls the rtx box), not on the owner's MacBook. On the node the owner serves a
  model from their own tmux and the Hermes agent runs on it. Do not stop it — ask before taking the card or
  touching the served model — and leave nothing of yours running.
- **Tests.** Some of upstream's Python tests start a real setup on a machine that has models (they rewrite configs
  and download tens of GB). Run suites in a scratch worktree with the network blocked. `python tools/check` is the
  whole check before a code merge (`--only STEP` runs one step); a docs-only change runs the docs checks.
- **Claims.** Give each measured number with what it was measured on. Mark a finding from reading code as static
  analysis. Keep the status table above up to date.
- Step 1 and the bring-up are done (2026-12-20, see the Status table). The next gate is the GPU serving path —
  the cuBLAS trunk and the on-card expert pool — so decode speed can be measured against NemoChonk Compact's
  26-32 tok/s.

## The `--q4-search` scale search (2026-12-24)

`c3_quantize --q4-search` (off by default, ticket 001137) chooses each Q4G32 group's scale by search instead of the
largest-weight/7 rule: it evaluates today's scale, 24 grid scales (possibly negative, so code -8 goes to work on both
signs), and up to two least-squares fits, and keeps the scale with the least rounding error at the scale as FP16
stores it. Ties go to the earlier candidate; a group where nothing beats today stays byte-identical to it. Same 18
bytes per group, same dtype 2 / version 1, every reader unchanged. Without the switch the pack is byte for byte what
the tool has always written. Rows split over `--threads N` (default: the core count); the searched pack is byte for
byte the same for every N and every host (the tool compiles with `-ffp-contract=off`).

Measured on 40 routed-expert matrices (4 `up` + 4 `down` in layers 1, 13, 27, 40, 51) on the RTX 5060 Ti machine's
processor (numpy, NVIDIA's own BF16 weights, same 18 bytes per group):

| How the group's scale is chosen | Relative RMS | vs today (RMS) | vs today (squared) |
| --- | --- | --- | --- |
| today: largest weight / 7, codes -7 to 7 | 0.0979 | - | - |
| today's codes, scale fitted by least squares | 0.0961 | -1.8% | -3.7% |
| search over 24 scales + two fit passes, codes -7 to 7 | 0.0916 | -6.4% | -12.5% |
| the same search, codes -8 to 7, the scale may be negative | **0.0817** | **-16.6%** | **-30.4%** |

The last row wins in every one of the ten layer/role pairs, by about the same amount. Relative RMS and squared error
are different measures: -16.6% RMS is -30.4% squared.

Speed, on the Helix sandbox (i5-13500, cgroup-capped at 12 cores, `cpu.max` 1200000/100000; 12000 x 2688 synthetic
weights per run, the tool's own flags, `g++ -O2 -std=c++20 -ffp-contract=off`): one thread 4.11M weights/s (29.4
billion weights ~ 119 min), two threads 8.09M/s (~61 min, 2.0x), twelve threads 34.6 to 35.6M/s (three runs, spread
about 3%), 29.4 billion weights ~ 13.8 to 14.2 min - inside the under-30-minutes aim. Past the box's 12-core cap more
threads only add cgroup throttle stalls (16 threads ~ 40 min, 20 threads ~ 50-57 min); on an uncapped machine the
default (the core count) is the right choice.

Quality against today's pack: measured by the coordinator with a searched pack built outside the tool (384 positions,
six short prompts) - the weights are a sixth closer in every layer, the answers are not better: mean KL 1.15 times the
shipped pack's, top-1 and loss level. The numbers and the reading live in
[CASCADE3_QUANT_ROADMAP.md](CASCADE3_QUANT_ROADMAP.md), "What better scales gave"; the shipped pack stays and this
opt-in switch is proposed so the tool can produce such a pack at all. Not known yet: the real pack's build time with
the search (the synthetic extrapolation above is the only number here), and quality on a longer test - 384 positions
cannot see a difference of less than about a fifth. The 40-matrix measurement is not the whole model.

