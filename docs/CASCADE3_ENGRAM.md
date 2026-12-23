# Could Cascade-3 take an n-gram memory table (PLE / Engram)?

Reading and design only. No code, no GPU, no model downloads. Labels: `(code: file:Lnn)` = read in
this fork's code; `(code: v0.2.40 …)` = read in upstream Niko1221/Strata at tag v0.2.40 (read-only);
`(third-party: link)` = a third-party article or PR; `(card:`/`(paper: link)` = a model card or
paper; `(inference)` = our own reasoning. Two ideas stay apart in this note:

- **Idea A — a memory table** (this note): rows **added to the hidden state**; it **changes the
  answer**; trained by **backpropagation**. **Idea B — a prediction table**: keyed by recent token
  ids, it only **guesses which experts to fetch early**; it **never changes the answer**; filled by
  **counting while serving**. B gets one section below; its measurement is the ticket "can the last
  few token ids predict the experts".

## Part 1 — how upstream does it

### 1a. The main engine's PLE (Qwen3.8-Flash-Next / Qwen4)

The table file. PLE's table is `per_layer_token_embd.weight` and it is **not in the canonical
pack** — the engine reads it from the original second GGUF shard with `--ple-gguf`
`(code: engine/include/strata/core/layer.hpp:L626-630)`; the Qwen4-35B trunk does the same
`(card: docs/QWEN4_35B.md:L48-52)`. Disk formats: IQ4_NL (default), Q4_0, Q5_0, Q5_1, Q8_0, FP8 E4M3,
BF16, and more in code `(code: engine/include/strata/kernels/ngram.hpp:L65;
docs/DETAILS.md:L1740-1743)`; table-only GGUF files are accepted `(code: ngram.hpp:L85-89)`.
Size: 320,001,536 rows of 90 bytes (IQ4_NL) = 28.8 GB, or 160-byte FP8 = 51.2 GB
`(code: engine/include/strata/ngram/ple_reader.hpp:L27; docs/DETAILS.md:L1740-1743)`; the full-BF16
checkpoint tensor is 102.4 GB `(code: ngram.hpp:L153-157)`; the Qwen4-35B table is 11.5 GB IQ4_NL
`(card: docs/QWEN4_35B.md:L48-52)` — about 128M rows at 90 B, the same 16-rows-per-key shape
`(inference)`.

The key. A host-side hash, no tensor op: "host-side because ggml has no int64 and no xor"
`(code: ngram.hpp:L5-7, citing qwen4exp.cpp:L1092-1124)`. N-gram length 3, 16 heads = 8 bigram +
8 trigram, head width 160 = n_embd/16 `(code: ngram.hpp:L37-40)`; each position's token id is
multiplied by a per-position multiplier and the products XORed; the multipliers, per-head vocab
sizes and offsets travel in the model's GGUF metadata `(code: ngram.hpp:L109-119)`. Row id is
`% vocab_size`, not a mask, and an end-of-turn cut propagates forward `(code: ngram.hpp:L16-18)`;
`ngram_rows()` returns 16 row indices per token `(code: ngram.hpp:L121-129)`, flattened
head-slowest into one 2560-wide vector `(code: ngram.hpp:L49-50, L254-257)`.

IO. `--ple-io direct` (default) reads every row with an unbuffered 4 KiB read and keeps a bounded
LRU row cache, with `issue`/`collect` overlapping the reads with embedding and layer 0
`(code: engine/include/strata/ngram/ple_reader.hpp:L1-16)`; `--ple-io mmap` and `--ple-io ram`
(whole table locked in RAM) are the arms `(code: ple_residency.hpp:L65-69;
docs/DETAILS.md:L1319-1323)`. A token reads **16 rows, 1440 bytes** `(code: layer.hpp:L626-630)`.

Which layers, and what sits between row and residual — the confirm-or-correct pair, confirmed by
the call sites. The rows enter at **one** place, not many: only layer `blk.1` carries PLE tensors —
six of them — and the gathered vector is consumed inside that block's `pre`, before layer 1's own
computation: "the block's output is `hidden + gated + silu(conv)` on the residual itself — it is a
residual UPDATE, and the architecture puts the gathered rows in place 'before layer 2'"
`(code: layer.hpp:L619-631, L675-678)`.
A **gate and projections** sit between the row and the residual: the six `blk.1.ple_*` tensors are
a key projection [2560, 10240] (10240 = 4 × 2560, the hyper-connection width), a value projection
[2560, 2560], three RMSNorms (key, query, conv) and a causal conv1d (kernel 4); the chain is
gathered embedding → key/value projections → grouped RMSNorms → gate → conv →
`out = hidden + gated + silu(conv)`
`(code: engine/include/strata/kernels/ple.hpp:L13-17, L54-64;
engine/src/core/session.cpp:L639-643; engine/metal/src/qwen3_5/prompt_chain.inc:L820-835)`. PLE is
not a bare add; it is a tiny learned module fed by the hash-gathered rows.

### 1b. The DeepSeek engine's Engram (dsv41, upstream at v0.2.40)

When this note was written the fork sat on 0.2.38 and had no `engine/src/dsv41/`, so the facts
below were read at upstream tag v0.2.40 (read-only). `ds4_engram_io.hpp` **is** the third-party port: "Copyright (c) 2026
Peasant Smith and the Project Maya contributors (MIT; github.com/mw00/project-maya, v1.1.17).
Ported into Strata" `(code: v0.2.40 engine/src/dsv41/ds4_engram_io.hpp:L1-8)` — the Maya pieces are
that I/O header (row reads, threads, bounded row cache with clock eviction, Windows IOCP batches up
to 128 in flight), while `dsv41/vendor/` holds exl3, moe_win and sampler — other third-party code,
not Engram `(code: v0.2.40 dsv41/vendor/)`; the model-side glue (hash, gate, layer call) is
Strata's own.

Flags: `--engram <file>` and `--engram-meta <file>`
`(code: v0.2.40 engine/src/dsv41/ds4_model.hpp:L29-30)`. The meta file is `engram.bin`: magic
"DSE1", six int32 header values (vocab, layers, ngram, heads, head-dim, pad), then per-layer
multipliers and per-column primes and offsets, all int64 `(code: v0.2.40 ds4_model.cu:L552-577)`.
Per Engram layer `li`: `prod[s] = token × mult[li][s]`, `rolling` = XOR of the products, and per
suffix n and head h, `id = rolling % primes[li][col] + off[li][col]`; a token reads
`cols = (eg_ngram − 1) × eg_heads` rows per Engram layer
`(code: v0.2.40 ds4_model.cu:L8341-8356, L8315)`. Rows live in `layers.<N>.engram.embed.weight`
(+ `.scale` for split FP8) `(code: v0.2.40 ds4_model.cu:L8319-8321)`; formats: MXFP8 (33 B per 32),
IQ4_NL (18 B per 32), BF16 ("official 1214 safetensors"), Q8_0 (34 B per 32) and split FP8 codes
+ separate scales `(code: v0.2.40 ds4_model.cu:L8323-8327; ds4_kernels.cuh:L186-188)`. Size on disk
was **not measured** here (no dsv41 pack in this fork): table bytes = rows × head-dim × per-elem
bytes × layers, format-dependent `(inference)`.

Which layers, and what sits between row and residual. The layers come from the config key
`engram_layer_ids` `(code: v0.2.40 ds4_model.cu:L678)`; the I/O header names **layer 1 and layer 14**
and says rows are "asked for as soon as the window's tokens are known and collected only right
before the layer that adds them" `(code: v0.2.40 ds4_engram_io.hpp:L5-6)`. At the layer
`(code: v0.2.40 ds4_model.cu:L14569-14607)`: rows are dequantized, projected by a learned matrix
`eg_wkv` from `[cols × eg_hd]` to `[T × (H+1) × D]` (key H × D plus value D; H = hyper-connection
streams), then `engram_gate` does `h[t][k] += gate[t][k] × value[t]`, gate = normalized dot of
`h[t][k] · w[k] · key[t][k]` with `w` a learned per-slot gate
`(code: v0.2.40 ds4_model.cu:L14599-14604; ds4_kernels.cuh:L195-197)` — before the layer's pre-norm
and attention `(code: v0.2.40 ds4_model.cu:L14612-14616)`. A picture token's rows are zeros, so its
gate adds nothing `(code: v0.2.40 ds4_model.cu:L8337-8339)`. Same verdict as PLE: **projection +
learned gate, at two named layers**.

The shipped Hy4-Flash publishes its Engram on its card — "learned bigram and trigram
representations, retrieved via multi-head hash lookups" — at backbone layers 1, 11, 21, 31
(0-based), 8 hash heads per n-gram order, 10.3M vocab per head, 63.4B table parameters, trained
with the model `(card: https://huggingface.co/tencent/Hy4-flash)`. The fork's Hy4 engine reads
those tables with the same reader machinery (mmap or direct; per-layer views)
`(code: engine/include/strata/hy4flash_gguf/engram_io.hpp:L15-19, geometry.hpp:L29-33)`, from a
67.6 GB Q8 file streamed from the SSD `(card: docs/MODELS.md:L283-293)`.

### 1c. What both have in common (the minimum an engine must do)

1. Keep pre-trained rows on the SSD (or in RAM), never in VRAM by default.
2. Build the key on the CPU from the last few token ids — bigram and trigram heads, no tensor op.
3. Ship the hash constants with the model (GGUF metadata, or a meta file).
4. Map hash to a byte offset; read rows direct or mapped, with a small row cache.
5. Issue reads when the token ids are known; collect right before the consuming layer.
6. Consume the rows at one or a few named layers, before that layer's own work.
7. Put a learned module (projection, gate) between rows and residual — never a bare add.
8. The module's weights travel in the model pack at those layers.
9. Make it opt-in; without the table the engine runs as before.
10. Count rows, cache hits and IO time in the serving stats.

## Part 2 — Cascade-3 as it is

The model. `nemotron_h_moe`; config keys enumerated in
`engine/src/cascade3/c3_config.hpp:L29-44`: block_count, context_length, embedding_length,
vocab_size, attention head_count / head_count_kv / key_length / layer_norm_epsilon, expert_count,
expert_used_count, ssm conv_kernel / inner_size / state_size / time_step_rank / group_count. No key
named engram, ple or shortcut, and the pack's tensor prefixes (`backbone.layers.N.mixer.*`,
`backbone.layers.N.norm`, `backbone.embeddings`, `backbone.norm_f`, `lm_head`) name no
`per_layer_token_embd` and no `shortcut` `(code: c3_config.hpp:L29-44;
engine/src/cascade3/loader/c3_safetensors.hpp:L6-8; grep, 2026-12-23)`.

The shape. 52 blocks from `hybrid_override_pattern`
`MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`: 23 Mamba-2 (M), 23 MoE (E), 6 NoPE-GQA
attention (*) `(code: c3_config.hpp:L48, L187-191)`. One residual stream, width **2688**; every
letter is its own pre-norm block `(code: c3_config.hpp:L66, L71, L3-5)`.

The shared expert is not a table. Every E block runs 6 routed experts plus 1 shared expert, a
2688 → 3712 → 2688 non-gated squared-ReLU FFN over the block's current hidden state
`(code: c3_config.hpp:L53, L87-94)` — keyed by nothing, sees only the present token, weights in
VRAM: no per-n-gram memory, nothing to stream `(inference)`.

Where a row could be added. After `backbone.embeddings`, and before one early and one middle block —
e.g. block 6 (an `E`) and block 26 (an `E`), 0-based per `parse_c3_pattern`
`(code: c3_config.hpp:L56-62)`; a Mamba boundary (block 14, an `M`) works the same, since every
block boundary and the embedding input are the same 2688-wide residual state
`(code: c3_config.hpp:L66; inference)`.

## NVIDIA's "Shortcut" — what is public, and why it is a different thing

What is public: an open vLLM pull-request family labeled `nemotron-shortcut` `(third-party: https://github.com/vllm-project/vllm/pull/73752 and /76507,
/73391, /73027, /71007)`. From the PR bodies: sparse attention ("SDSA") plus "GDP" (gated delta
product) layers, an MTP draft head, routed experts with a clamped ReLU² (`relu2(c · tanh(x / c))`)
`(third-party: PR #73391, #73752)`, and no released weights — "There is no public checkpoint of this
model" `(third-party: PR #73027)`. The mechanism the owner asked about — the routed experts read the
block's **input**, not the post-mixer hidden state, so expert dispatch can start before the mixer
finishes — comes from a third-party article reading vLLM's "Add Nemotron Shortcut" pull request, which also
gives the `model_type` as `nemotron4`
`(third-party: https://www.orcarouter.ai/blog/nemotron-shortcut-vllm-support-no-weights)`. We did
not find either statement in the pull requests we read ourselves (#73752, #73027), so both stay
third-party and unconfirmed. It is **not a lookup
table**: an architecture choice in a newer model, wired into how its MoE block computes. Cascade-3
does not have it — no such config key or tensor prefix, and `model_type` is `nemotron_h_moe`, not
`nemotron4` `(code: c3_config.hpp:L24-44; loader/c3_safetensors.hpp:L6-8)`.

Could Cascade-3's block order allow anything similar without retraining? Inside an E block the
router already reads the block's (post-norm) input and no other mixer sits ahead of it, so there is
nothing to hoist `(inference, from c3_config.hpp:L3-5)`. The cross-block analogue — dispatching
block N's experts before block N−1 finishes — has no routing input to read, because that input is
block N−1's output `(inference)`; a shortcut also moves the experts' input distribution, so adopting
one needs retraining to be safe `(inference)`. Upstream gets the same *latency* benefit a different
way — dsv41 prefetches rows, not experts `(code: v0.2.40 ds4_engram_io.hpp:L5-6)` — and the only
early *expert* guess possible without retraining is idea B below.

## Part 3 — what bolting one on would take

### Inference side

Lookup: copy the `ngram_rows` shape — 3-token window, 8+8 heads, XOR-multiply hash, 16 row indices
per token, all on the CPU `(code: ngram.hpp:L121-129)` — with Cascade-3 constants (vocab 131072,
width 2688 → head width 168). Add: a tiny learned module per injection point (key/value projection
to the residual width, RMSNorms, gate; the conv optional), not a bare add — upstream's shape
`(inference, following layer.hpp:L646-678 and v0.2.40 ds4_model.cu:L14599-14604)`. File format: a
safetensors table plus a small meta file with the hash constants — the Cascade-3 loader already
reads safetensors with bounds checks `(code: engine/src/cascade3/loader/c3_safetensors.hpp)`; the
reader can reuse the PLE row reader (O_DIRECT + bounded row cache), which has no Qwen-specific
logic `(code: engine/src/ngram/ple_reader.cpp:L32-38)`.

On-disk size table, width 2688 (arithmetic `(inference)`; row = 5,376 B BF16, ≈2,772 B FP8 with
scales):

| Rows | BF16 | FP8 | Context point |
|---|---|---|---|
| 1M | 5.4 GB | 2.8 GB | a focused skill or domain |
| 16M | 85.9 GB | 42.9 GB | Hy4-Flash's shipped Engram is 67.6 GB Q8 `(card: docs/MODELS.md:L283-293)` |
| 256M | 1,374 GB | 687 GB | Qwen PLE at 320M rows is 28.8 GB IQ4_NL `(code: ple_reader.hpp:L27)` |

Traffic per token: 16 gathered rows per injection point, PLE-style (16 heads × 168 values flatten
to 2688) ≈ 1.5 KB of row bytes, but 16 O_DIRECT page reads = 64 KiB of page traffic per point
`(inference, from ple_reader.hpp:L1-16)` — tens of KB/s at decode speed, noise. Engine files that
would change (opt-in; the split is our estimate): `c3_config.hpp` (a flag + two config keys),
`c3_main.cpp` (open table + meta, plumb rows), the CPU block loop and `gpu/c3_gpu_engine.cu`
(gather + module add), the loader (two extra tensors) and `serve/` (expose the flag) — order
400–800 lines, mostly plumbing, since the reader is shared `(inference)`. Contract: without
`--c3-table <file>` the path is skipped and output is bit-identical; `c3_path_parity` exists to pin
that `(code: engine/src/cascade3/c3_path_parity.hpp)`.

### Training side, honestly

Rows are learned by backpropagation through the **frozen** model, from the injection layer to the
loss. The BF16 model is about 60 GB of weights (30B × 2 bytes) `(inference)`. A frozen backbone
needs no weight gradients and no optimizer states, but the activations from the earliest injection
to the loss must be kept or recomputed: order 0.5–2 MB per token in FP32 `(inference)`. This cannot
run inside `strata-cascade3` (an inference engine with no backward pass — static reading: no
backward kernel in `engine/src/cascade3`) and not on a 16 or 20 GB card (the BF16 weights alone do
not fit; serving fits only because the engine quantizes, which training may not assume)
`(inference)`. Smallest realistic setup: **one 80 GB GPU**, BF16 weights, activation checkpointing,
a few hours per run; the CPU fallback is a gradient sanity check, not training (the engine measured
0.11 tok/s on this pack on an i5-13500, fork PR #164 `(code: fork PR #164)`). A large rig, as
arithmetic `(inference)`: an 8 × 141 GB node holds the 60 GB of BF16 weights replicated (≈80 GB
free per card) — order 100k+ stored activation tokens at 0.5 MB/token, or a 16k-token batch with
full activations at ~2 MB/token.

The property LoRA does not have: each training example's gradient touches only the rows its n-grams
hash to (16 heads × 2 suffixes per token), so the gradient is sparse over the table
`(inference, from ngram.hpp:L121-129)`. A trained table can be **grown, merged and swapped while the
engine serves**, because serving reads rows by hash and the hash set can change `(inference)`. LoRA
weights, once trained, are baked into the model.

### What such a table can and cannot learn on a model trained without one

Published: PLE, Hy4-Flash's Engram and DeepSeek's Engram are **trained with their models by their
makers** — pretraining-time components with the module's weights in the checkpoint
`(card: https://huggingface.co/tencent/Hy4-flash; docs/QWEN4_35B.md:L48-52)`. Related but
different: kNN-LM shows lookup gains **without training the lookup**
`(paper: https://arxiv.org/abs/1911.00172)`, and Meta's "Memory Layers at Scale" trains key-value
memory layers as part of the model `(paper: https://arxiv.org/abs/2412.09764)`. No published result
found for training an exact-hash n-gram table on a frozen model — "not measured, no citation"
`(inference)`; forum claims go in as forum, not evidence.

### Carrying a table to a newer model

Keys carry (tokenizer ids, hash recipe, training data); rows do not — they live in one model's
residual space at one layer `(inference)`. Linear alignment (Procrustes-style) is published for word
embeddings, but mapping residual-stream rows between models is **unproven** `(inference)`.

## Idea B — predicting the experts, not remembering them

Idea B is a different object with the same key: a table keyed by recent token ids that guesses
which experts the next steps will route to, so the engine can prefetch them; it **never changes the
answer** and is **filled by counting while serving** `(inference, per the owner's definition)`.
Upstream has pieces of it: the Qwen engine's learned expert profiles (`read_expert_profile` /
`write_expert_profile` `(code: engine/include/strata/core/expert_cache.hpp:L54-73)`;
`--expert-profile-save` with a file format and version test
`(code: engine/cmake/strata_gpu_engine.cmake:L426-443)`; the `--expert-profile` option filling the
VRAM expert tier `(code: app/host/tests/reserve-3750.test.mjs:L64-66)`); NemoChonk's `--promote`
`(code: app/host/tests/nemochonk-family.test.mjs:L30-35)` and the async promotion policy's decaying
LFU-LRU heat with cooldowns `(code: engine/include/strata/core/async_promo.hpp:L1-11)`; dsv41's
hot-expert preloads and speculative prefetch from per-layer profiles
`(code: v0.2.40 ds4_model.cu:L7017-7085, L4890-4933)`. All of these count **experts** and place
tiers; **none is keyed by recent token ids**. Idea B keys the guess on the last few token ids per
step — filled by counting, safe to be wrong: a wrong guess costs a prefetch miss, never a wrong
answer `(inference)`. Its measurement is the ticket "can the last few token ids predict the
experts", not this note.

## Table: upstream PLE vs DeepSeek Engram vs what Cascade-3 would need

| | Qwen PLE (main engine) | DeepSeek Engram (dsv41) | Cascade-3 would need |
|---|---|---|---|
| Key | 3 tokens, 8+8 heads, XOR-mult, `% vocab` `(code: ngram.hpp:L37-39, L109-129)` | n-gram window, per-layer multipliers, per-column primes+offsets `(code: v0.2.40 ds4_model.cu:L552-577, L8341-8356)` | same shape, own constants `(inference)` |
| Rows/token | 16 (1440 B) `(code: layer.hpp:L626-630)` | (n−1)×heads per layer `(code: v0.2.40 ds4_model.cu:L8315)` | 16 per injection point `(inference)` |
| Where added | one place: inside block blk.1's pre `(code: layer.hpp:L619-631, L675-678)` | `engram_layer_ids` — layers 1 and 14 `(code: v0.2.40 ds4_engram_io.hpp:L5-6)` | after the embedding + before blocks ~6 and ~26 `(inference)` |
| Row → residual | key/value projections + 3 RMSNorms + gate + conv1d `(code: ple.hpp:L13-17, L54-64)` | `eg_wkv` projection + learned per-slot gate `(code: v0.2.40 ds4_model.cu:L14599-14604)` | a module of the same shape `(inference)` |
| Table file | `per_layer_token_embd.weight`, GGUF shard, `--ple-gguf` `(code: layer.hpp:L626-630)` | `layers.N.engram.embed.weight` + `engram.bin` `(code: v0.2.40 ds4_model.cu:L8319-8321, L552-577)` | a safetensors table + meta `(inference)` |
| IO | `--ple-io direct\|mmap\|ram`, O_DIRECT + LRU `(code: ple_reader.hpp:L1-16)` | Maya reader: threads, clock cache, IOCP `(code: v0.2.40 ds4_engram_io.hpp:L1-10)` | reuse the PLE reader `(inference)` |
| Size | 28.8 GB IQ4_NL / 51.2 GB FP8 `(code: ple_reader.hpp:L27)` | not measured here (formats known) | 5.4–1,374 GB by rows/dtype (table above) |
| Who trained it | the maker, pretraining `(card: docs/QWEN4_35B.md:L48-52)` | DeepSeek, pretraining (official 1214 BF16) `(code: v0.2.40 ds4_model.cu:L8326)` | would be ours, post-hoc — unproven `(inference)` |

## First experiment (cheapest, most informative; no new engine code)

Train a tiny table offline and measure whether it moves loss, before any engine work. In PyTorch,
load the frozen Cascade-3 weights from the pack's safetensors (read-only; the loader is standalone
`(code: loader/c3_safetensors.hpp)`), build a 1M-row, width-2688 BF16 table injected after the
embedding only (one module: key/value proj + gate, PLE's shape), train the table (only) on
~50–200 MB of prose+code+JSON, batch 4–8 × 4k tokens, activation checkpointing, a few thousand
steps, then measure held-out loss (and KL vs the frozen model) with the table on vs off, two seeds.
Needs: **one 80 GB GPU** for ~2–4 hours, no engine change, no fork code. What would stop the idea:
no held-out improvement beyond run-to-run noise on both seeds, or improvement only with tables too
big to stream (≥16M rows on this corpus). A CPU-only sanity run is possible but days-slow
`(inference)`. No promise of any gain is made here.

## Open questions

1. Does the Qwen4-35B trunk consume its PLE at more than one layer? Its table is the same
   16-rows-per-key shape, but the name `per_layer_token_embd` leaves room for more consumption
   points; the main engine's call sites show one `(code: layer.hpp:L675-678)`.
2. Is there any published post-hoc training of an exact-hash n-gram table on a frozen model? None
   found; if none exists, Cascade-3's table would be the first we know of.
3. Does the "Add Nemotron Shortcut" pull request itself say the routed experts read the block's
   input, and name `nemotron4`? We read two later pull requests of the family and the third-party
   article, not that pull request.
4. Does the table's gate module need its own `blk.N.ple_*`-style pack tensors (a new artifact
   step), or can the module ride inside the table file? Upstream keeps module weights in the pack
   `(code: layer.hpp:L646-656)`; for a fork-only table, riding in the table file is simpler
   `(inference)`.
