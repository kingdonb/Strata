# Cascade-3: the plan for our own quantization

This is a plan, written on 2026-12-23 against commit `f0a607099`. The model was not run for it. The engine it is
about: [CASCADE3.md](CASCADE3.md). Each number is one of four kinds:

- **ours**: measured by this project, on the machine named;
- **third party**: someone else's number, not checked by us;
- **synthetic**: a simulation on random, bell-shaped numbers. It says nothing certain about the model;
- **arithmetic**: worked out from other numbers on this page.

## The answer

A chart posted on X in December 2026 puts its author's own low-bit builds of NemoChonk Nano ("EXL3-KFC") ahead of
27 other builds, from 21.9 to 38.9 GB. It is the author's own measurement: we have not reproduced it, and we found
nobody who has. "Dead weight" is a real thing: units inside an expert whose weights are zero or almost zero, so they add
nothing. A third-party scan of a sibling of our base model found 0.303% of the units dead, about half of them in one
early layer. Our own error table for Cascade-3 fits that picture, but nobody has counted the units in Cascade-3 itself.
If the scan carries over, dropping them saves about 0.04 GiB of 15.39 GiB at most (arithmetic). The bigger gain is
probably in three other steps: rounding with calibration data, a width per expert, and tuning the scales that the format
already stores. We found nobody who has published how much each step gives, so we measure first and choose after.

The goal is a better Cascade-3 pack of our own. The backlog already names the target: every expert on a 16 GB card.

### The chart

All third party, from the author's model cards. The X post itself could not be opened.

- Two words first. **KL** is how far a build's odds for the next token (a word or a piece of one) are from the full
  model's; lower is better. **Top-1** is the token a build finds most likely.
- Take KFC 2.09 (24.82 GB) against turboderp 2.12 (26.12 GB). The lead is 4.33 times on the median KL. On the mean KL it
  is 2.44 times, and on confident top-1 changes 2.45 times (our arithmetic on the author's table).
- The KFC rows were scored in the author's own engine. We found no published copy of the test set or of the full
  model's outputs.
- Nothing shows that dead weight explains the lead. The author's Qwen4 and Muse-Glimmer cards list no such step and
  claim a lead too: 2.46 times on the median for a Qwen4 pair of about the same size (arithmetic on the author's table).

### What "dead weight" is

One expert is a small network with 1,856 units in the middle. A unit has a row of input weights (`up`) and a column of
output weights (`down`). When both are zero or almost zero, the unit costs bytes and does nothing.

The scan covers `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`. That is a sibling of the base model that Cascade-3 was
trained from, not Cascade-3. It is third party, its author's own, and not reproduced.

| Layer | Routed experts: units exactly zero | Shared expert: units exactly zero |
| --- | ---: | ---: |
| 1 | 0.58% | 0.03% |
| 3 | 3.61% | 16.38% |
| 6 | 1.47% | 14.25% |
| 8 | 0.54% | 2.56% |
| 10 | 0.31% | 0.16% |
| 13 and later | 0.15% or less | 0.03% or less |
| All | 0.303% | 1.452% |

- **Our table fits it (inference).** Layer 3 is MoE block 1 in "Smaller routed experts" ([CASCADE3.md](CASCADE3.md)).
  Of the 23 blocks, its `down` weights have the lowest error in the 4-bit format and the highest in the 3-bit and 2-bit
  ones. Columns of zeros give that same pattern (synthetic).
- **Expect "almost zero", not "zero", in the BF16 files (inference).** The scan read an FP8 file, and FP8 can turn a
  very small number into zero. The scan's author says that number formats are not the cause: "**not** an artifact of
  `MXFP4` quantization". NVIDIA's own paper reports a similar pattern of weak channels in early expert layers of
  Nemotron 3 Nano, which was trained in BF16.
- **NemoChonk Nano has more.** A third-party count found 2.09% of its routed units dead, about 0.97 GiB, which a
  second person in the same thread called "a theoretical upper bound".
- **"Reuse" has one documented meaning.** The KFC card uses dead units as free room for rounding error. It gives no
  count and no before-and-after. We found no source for storing new abilities there. That would be training, and the
  fork has never trained a model ([WOLF.md](WOLF.md)).

### Where the bigger gain probably is

All third party, on other models.

| Step | The best evidence we found | What we lack |
| --- | --- | --- |
| Rounding with calibration data | A 3-bit NemoChonk Nano: plain rounding KL 0.510 and top-1 73.13%, GPTQ rounding 0.0994 and 88.59% (KL over the top 20 tokens only) | The method in our own code, and calibration text |
| A width per expert | KFC gives each expert matrix 1.5 to 4.0 bits. A paper (MC-MoE) sets the width from use, routing scores and error | Counts of how often each expert is used |
| Tuning the stored scales | One pack froze its codes and trained mostly scales: KL 0.158 to 0.123 on 8,185 held-out tokens | A training loop against the BF16 model |

None of this is a promise for us. Even with GPTQ rounding, that 3-bit pack still changes 11% of the top-1 picks.

## What we know about our own pack

Ours, from [CASCADE3.md](CASCADE3.md), unless marked. "chudmax" is the RTX 5060 Ti 16 GB machine. "Sandbox" is the
i5-13500 machine with an RTX 4000 SFF Ada 20 GB. The trunk is everything except the routed experts. A slot is room for
one expert on the card. BF16 is NVIDIA's original 16-bit file.

| What | Value |
| --- | --- |
| Size | 19.51 GiB: routed experts 15.39 (Q4G32, 4.5 bits per weight), trunk 4.09 (BF16), the rest 0.03 |
| Experts that fit on the 16 GB card | 1,875 of 2,944 at 131K context (chudmax) |
| Cost of a smaller pool | 1,784 slots against 2,592: prefill 28% slower, about 70% of expert reads served from the card against 92 to 95% (sandbox) |
| Weight error of the experts, relative RMS | 4.5 bits: 0.097 to 0.100. 3.5 bits: 0.193 to 0.203. 2.5 bits: 0.451 to 0.483 (sandbox) |
| Smaller experts against the shipped pack | 3.5 bits: top-1 71.9 to 82.8%. 2.5 bits: 53.1 to 57.8% (sandbox, CPU, 256 positions) |
| 8-bit trunk (Q8G32) against the shipped pack | 17.59 GiB, mean KL 0.0186, top-1 96.6% (sandbox, CPU, 384 positions). The GPU half is on hold |
| **The shipped pack against the BF16 model** | **Not measured** |
| How it rounds | Each group of 32 weights gets one scale: its largest weight divided by 7. No calibration data. The 16th code, -8, is never written (by reading the code) |

How small the experts must be to fit all 2,944 on the card (arithmetic, from the two pools measured above):

| Trunk | Room for experts | Bits per expert weight | Best possible error at that size |
| --- | --- | --- | --- |
| BF16, today | 9.33 to 9.80 GiB | 2.73 to 2.87 | 0.137 to 0.151 |
| Q8G32 | 11.24 to 11.72 GiB | 3.29 to 3.43 | 0.093 to 0.102 |

- "Best possible" is the limit for bell-shaped weights with a perfect code. No real format reaches it. Today's error is
  0.097 to 0.100.
- So with the BF16 trunk, a better code alone cannot put every expert on the card at today's error. With the Q8G32
  trunk the limit is about level with today. This assumes that all the memory the trunk frees goes to the experts.
- A plain 3.5-bit format takes 11.97 GiB. It just misses, even with the Q8G32 trunk.

## What we measure first

Two things, in this order. Neither changes a pack.

1. **The shipped pack against the BF16 model.** This is the missing number in the table above.
2. **`c3_pack_stats`**, a small tool that reads a pack and counts. It runs no model and needs no GPU. For each tensor,
   expert and block it counts how the 16 codes are used, how the scales vary, and which units are dead.

A unit counts as dead when it is zero, or 4,096 times weaker than the middle unit of its expert. That is a unit 16
times too small on both sides. Begin with `--only .layers.3.`, then `.layers.6.`: the scan points there.

| Result | Bell-shaped weights give (synthetic) | It counts when | It leads to |
| --- | --- | --- | --- |
| D, dead units | 0 | Dead units x 2,856 bytes is 0.15 GiB or more over the whole pack | Follow-up A |
| Z, many zeros | 13.2% of codes | 16% or more | A layout that skips zeros. Not designed |
| H, codes carry little | 0.56 bits per weight to save | 0.9 or more | A packed file for download and disk only. Not designed |
| O, outliers | 0.5% of groups have one large weight; 1.3% use 8 codes or fewer | 5% or more; or 10% or more | A way out for the one large weight. Not designed |
| S, regular scales (`var_resid`: their leftover spread. `h_code`: bits a code carries) | `var_resid` 0.073, `h_code` 3.62 | `var_resid` 0.09 or less, and `h_code` 3.55 to 3.70 | The table format that [CASCADE3.md](CASCADE3.md) calls part 2 |
| R, uneven router | not known | An expert that can never be picked, or a bias spread of 0.5 or more in a block | Follow-up C |
| P, plain | as listed | None of D, Z, H, O | Follow-up B |

- The limits are proposals. None is measured. The owner can change them.
- D is a limit on bytes, not on a share of units. A share would fire on one early layer and free almost nothing. 0.15
  GiB is about 1% of all units, or 28 slots. The scan's 0.303% would be 0.044 GiB, or 8 slots (arithmetic). Under the
  limit, the question is closed for saving bytes, and the docs say so.
- 2,856 bytes a unit is an upper bound. The format needs widths in steps of 32, and the pool has one slot size.
- The shared experts can be counted only in a pack with a BF16 trunk, which the shipped pack has.

## The order of work

**Step 0: the BF16 baseline. No code.** `--logits-dump` accepts `--model-dir`, by its usage text. Run it on the CPU, in
the sandbox, on the six `-short` prompts. Then score the shipped pack against it. For one prompt:

```
strata-cascade3 --logits-dump bf16.c3logits    --model-dir <BF16 dir>  --parity-tokens-file tools/cascade3_prompts/prose-01-short.ids --backend cpu
strata-cascade3 --logits-dump shipped.c3logits --pack <shipped pack>   --parity-tokens-file tools/cascade3_prompts/prose-01-short.ids --backend cpu
python3 tools/cascade3_pack_compare.py bf16.c3logits shipped.c3logits
```

The six prompts are 384 positions. At the 12.8 s a token that chudmax measured on the BF16 CPU path, that is
about 80 minutes (arithmetic). The sandbox's time and memory for it are not known.

**Step 1: `c3_pack_stats`.** One ticket. The ticket records the owner's request, because [AGENTS.md](../AGENTS.md) bars
tools that nobody asked for. Over 600 lines, the pull request also links that ticket as its agreed scope. `c3_quantize`
stays as it is.

**Step 2: the follow-up that the counts point to.**

- **A, dead units.** The tool also reads NVIDIA's BF16 files and measures each unit at full precision. It prints the
  bytes that dropping dead units would free, per block. It writes no pack. A narrower expert would need its `down`
  weights rounded again, slots of more than one size, and a full quality run, so it must be worth it.
- **B, better scales.** An opt-in switch for `c3_quantize` tries several scales per group and keeps the one with the
  least error. A second variant also puts code -8 to use. Synthetic: 5 to 6% less weight error for the first, about
  15% less for the second. By reading, the CPU, AVX2, CUDA and Metal decoders already accept -8. The ticket must prove it:
  the test that says "-8" fills in zero bytes, which read back as 0.
- **C, how often each expert is used.** A small script counts picks from the routing files that `--path-parity` already
  writes. Our prompts are short and all English, so this is a first look. It decides nothing alone.

**Step 3: rounding with calibration data.** Probably the largest step, and a large feature. It needs the owner's
decision on scope first. Steps 0 to 2 supply the numbers for that decision.

How this fits the backlog of [2026-12-21](chudmax-sessions/2026-12-21.md) ("Remaining Helix backlog"):

| Backlog entry | What it means for this plan |
| --- | --- |
| Pack v2: Q8G32 trunk and `lm_head` | It frees the most room: 1.92 GiB. The quantizer half is merged and measured. The GPU half is on hold. Nothing here replaces it |
| Q3G32 mixed-bit routed experts, "100% VRAM residency" on 16 GB | This is the target. It needs pack v2 first. Our first 3.5-bit try changed 17 to 28% of top-1 picks, so it also needs better rounding (B, then step 3) and a choice of which experts get fewer bits (C) |
| Native NVFP4 on Blackwell | A separate track. NVFP4 is also 4.5 bits per weight ([NVFP4.md](NVFP4.md), arithmetic), so it saves no bytes |

## What we will not do

- **Put third-party packs on the Wolf train.** [WOLF.md](WOLF.md) allows weights from the maker, from upstream's author
  and from vetted parties. The chart's author is not among them. We read such cards for methods only.
- **Copy code.** The [contributing rules](../.github/CONTRIBUTING.md) bar `ggml`, `llama.cpp`, `MMQ`, copied codebooks
  and non-commercial (`MITNC-1.0`) code. We hold the chart author's loader and every other quantizer to the same rule.
  A method from a paper, in our own code, is fine.
- **Change a default without KL and top-1 results.** The rule asks for "full **Golden-36** KLD/top-1 results vs. BF16
  plus greedy and speculative-drafting lossless parity checks — smoke tests alone are not sufficient". No Golden-36 set
  exists for Cascade-3, and our 384 positions are a smoke test by that wording. So the owner names the fork's equivalent
  first. Every option here is opt-in, and a plain `c3_quantize` run must keep writing the same pack, byte for byte.
- **Quote the chart as ours**, or as reproduced.

## What nobody knows

- Whether Cascade-3 has dead units, and how many.
- How far our shipped pack is from the BF16 model.
- What each step of the chart's method gives alone, and what its builds score outside their author's own test.
- Why the units die. One reading is the activation function, which outputs zero for every negative input.
- How unevenly real text uses the 128 experts of a block.
- Whether any proposal here changes KL. All predictions are about weight error, on random numbers.
- Whether calibrated rounding can fit every expert on a 16 GB card at a quality worth shipping.

## Sources

"Read": the page or its raw file was read on 2026-12-23. "Abstract only": nothing else of the paper was read.

- The chart's post, https://x.com/spiritbuun/status/2135799733180321951 : not opened.
- The chart, its table and the method, https://huggingface.co/spiritbuun/NemoChonk-Nano-95B-A7B-EXL3-KFC-2.09bpw : read.
- The same author's Qwen4 card, https://huggingface.co/spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.25bpw : read.
- The same author's Muse-Glimmer card, https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw : read.
- The scan, https://github.com/gdevenyi/ffn-neuron-audit (README and `results/nemotron_3_nano_30b_a3b.json`): read.
- The NemoChonk Nano count, https://github.com/jesdga95/basalt/issues/3690 : read.
- NVIDIA, Nemotron 3 Super, section 2.2, https://arxiv.org/html/2604.12374 : read.
- The 3-bit GPTQ pack, https://huggingface.co/shadowpa0327/NemoChonk-Nano-95B-A7B-W3-GPTQ : read.
- The pack with trained scales, https://huggingface.co/WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-2.12bpw-QAD : read.
- GPTQ, the rounding method, https://arxiv.org/abs/2210.17323 : abstract only.
- MC-MoE, a width per expert, https://arxiv.org/abs/2410.06270 : abstract only.
- RaZeR, an unused code put to use at 4 bits, https://arxiv.org/html/2501.04052v2 : read.
- Our own numbers: [CASCADE3.md](CASCADE3.md), and the session logs of [2026-12-21](chudmax-sessions/2026-12-21.md) and
  [2026-12-23](chudmax-sessions/2026-12-23.md).
