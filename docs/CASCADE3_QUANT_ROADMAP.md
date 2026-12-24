# Cascade-3: the plan for our own quantization

This is a plan, written on 2026-12-23 against commit `f0a607099`. The model was not run for it. The engine it is
about: [CASCADE3.md](CASCADE3.md). Each number is one of four kinds:

- **ours**: measured by this project, on the machine named;
- **third party**: someone else's number, not reproduced by us;
- **synthetic**: a simulation on random, bell-shaped numbers, not the model. The script is not in this repository;
- **arithmetic**: worked out from other numbers.

## The answer

A chart posted on X in December 2026 compares 31 low-bit builds of NemoChonk Nano and puts its author's own four
("EXL3-KFC") ahead for their size, from 21.9 to 38.9 GB. It is the author's own measurement: we have not reproduced it,
and we found nobody who has. "Dead weight" is a real thing: units inside an expert whose weights are zero or almost
zero, so they add next to nothing. A third-party scan of a sibling of our base model found 0.303% of the routed units
dead, about half of them in one early layer. Our own count of the shipped Cascade-3 pack, made on 2026-12-24, gives the
same share (step 1 below). Dropping them saves about 0.04 GiB of the 15.39 GiB of experts at most (arithmetic). The
bigger gain is probably in three other steps: rounding with calibration data, a width per expert, and tuning the scales
that the format already stores. The chart's author does not say how much each step gives, and we have tried none of
them on Cascade-3, so we measure first and choose after.

The goal is a better Cascade-3 pack of our own. The backlog already names the target: every expert on a 16 GB card.

### The chart

All third party, from the author's model cards. The X post itself could not be opened.

- Two words first. **KL** is how far a build's odds for the next token (a word or a piece of one) are from the full
  model's; lower is better. **Top-1** is the token a build finds most likely.
- Take KFC 2.09 (24.82 GB) against turboderp 2.12 (26.12 GB). The lead is 4.33 times on the median KL, but 2.44 times
  on the mean KL and 2.45 times on changed top-1 picks where the full model was sure (arithmetic on the author's table).
- The KFC rows were scored in the author's own engine. We found no published copy of the test set or of the full
  model's outputs.
- Nothing shows that dead weight explains the lead. The author's Qwen4 and Muse-Glimmer cards list no such step and
  claim a lead too: 2.46 times on the median for a Qwen4 pair of about the same size (arithmetic on the author's table).

### What "dead weight" is

One expert is a small network with 1,856 units in the middle. A unit has a row of input weights (`up`) and a column of
output weights (`down`). If either one is all zero, the unit costs bytes and does nothing. The router picks 6 of the 128
routed experts in a layer for each token. The shared expert always runs.

The scan covers `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`. That is a sibling of the base model that Cascade-3 was
trained from, not Cascade-3. The numbers are third party.

| Layer | Routed experts: units exactly zero | Shared expert: units exactly zero |
| --- | ---: | ---: |
| 3 | 3.61% | 16.38% |
| 6 | 1.47% | 14.25% |
| 1, 8 and 10 | 0.31 to 0.58% | 0.03 to 2.56% |
| 13 and later | 0.15% or less | 0.03% or less |
| All | 0.303% | 1.452% |

- **Our table fits it (inference).** Layer 3 is block 1 in "Smaller routed experts" ([CASCADE3.md](CASCADE3.md)), where
  the table numbers only the 23 layers with experts. Its `down` weights have the lowest error of all blocks in the 4-bit
  format and the highest in the 3-bit and 2-bit ones. Zero columns scattered through a matrix do the same (synthetic).
- **Expect "almost zero", not "zero", in the BF16 files (inference).** The scan read an FP8 file, and FP8 can turn a
  very small number into zero. The format is probably not the cause: the scan's author found almost-zero units in BF16
  parts of NemoChonk Nano, and NVIDIA reports weak channels in early expert layers of Nemotron 3 Nano, trained in BF16.
- **NemoChonk Nano has more.** A third-party count found 2.09% of its routed units dead, about 0.97 GiB, which a
  second person in the same thread called "a theoretical upper bound".
- **"Reuse" has one documented meaning.** The KFC card uses dead units as free room for rounding error. It gives no
  count and no before-and-after. We found no source for storing new abilities there. That would be training, and the
  fork has never trained a model ([WOLF.md](WOLF.md)).

### Where the bigger gain probably is

All third party, on other models, and no promise for us: even in the GPTQ row, 11% of the top-1 picks still change.

| Step | The best evidence we found | What we lack |
| --- | --- | --- |
| Rounding with calibration data (text run through the model to see which weights matter). GPTQ is one such method | A 3-bit NemoChonk Nano: plain rounding KL 0.510 and top-1 73.13%, GPTQ rounding 0.0994 and 88.59%. The plain build had already searched for good scales. KL over the top 20 tokens only | The method in our own code, and calibration text |
| A width per expert | KFC gives each expert matrix 1.5 to 4.0 bits, with no before-and-after. A paper (MC-MoE) sets the width from use, routing scores and error | Counts of how often each expert is used |
| Tuning the stored scales | One pack froze its codes and trained mostly scales: KL 0.158 to 0.123 on 8,185 held-out tokens | A training loop against the BF16 model |

## What we know about our own pack

Ours, from [CASCADE3.md](CASCADE3.md), unless marked. "chudmax" is the RTX 5060 Ti 16 GB machine. "Sandbox" is the
i5-13500 machine with an RTX 4000 SFF Ada 20 GB. The trunk is everything except the routed experts. A slot is room for
one expert on the card. BF16 is the 16-bit format of NVIDIA's original files. Relative RMS is the size of the rounding
error divided by the size of the weights.

| What | Value |
| --- | --- |
| Size | 19.51 GiB: routed experts 15.39 (Q4G32, 4.5 bits per weight), trunk 4.09 (BF16), the rest 0.03 |
| Experts that fit on the 16 GB card | 1,875 of 2,944 at 131K context (chudmax) |
| Cost of a smaller pool | 1,784 slots against 2,592: prefill 28% slower, about 70% of expert reads served from the card against 92 to 95% (sandbox) |
| Weight error of the experts, relative RMS | 4.5 bits: 0.097 to 0.100. 3.5 bits: 0.193 to 0.203. 2.5 bits: 0.451 to 0.483 (sandbox) |
| Smaller experts against the shipped pack | 3.5 bits: top-1 71.9 to 82.8%. 2.5 bits: 53.1 to 57.8% (sandbox, CPU, 256 positions) |
| 8-bit trunk (Q8G32) against the shipped pack | 17.59 GiB, mean KL 0.0186, top-1 96.6% (sandbox, CPU, 384 positions). The GPU half is on hold ([session log](chudmax-sessions/2026-12-23.md)) |
| **The shipped pack against the BF16 model** | mean KL 0.0670, median 0.0401, p99 0.430, top-1 88.8% (chudmax, CPU, 384 positions; [step 0](#the-order-of-work)) |
| **The pack with the 8-bit trunk against the BF16 model** | mean KL 0.0680, median 0.0374, p99 0.437, top-1 88.8% (the same test): no difference to the shipped pack that this test can see, and 1.92 GiB smaller |
| How it rounds | Each group of 32 weights gets one scale: its largest weight divided by 7. No calibration data. The 16th code, -8, is never written (by reading the code) |

How small the experts must be to fit all 2,944 on the card (arithmetic, from two measured pools: 9.33 GiB in the sandbox
with 4 GiB blocked off, and 9.80 GiB on chudmax):

| Trunk | Room for experts | Bits per expert weight | Best possible error at that size |
| --- | --- | --- | --- |
| BF16, today | 9.33 to 9.80 GiB | 2.73 to 2.87 | 0.137 to 0.151 |
| Q8G32 | 11.24 to 11.72 GiB | 3.29 to 3.43 | 0.093 to 0.102 |

"Best possible" is the limit for bell-shaped weights with a perfect code. No real format reaches it. Bell-shaped is a
fair yardstick: random numbers give 0.097, 0.192 and 0.450 in our three formats (synthetic), close to our error row. So
with the BF16 trunk, a better code alone cannot put every expert on the card at today's error. With the Q8G32 trunk the
limit is about level with today, if all the memory that the trunk frees goes to the experts. A plain 3.5-bit format
takes 11.97 GiB: it just misses, even with the Q8G32 trunk.

## What we measure first

1. **The shipped pack against the BF16 model.** Measured on 2026-12-24, see step 0 below.
2. **`c3_pack_stats`**, a small tool. It runs no model and needs no GPU. For each tensor, expert and block of a pack it
   counts how the 16 codes are used, how the scales vary, and which units are dead. Measured on 2026-12-24, see step 1
   below.

A unit counts as dead when it is zero, or 4,096 times weaker than the middle unit of its expert. That is a unit 16
times too small on both sides: the input side counts twice, because the model squares it. Begin with layers 3 and 6.

The limits were written down before the tool existed. The third column is the shipped pack.

| Result | Bell-shaped weights give (synthetic) | The shipped pack gives | It counts when | It leads to |
| --- | --- | --- | --- | --- |
| D, dead units | 0 | 0.044 GiB (16,600 units, 0.30%) | Dead routed units x 2,856 bytes is 0.15 GiB or more over the whole pack | Follow-up A |
| Z, many zeros | 13.2% of codes | 13.9% (`up`), 13.7% (`down`) | 16% or more | A layout that skips zeros. Not designed |
| H, codes carry little | 0.56 bits per weight to save | 0.65 (`up`), 0.66 (`down`: 0.39 in the codes, 0.27 in the scales) | 0.9 or more | A packed file for download and disk only. Not designed |
| O, outliers | 0.6% of groups are stretched by one large weight; 1.4% use 8 codes or fewer | 0.7%; 1.7% (`up`), 1.6% (`down`) | 5% or more; or 10% or more | A way out for the one large weight. Not designed |
| S, regular scales (`var_resid`: their leftover spread. `h_code`: bits a code carries) | `var_resid` 0.07, `h_code` 3.62 | **`var_resid` 0.08, `h_code` 3.62: it counts** | `var_resid` 0.09 or less, and `h_code` 3.55 to 3.70 | The table format that [CASCADE3.md](CASCADE3.md) calls part 2 |
| R, uneven router (its bias is a fixed push for or against each expert) | not known | no such expert; the largest spread is 0.080 | An expert that can never be picked, or a bias spread of 0.5 or more in a block | Follow-up C |
| P, plain | as listed | **none of the four: it counts** | None of D, Z, H, O | Follow-up B |

- The limits are proposals. None is measured. The owner can change them.
- D is a limit on bytes. A limit on the share of units would fire on one early layer and free almost nothing. 0.15 GiB
  is about 1% of all units, or 29 slots. The scan's 0.303% would be 0.044 GiB, or 8 slots (arithmetic). Even that is an
  upper bound: the format needs widths in steps of 32, and the pool has one slot size. Under it, we drop the idea.
- The shared experts can be counted only in a pack with a BF16 trunk, which the shipped pack has.

## The order of work

**Step 0: the BF16 baseline. Done on 2026-12-24.** The first number that says how far our pack is from NVIDIA's own
files. The pack keeps the trunk in BF16, so all of the difference comes from the routed experts at 4.5 bits.

| Prompt, 64 positions each | Mean KL | p99 KL | Max KL (position) | Top-1 agreement |
| --- | --- | --- | --- | --- |
| prose-01 | 0.1157 | 0.5621 | 0.7717 (58) | 87.5% |
| prose-02 | 0.0737 | 0.2808 | 0.3817 (58) | 82.8% |
| code-01 | 0.0321 | 0.1521 | 0.1832 (19) | 93.8% |
| code-02 | 0.0588 | 0.5934 | 1.3031 (22) | 92.2% |
| json-01 | 0.0644 | 0.3654 | 0.5616 (10) | 85.9% |
| json-02 | 0.0571 | 0.1974 | 0.2378 (4) | 90.6% |
| **all 384** | **0.0670** | **0.4303** | **1.3031** | **88.8%** (341 of 384) |

- **Does the pack predict the text worse?** Not by much, and this test is too short to say how much. The mean loss on
  the real next token is 2.822 with the BF16 files and 2.852 with the pack: 0.030 more, with a standard error of 0.024
  (378 next tokens). Both name the real next token first in 44.4% of the cases.
- **Where they name a different first token, BF16 itself was nearly undecided.** At those 43 positions its first token
  led the second by 0.027 (median, as a share of all probability). At the other 341 it led by 0.252.
- **The 8-bit trunk (Q8G32) costs nothing that this test can see.** The pack with it (17.59 GiB, sha256 `d4dab649…a0f`,
  built on chudmax in 7 min 46 s) went through the same test: mean KL 0.0680 against 0.0670 for the shipped pack, a ratio
  of 1.02 (95% range 0.95 to 1.09, bootstrap over positions). Top-1 88.8%, the same. The loss on the real next token is
  2.844, between BF16 and the shipped pack. Compared with each other, the two packs give the sandbox's numbers of
  2026-12-23 again, to the last printed digit.
- The six prompts are the first 64 tokens of short texts. That is little context, so the model is often unsure. Long
  prompts and whole answers were not compared.

How it was run: engine 0.1.93.1 as released in `v0.2.41-mbp.rtx.1`, `--backend cpu`, on chudmax (i5-10400), NVIDIA's
files at revision `69f8b672dd1512d2c3025183798d2276ef400c52`, the shipped pack (sha256 `7078e81d…d6b09`). For each of
the six `NAME-short.ids` files in `tools/cascade3_prompts`, with `MODEL` and `PACK` set to the two sets of weights:

```
strata-cascade3 --logits-dump $p-bf16.c3logits --model-dir "$MODEL" --parity-tokens-file $ids --backend cpu --expert-cache-mb 4500
strata-cascade3 --logits-dump $p-pack.c3logits --pack "$PACK" --parity-tokens-file $ids --backend cpu --expert-cache-mb 4500
python3 tools/cascade3_pack_compare.py $p-bf16.c3logits $p-pack.c3logits
```

The rows per prompt are the tool's. The last row, the loss and the lead were computed from the same dumps with the
tool's own reading functions. A prompt takes 8 to 9 minutes with the BF16 files and 6 minutes with the pack (measured),
and each run takes 12.2 GiB of memory, so two ran side by side, each held under 14 GiB. A new pack needs only its own
six dumps.

**Step 1: `c3_pack_stats`. Done on 2026-12-24.** The tables are in [CASCADE3.md](CASCADE3.md), "Pack statistics". What
they say about the limits above:

- **S and P count.** The pack is plain: its codes and scales look like those of bell-shaped weights. So the follow-up is
  B, better scales, and the scales are regular enough for the table format.
- **D does not count, so follow-up A is off the list.** 16,600 dead routed units are 0.044 GiB at 2,856 bytes each, and a
  pack with widths in steps of 32 could free 0.032 GiB. The limit was 0.15 GiB.
- **The scan's shares are ours too.** 3.61% of the routed units are zero in layer 3, 1.47% in layer 6. In the shared
  experts, which the pack keeps in BF16, no unit is exactly zero, but 1.46% are dead: 16.38% in layer 3, 14.36% in
  layer 6. That fits what we expected above: FP8 turns very small numbers into zeros (inference; we did not read the
  FP8 file).
- **Single blocks fall outside the limits.** Zero codes: 19.8% of `up` in layer 1, 16.7% of `up` and 16.4% of `down` in
  layer 3; the limit was 16%. And `h_code` is 3.538 for `up` in layer 1, just below the 3.55 to 3.70 of row S.

Whole file (statistics Part A, #217): dead units 0.044 GiB (limit 0.15), zero codes 13.8% (limit 16%), 0.66 bits per
weight to save (limit 0.9), groups stretched by one weight 0.7% (limit 5%), groups with 8 codes or fewer 1.6% (limit
10%). None of D, Z, H, O fires: rule P sends the work to follow-up B.

**Step 2: the follow-up that the counts point to.**

- **A, dead units.** The tool also reads NVIDIA's BF16 files and measures each unit at full precision. It prints the
  bytes that dropping dead units would free, per block. It writes no pack. A narrower expert would need its `down`
  weights rounded again, slots of more than one size, and a full quality run, so it must be worth it.
- **B, better scales.** An opt-in switch for `c3_quantize` tries several scales per group and keeps the one with the
  least error. A second variant also puts code -8 to use. Synthetic: 5 to 6% less weight error for the first, 15 to 16%
  less for the second. By reading, the CPU, AVX2, CUDA and Metal decoders already accept -8. The ticket must prove it:
  the test that says "-8" fills in zero bytes, which read back as 0.
  **Tried on 2026-12-24, see "What better scales gave" below: less error in the weights, no better answers.**
  **In flight (ticket 001137):** the switch itself - the writer, the decoders' -8 proof in its tests, the speed. See
  [CASCADE3.md](CASCADE3.md) "The `--q4-search` scale search". The quality numbers above are the coordinator's own
  measurement of a searched pack; this branch only makes the tool able to produce one.
- **C, how often each expert is used.** A small script counts picks from the routing files that `--path-parity` writes
  when it gets `--parity-dump-dir`. That run needs a CUDA card. Our prompts are short and all English, so this is only
  a first look.

### What better scales gave

The second variant was built and run over the whole model on 2026-12-24: 24 scales and two least-squares steps per group,
with code -8 in use. The pack has the size of the shipped one, 20,948,321,024 bytes (sha256 `338fdf64…4084`). It took
33 min 50 s on chudmax with 5 threads, next to other jobs. The comparison is the one of step 0.

| | Shipped pack | Better scales |
| --- | ---: | ---: |
| Weight error of a layer (relative RMS), lowest to highest | 0.0974 to 0.1005 | 0.0813 to 0.0840 |
| Weights that decode to zero, `up` / `down` | 13.95% / 13.67% | 12.11% / 11.84% |
| Information in one 4-bit code, `up` / `down` | 3.619 / 3.615 bits | 3.783 / 3.779 bits |
| Mean KL to the BF16 model, 384 positions | **0.0670** | **0.0768** |
| Median KL | 0.0401 | 0.0408 |
| p99 and highest KL | 0.430 and 1.303 | 0.611 and 1.786 |
| Top-1 agreement | 341 (88.8%) | 350 (91.1%) |
| Mean loss on the real next token (BF16: 2.822) | 2.852 | 2.761 |

- **The weights are a sixth closer, in every layer. The answers are not.** The mean KL is 1.15 times the shipped pack's
  (95% range 0.96 to 1.37). If the KL followed the squared weight error, it would be 0.70 times. The range excludes that.
- **The higher mean comes from a few positions.** Without the ten largest of the 384 the two are equal (0.996 times), and
  so are the medians.
- **The better top-1 is no proof either.** At 28 positions only the new pack names BF16's first token, at 19 only the
  shipped one. Chance alone gives such a difference often (sign test, p = 0.24).
- **The loss shows how coarse this test is.** The new pack looks 0.061 better than the BF16 model it was made from. Six
  short texts do not say more than that.
- The two packs are wrong in different ways: their errors in the logits correlate by 0.22. For the pack with the 8-bit
  trunk, whose experts are the shipped ones, it is 0.90.

So the shipped pack stays, and the switch is not in main. What this suggests (inference): it matters which weights are
off, more than how far they are off on average. That is the question that calibration data answers, so it speaks for step
3 and against more work on plain rounding. A longer test comes first: with 384 positions we cannot see a difference of
less than about a fifth.

**Step 3: rounding with calibration data.** A large feature. The owner decides on its scope first, with the numbers from
steps 0 to 2.

How this fits the backlog of [2026-12-21](chudmax-sessions/2026-12-21.md) ("Remaining Helix backlog"):

| Backlog entry | What it means for this plan |
| --- | --- |
| Pack v2: Q8G32 trunk and `lm_head` | It frees the most room: 1.92 GiB. The quantizer half is merged and measured. Nothing here replaces it |
| Q3G32 mixed-bit routed experts, "100% VRAM residency" on 16 GB | This is the target. It needs pack v2 first. Our first 3.5-bit try changed 17 to 28% of top-1 picks, so it also needs better rounding (B, then step 3) and a choice of which experts get fewer bits (C) |
| Native NVFP4 on Blackwell | A separate track. NVFP4 is also 4.5 bits per weight ([NVFP4.md](NVFP4.md), arithmetic), so it saves no bytes on the experts |

## What we will not do

- **Put third-party packs on the Wolf train.** [WOLF.md](WOLF.md) allows weights from the maker, from upstream's author
  and from vetted parties. The chart's author is not among them. We read such cards for methods only.
- **Copy code.** The [contributing rules](../.github/CONTRIBUTING.md) bar `ggml`, `llama.cpp`, `MMQ`, copied codebooks
  and non-commercial (`MITNC-1.0`) code. We hold the chart author's loader and every other quantizer to the same rule.
  A method from a paper, in our own code, is fine.
- **Change a default without KL and top-1 results.** The rule asks for "full **Golden-36** KLD/top-1 results vs. BF16
  plus greedy and speculative-drafting lossless parity checks — smoke tests alone are not sufficient". Golden-36 is
  upstream's quality set. None exists for Cascade-3, and our 384 positions do not meet that wording. So the owner names
  the fork's equivalent first. Every option here is opt-in, and `c3_quantize` without the new switches must keep writing
  the same pack, byte for byte.

## What nobody knows

- How far our shipped pack is from the BF16 model on long prompts and in whole answers. Step 0 measured short texts.
- What each step of the chart's method gives alone, and what its builds score outside their author's own test.
- Why the units die (the scan's author blames the activation function, which outputs zero for every negative input).
- How unevenly real text uses the 128 experts of a block.
- Whether any proposal here lowers KL, and whether calibrated rounding can fit every expert on a 16 GB card at a quality
  worth shipping. Our predictions are about weight error, on random numbers.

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
