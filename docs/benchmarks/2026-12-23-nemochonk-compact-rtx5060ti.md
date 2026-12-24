# NemoChonk-Nano-95B-A7B Compact on one RTX 5060 Ti 16 GB (2026-12-23)

First measurement of NemoChonk on a 16 GB card in this fork. One run of `strata bench run`, standard
suite, by the fork's owner on `chudmax`. The result is **nonconforming** (reasons below), so read it as
a first data point, not a standard result.

A [second record](2026-12-24-nemochonk-compact-rtx5060ti-0193.md) has engine 0.1.93 and prompts of up to
112,970 tokens.

## Machine and launch

- NVIDIA GeForce RTX 5060 Ti 16 GB (PCIe Gen3 x8), Intel Core i5-10400, 76 GB RAM, Ubuntu 26.04.1,
  kernel 7.0.0-48.
- Strata 0.2.38 (`v0.2.38-mbp.rtx.1`), NemoChonk engine `0.1.88-linux-x86_64-cuda-cuda13`.
- Model file `NemoChonk-Nano-95B-A7B-Compact.strata` (39.9 GB download), context 131,072, BF16 KV,
  pictures off.

```sh
strata launch --family nemochonk --model compact --context 128k --vision off --tune quick \
  --access lan --port 8080 --save-preset nemochonk-compact-128k
strata bench run --profile launch-nemochonk-compact-128k --no-start
```

What the engine reported at load (from its log):

- Plan: trunk 4.33 GiB, experts 8.72 GiB in the card's pool (3,696 hot slots), KV up to 1.25 GiB
  reserved at start; 14.79 of 15.48 GiB used when ready. Load took 33.1 s.
- 30.48 GiB of pinned RAM for the experts that are not on the card; 6 processor threads (AVX2)
  compute decode misses.
- DMTP-5 drafter loaded (362 MiB) but **speculative decode was off**: the engine turns it off when
  only 26% of the experts are on the card. So the decode numbers below are without drafting.

## Result

Median (min to max) of 3 runs each; the engine's own prompt and decode timings, the client's first-token
time. Every performance request reached the 512-token cap.

| Case | Prompt tokens measured | Prompt tok/s | Decode tok/s | First token, s |
| --- | --- | --- | --- | --- |
| short | about 80 | not shown (fixed cost dominates) | 45.5 (45.0 to 45.7) | 1.00 (0.80 to 1.02) |
| prompt-4k | 2,999 | 1,091.5 (1,069.7 to 1,103.7) | 45.2 (44.5 to 45.2) | 3.14 (3.12 to 3.21) |
| prompt-16k | 12,057 | 1,233.1 (1,229.1 to 1,237.9) | 44.8 (44.3 to 45.9) | 10.31 (10.26 to 10.34) |

Sanity checks: 12 of 12 passed (instruction 4/4, retrieval 4/4, tool calls 4/4). 21 of 21 required
requests finished, none failed. Time after the model loaded: 3 min 20 s.

## Why it is nonconforming

- No model file could be hashed.
- The prompts measured 2,999 and about 12,057 tokens against targets of 4K and 16K: this model's
  tokenizer counts the suite's text as about 25% fewer tokens than the suite expects.

## Beside Cascade-3 on the same machine

Not a like-for-like comparison: different prompts, different days, different suites. Cascade-3 numbers
are from the engine log of the `q4g32-128k` launch (engine `0.1.90.1`) and the 2026-12-21 session log.

| | NemoChonk Compact (this run) | Cascade-3 Q4G32 |
| --- | --- | --- |
| Decode | 44.8 to 45.5 tok/s | 27.6 to 28.1 tok/s (2026-12-21, engine 0.1.89.1) |
| Prefill near 12K to 16K tokens | 1,233 tok/s at 12,057 tokens | 460 tok/s at 12,288 tokens (2026-12-23 log) |
| Longest prompt seen to work | 39,982 tokens (Hermes, after the suite) | about 19,700 tokens; fails at 32,768 |

## A long conversation, after the suite

The owner then continued a long Hermes conversation against the same server. From the engine log:

- A 39,982-token prompt prefilled in 35.45 s (about 1,130 tok/s) with no error. The same conversation
  was 44,303 tokens under Cascade-3's tokenizer, where it failed at 32,768.
- The engine made room as the conversation grew:
  `elastic pool shrink: hot slots 3696 -> 3600 (freed 0.188 GiB VRAM for KV growth)`, then 3,562.
- 189.93 GiB of expert data crossed PCIe during that prefill, 5.36 GiB/s on average.

One prompt, read from the log; decode speed at that length was not recorded.

## Not measured

- A prompt longer than 39,982 tokens.
- Decode speed at long context.
- Ultra (52.4 GB), other KV formats, drafting forced on, the quick tuner's effect (the launch
  arguments show only the model, the context and the drafter file).
- Raw results stay on `chudmax` in
  `~/bench-results/2026-12-23-standard-rtx-5060-ti-a5443555/` (`results.json`, `outputs.jsonl`).
