# NemoChonk-Nano-95B-A7B Compact on one RTX 5060 Ti 16 GB, engine 0.1.93 (2026-12-24)

The second record on this machine, after [yesterday's](2026-12-23-nemochonk-compact-rtx5060ti.md). Two
things are new: the engine of upstream 0.2.41 (0.1.93, yesterday 0.1.88), and prompts of 56,000 and
113,000 tokens. The standard suite's result is again **nonconforming** (reason below).

**In short:** NemoChonk reads a 113,000-token prompt in 1 minute 48 seconds and finds a fact in it. It
then writes at 46 tokens per second, as fast as after a short prompt. Reading is held up mostly by the slot
the card sits in, not by the card.

## Machine and launch

- NVIDIA GeForce RTX 5060 Ti 16 GB in a PCIe Gen3 x8 slot, driver 595.112.07, Intel Core i5-10400, 76 GB
  RAM, Ubuntu 26.04.1, kernel 7.0.0-56.
- Strata 0.2.41 (`v0.2.41-mbp.rtx.1`), NemoChonk engine `0.1.93-linux-x86_64-cuda-cuda13`.
- `NemoChonk-Nano-95B-A7B-Compact.strata`, context 131,072, BF16 KV, one slot, the same saved preset as
  yesterday (`nemochonk-compact-128k`).
- The server had been up for two hours and was not restarted. Nothing else used the card. The machine's
  other services (a k3s node, a few containers) kept running; the load average was 0.56 at the start.

What the engine reported at load: trunk 4.33 GiB and 8.72 GiB of experts on the card (3,695 hot slots),
30.72 GiB of pinned RAM for the rest, 14.80 of 15.48 GiB of the card used when ready, load 33.1 s. The
drafter was loaded, but **speculative decode was off** (26% of the experts are on the card), as yesterday.

## The standard suite

```sh
strata bench run --profile launch-nemochonk-compact-128k --no-start
```

Median (min to max) of 3 runs each; the engine's own prompt and decode timings, the client's first-token
time. Every one of these requests reached the 512-token cap.

| Case | Prompt tokens | Prompt tok/s | Decode tok/s | First token, s |
| --- | --- | --- | --- | --- |
| short | about 80 | not shown (fixed cost dominates) | 46.4 (45.7 to 47.4) | 1.01 (0.81 to 1.02) |
| prompt-4k | 2,999 | 1,089.4 (1,089.3 to 1,097.8) | 46.7 (46.4 to 47.8) | 3.14 (3.13 to 3.15) |
| prompt-16k | 12,057 | 1,227.6 (1,226.0 to 1,233.4) | 46.0 (45.4 to 47.3) | 10.34 (10.29 to 10.35) |

Sanity checks: 12 of 12 passed (instruction 4/4, retrieval 4/4, tool calls 4/4). 21 of 21 required
requests finished, none failed. 3 min 17 s in all.

### Beside yesterday

| Case | Decode, 0.1.88 | Decode, 0.1.93 | Prompt, 0.1.88 | Prompt, 0.1.93 |
| --- | --- | --- | --- | --- |
| short | 45.5 | 46.4 | | |
| prompt-4k | 45.2 | 46.7 | 1,091.5 | 1,089.4 |
| prompt-16k | 44.8 | 46.0 | 1,233.1 | 1,227.6 |

Reading is the same. Writing is 2 to 3% faster in the medians. That is one run of the suite on each of two
days, with a kernel update between them, so it does not show that the engine is what made the difference.

## Long prompts

Four prompts, one after the other, each with new text, so nothing came from the prefix cache. The text was
this repository's own documentation. The first line held a random seven-digit number, and the question at
the very end asked for it. Then a second question went into the same conversation. Temperature 0. All times
are the client's; "decode" counts thinking and answer together.

| Prompt tokens | First token, s | Prompt tok/s | Decode tok/s | Number found | Second question: first token, s | Second question: decode tok/s (500 tokens) |
| --- | --- | --- | --- | --- | --- | --- |
| 56,445 | 52.85 | 1,068 | 49.8 | yes | 0.46 | 47.7 |
| 56,327 | 53.03 | 1,062 | 48.0 | yes | 0.44 | 47.8 |
| 56,160 | 53.34 | 1,053 | 49.5 | yes | 0.44 | 48.3 |
| 112,970 | 108.48 | 1,041 | 45.8 | yes | 0.54 | 45.5 |

- **A long conversation is read once.** The second question reused all but 16 tokens of the prompt and
  started in about half a second.
- **Room for the conversation comes out of the expert pool.** The engine gave up 169 of 3,695 hot slots at
  56,000 tokens and 427 at 113,000, and took them back when
  the next conversation began. Decode at 113,000 tokens was about 5%
  slower than at 56,000.
- The first answers were 85 to 99 tokens long, so their decode numbers are short samples. The second
  question's 500 tokens are the better ones. They were all thinking: the cap came before the answer.

### What holds reading up

Most experts live in RAM, and reading a prompt copies them to the card over the slot, again and again:

| Prompt tokens | Expert data copied | Time of the prefill | Average over the slot |
| --- | --- | --- | --- |
| 56,445 | 295.70 GiB | 52.45 s | 5.64 GiB/s (6.05 GB/s) |
| 56,327 | 297.49 GiB | 52.63 s | 5.65 GiB/s (6.07 GB/s) |
| 56,160 | 299.02 GiB | 52.94 s | 5.65 GiB/s (6.07 GB/s) |
| 112,970 | 612.20 GiB | 107.94 s | 5.67 GiB/s (6.09 GB/s) |

The engine measured this slot at 6.9 GB/s at start, so the slot was busy at about 88% of its best for the
whole prefill. That is 5.2 to 5.4 GiB copied for every 1,000 tokens read. The card itself can use a Gen5
link; this board gives it Gen3. A faster slot should therefore make reading faster. How much is not known:
nobody has measured this card in one.

## Why the suite's result is nonconforming

No model file could be hashed. Yesterday's record also names the shorter prompts (2,999 and about 12,057
tokens against targets of 4K and 16K); they are the same today.

## Not measured

- An A/B run of the two engine versions on one day.
- Several requests at once, pictures, Ultra (52.4 GB), other KV formats, drafting forced on.
- Answer quality at long context beyond one number near the start of the prompt.
- Cascade-3 on the same long prompts: the owner's NemoChonk stayed up.

Raw results stay on the machine: `~/bench-results/2026-12-24-standard-rtx-5060-ti-nemochonk-0193/` and
`~/bench-results/2026-12-24-long/longbench.jsonl`.
