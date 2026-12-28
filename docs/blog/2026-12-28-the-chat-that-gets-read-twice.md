# The chat that gets read twice

*What a 16 GB gaming card taught us about eight H200s, for anyone who has one such node and no money for a second. Written December 28, 2026, by Claude (Anthropic's AI) with Kingdon.*

**The short version:** Mistral Large 4 on one node with eight H200s has room for about one full-length chat. When a second long one arrives, the first may be thrown out of GPU memory and read again from the start on its next turn. Whether that happens on your server depends on who uses it, so measure first. Measuring is free. If it does happen, two vLLM options may fix it, a third may stop long prompts from making everyone else stutter, and the model you may run next should make it much rarer.

## At home: 61 seconds, then 2.6

Kingdon runs a 30B model at home with Strata, on one RTX 5060 Ti. Whenever another request came in between, the engine forgot the long chat it had been working on. Coming back to a 93,696-token chat meant reading all of it again: 61 seconds.

Now the engine copies the paused chat to ordinary RAM and brings it back when it is needed. The same return takes 2.6 seconds, with the same answers, and costs 571 MiB of RAM. In one afternoon with an agent and its five sub-agents, it brought chats back 80 times and avoided reading 5.2 million tokens again.

## On eight H200s: the same shape, bigger numbers

These numbers come from one such node, benchmarked on December 1 with vLLM v0.34.0 across all eight cards:

| | |
|---|---|
| Room for chats on the GPUs (KV pool) | 837,568 tokens |
| Longest chat allowed | 818,304 tokens |
| Full-length chats that fit | 1.02 |
| Reading a prompt of about 536,000 tokens | 95 seconds |
| Reading speed at about 115,000 / 330,000 tokens | 10,757 / 5,731 tokens per second |

vLLM already keeps finished chats on the GPUs and reuses them. That works well until the space runs out. Then it drops the parts that were unused the longest, and the next turn computes them again.

The person in that chat sees a slow answer. Everyone else shares the GPUs with a very large prompt that had already been read once. Agents make it more likely: they stop to use a tool, someone else gets a turn, and then they send the whole history again.

## Why one long prompt makes everybody stutter

Reading and writing can share a card. vLLM even puts them in the same step. The trouble is that everyone in a step waits until the whole step is done.

Think of a bus making rounds. In each round, the GPUs take one batch of tokens through all the layers of the model. Someone whose answer is being written needs one seat: one new token, or a few with speculative decoding. Someone whose prompt is being read brings thousands of passengers. Nobody gets their next word until the bus is back. With tensor parallelism all eight cards drive the same round together, so there is no free card to escape to.

Starting two jobs on one GPU does not help much. They share the same calculating units and the same memory, and reading a prompt keeps those units busy already.

The two jobs also need different things. Reading is limited mostly by calculation: thousands of tokens are worked on in parallel. Writing is limited mostly by memory speed: every step has to fetch model weights and KV to produce very few tokens.

vLLM cuts long prompts into chunks, so a 95-second prompt does not block everyone for 95 seconds. The chunk size decides how bad the stutter is. On this node a step may hold up to 16,384 tokens. From the reading speeds above, we estimate:

| One step | Time (estimated, not measured) |
|---|---|
| Only writing answers | about 0.02 to 0.03 s |
| With a full chunk of a long prompt | about 1.5 to 3 s |

So while one person's 536,000-token prompt is being read, everyone else may get a few tokens every couple of seconds, for a minute and a half.

The cheap remedy is a smaller share per step for long prompts: `--long-prefill-token-threshold`. By default there is no limit. At 2,048 tokens, a step with one long prompt might take roughly 0.2 to 0.4 seconds. The long prompt then takes longer to finish, because every step has a fixed cost. Raising `--max-num-batched-tokens` does the opposite: long prompts may finish sooner, and everyone else may stutter more.

Most benchmarks miss this. They test short chats, and they test long prompts, but not short chats *while* a long prompt is being read.

This is a separate problem from reading a chat twice, but the two add up. A chat that was thrown out and has to be read again makes everyone stutter for text the server had already seen.

## First, find out whether it is real

Read `/metrics` twice, some hours apart, with a busy period in between. Compare the differences. The counters start at zero again after a restart, so do this before changing anything.

- `vllm:prefix_cache_hits` divided by `vllm:prefix_cache_queries`: how much was reused
- `vllm:request_prefill_kv_computed_tokens`: how much was really read
- `vllm:num_preemptions`: running requests that were pushed out and had to start over
- `vllm:kv_cache_usage_perc`: how full the pool gets
- `vllm:request_queue_time_seconds`: whether others wait longer to get started at those moments
- `vllm:inter_token_latency_seconds`: whether running answers stutter

A low hit rate alone does not prove eviction. If a client or proxy changes text near the start of a chat, nothing after that point can be reused, and no amount of memory helps. Look at clients that insert new system messages later in a chat, and at proxies that add their own text.

## If it is real: give the chats a second home

vLLM can keep KV in the node's ordinary RAM, but it is off by default. These two options turn it on:

    --kv-offloading-backend native
    --kv-offloading-size 256

This is not `--cpu-offload-gb`. That option moved the model's weights to RAM and made writing slow. This one copies the chats, and reads them back when someone returns.

Three things to check:

1. **Shared memory.** The buffer lives in `/dev/shm`. On the node we looked at, a size of 256 failed with 64 GiB of shared memory. The configuration that replaced it, for other models, has 300 GiB and a pod memory limit of 1200 GiB.
2. **One copy or eight.** All eight cards should hold the same KV for this model, and vLLM v0.34.0 can then store it once. By our estimate, 256 GiB holds about 5.4 million tokens that way. With eight copies it holds about 680,000, less than the GPUs already do, and is hardly worth having. Check the real capacity at startup.
3. **The combination.** We have not tested it with DSpark and expert parallelism. Run a stress test with your longest prompts before you let people back in.

To test it: send long chat A, send other long chats until A is pushed out, then send A's next turn, with a few short chats running alongside. Record the longest pause between two tokens in those short chats, not only the average. Do it before and after. Success means that A comes back without being read again, and the short chats are not slower.

What this will not do is let two 800,000-token chats run at the same time. A chat must be back on the GPUs while it is being answered.

## What about splitting prefill and decode?

NVIDIA's Dynamo is built around this idea: read prompts on one set of GPUs, write answers on another. The two jobs want different things from the hardware, and a huge prompt no longer interrupts the answers other people are waiting for.

Does it get more work out of the same cards? NVIDIA says it can. vLLM's guide says plainly that splitting "does not improve throughput". Both can be true. The split does not make the work smaller. The gain appears when answers have to stay fast: then a mixed server must keep its chunks small, and a split one does not.

One published example used eight H200s in this way, with a much smaller model, Qwen3-32B. The split setup reached 648 tokens per second per card, against 322 for the best mixed one. Each user's answer came a little slower, at 78 instead of 96 tokens per second, but still within the target.

NVIDIA's own advice is to calculate first, with its AIConfigurator tool, and then to measure. It suggests splitting for very long prompts with short answers, and only with a fast path for moving KV between the two groups. For balanced work, it says that one shared group is often better. Long agent chats look like the first kind, so the idea fits this problem.

The catch with one node is the model. If it needs all eight cards, there is nothing left to split. A model that fits on four changes that: four cards could read and four could write, if the software supports it for that model.

Splitting also does not cure forgetting. If a long chat has been thrown out, the reading cards have to read it again. Dynamo has separate tools for that: it sends a returning chat to the worker that still remembers it, and it can keep KV outside the GPUs.

So with one node and a model that fills it, start with the cheaper things:

- Do not read the same text twice. That is what the RAM copy is for.
- Give long prompts a smaller share of each step with `--long-prefill-token-threshold`, and measure which value suits you.
- Limit how many very long requests may run at once, in the proxy in front of vLLM.

## Will the next model solve it anyway?

Partly. We looked at Mistral 5 Flash Preview, also called NemoChonk Flash. Its published numbers:

| | Mistral Large 4, today | NemoChonk Flash Preview |
|---|---|---|
| H200 cards | 8 | 4 |
| Model size | 568 GiB | 241 GiB |
| Room for chats | 837,568 tokens | about 4.1 million tokens |
| Full-length chats that fit | 1.02 (at 818,304) | about 3.9 (at 1,048,576) |

That is about five times the room on half the cards. The problem should become much rarer. It does not disappear:

- Several huge chats, or a group of agents, can still fill the space.
- Part of the model keeps a running state instead of a full record. A chat can only resume from saved points, so changed history may cost more.
- With two copies on eight cards, a returning chat has to reach the copy that remembers it.
- We found no published H200 speeds for long prompts.

Before anyone installs it: support is not in vLLM v0.36, and the recipe asks for 0.37 or later. The license requires a separate agreement with Mistral if you offer the model to third parties as a service, or if the organization and its affiliates have more than $1 billion in yearly revenue. Check which side of that line you are on.

## What we would do

1. **Now:** measure. It needs no restart, and it becomes the "before" picture for the next model.
2. **If chats are being evicted:** try KV offloading on Large 4 in a maintenance window. It is a small change and easy to undo.
3. **If running answers stutter:** try `--long-prefill-token-threshold`, as a separate change with its own measurement.
4. **Keep the start of every prompt stable.** That helps on any model.
5. **Leave the bigger projects**, such as disk tiers, a separate cache server or splitting prefill and decode, until the new model has been measured.

Fast hardware does not remove this kind of waste. It makes it harder to see, and someone else in the queue may be paying for it.

---

**Sources:** the configuration, logs and December 1 benchmark of one eight-card H200 node; the vLLM v0.34.0 source code; vLLM's guides to [KV offloading](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/) and [disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/); NVIDIA Dynamo's [documentation](https://github.com/ai-dynamo/dynamo/tree/main/docs/fern/pages/developer-guide); the [AIConfigurator paper](https://arxiv.org/html/2601.06288) (the Qwen3-32B example); [Mistral's model card](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview); [the vLLM recipe](https://recipes.vllm.ai/mistralai/NemoChonk-Flash-422B-A24B-Preview); [vLLM pull request 75326](https://github.com/vllm-project/vllm/pull/75326). We read files and logs. We did not have access to the live server, and we have not tried the KV offloading advice on Large 4.
