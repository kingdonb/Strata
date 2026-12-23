# Requirements: Could Cascade-3 take an n-gram memory table (PLE / Engram)

## Background

The owner wants to know whether a table of rows looked up by recent token ids — kept in system RAM
or on the SSD and added to the residual stream — could add knowledge or skills to the Cascade-3
engine (Nemotron-Labs-Cascade-3-30B-A3B) **without using VRAM**, and whether such a table could be
trained by us in place of LoRA weights. Upstream engines already run two variants of this idea
(Qwen3.8-Flash-Next / Qwen4 "PLE", Tencent Hy4-Flash "Engram", and per the request a DeepSeek
Engram path at tag v0.2.40), so the question is "what would it take in Cascade-3", not "does the
idea exist".

Claude's first reading, to be checked, not trusted: Cascade-3's `config.json`
(`NemotronHForCausalLM`) has no such table and nothing named "shortcut"; its one always-on part is
the shared expert (`n_shared_experts` 1, width 3712).

This is a **reading and design-only ticket**: one new documentation file. No code, no GPU, no model
downloads, no benchmarks.

## User stories

1. As the fork owner, I want one short doc that answers "could Cascade-3 take an n-gram memory
   table, and what would it cost", so I can decide whether to spend a ticket on it.
2. As the fork owner, I want the training side stated honestly — what memory it needs, why it
   cannot run inside `strata-cascade3` (no backward pass) or on a 16/20 GB card, the smallest
   realistic setup, and how trained rows differ from LoRA (sparse row touches; grow/swap while
   serving) — so I am not sold a fantasy.
3. As a reviewer, I want every statement labeled as *read in code* (file and line), *read in a
   paper or model card* (link), or *inference*, so I can verify instead of trust.
4. As the fork owner, I want a proposed first experiment that costs the least and tells the most —
   with hardware, hours, data, and a result that would stop the idea — so the next decision is cheap.
5. As a maintainer, I want the doc in the fork's plain-words docs style (short sentences,
   non-technical first), so it fits the rest of `docs/`.

## Acceptance criteria (Done when)

- `docs/CASCADE3_ENGRAM.md` exists, is the only changed/new file in the PR, and is **under 300 lines**.
- It has the three parts:
  - **Part 1 — how upstream does it:** the main engine's PLE path (table file opening and
    `--ple-io direct|ram|mmap`; how a row's key is made from token ids — n-gram length, hash,
    number of tables/heads; row width and stored format; rows read per token; layers where rows are
    added; whether a gate or projection sits between row and residual; table size on disk per
    model) and the DeepSeek engine's Engram path (`engine/src/dsv41/ds4_engram_io.hpp` and its
    callers, same questions; third-party Project Maya port files named). Plus: what both have in
    common, in ten lines.
  - **Part 2 — Cascade-3 as it is:** confirm or correct "no n-gram table, no 'shortcut' tensor or
    config key" (list the tensor name prefixes in the pack and the config keys checked); say what
    the shared expert is and why it is not the same thing; name where a row could be added (after
    the embedding, before one early and one middle block, with the block kinds) and the residual
    width (2688).
  - **Part 3 — what bolting one on would take:** inference side (lookup, add, file format, on-disk
    size table for three shapes, RAM/SSD traffic per token, engine files that change with a line
    estimate, opt-in and bit-identical output when no table is loaded); training side (honest
    memory statement, why not in `strata-cascade3`, smallest realistic setup, the sparse-row
    property vs LoRA); what such a table can and cannot learn when added to a model not trained
    with one (published results separated from forum claims); carrying a table to a newer model
    (keys/data/recipe carry, rows do not; any published mapping way marked unproven if so).
- It has the comparison table "upstream PLE vs DeepSeek Engram vs what Cascade-3 would need".
- It has a list of open questions.
- It has a proposed first experiment (cheapest, most informative) with what it needs (hardware,
  hours, data) and what result would stop the idea.
- **No promise of any gain.** Words like "lossless"/"zero overhead" do not appear without a test
  that would fail if they were false; unmeasured things say "not measured".
- Every statement carries one of the three labels; the PR is titled `[Docs] …` and opened on
  kingdonb/Strata only.
- `python3 tools/check_no_ggml.py --sources` reports 0 problems (should be trivially green — no
  code changes).

## Non-goals

- No engine code change, no build, no GPU run, no model download, no benchmark.
- No edit to `engine/src/cascade3/metal/` (n/a anyway — no code in this PR).
- No LoRA/training implementation; Part 3's training section is analysis on paper only.

## Constraints

- Docs style per `AGENTS.md`: plain words, short sentences; claims labeled; no claim without a
  measurement.
- Fork rules sections 6 and 6a apply: one feature per ticket (< 600 lines — this PR is one file
  under 300), rebase onto `main` before the PR, PR body lists what was run and what was not.
- Sandbox facts: the checkout is at 0.2.38; `engine/src/dsv41/` does not exist in it and the newest
  tag seen on `origin` is `v0.2.38-wolf.1` — see design.md for the tag fallback plan.

## Open Questions

1. Tag availability: if `git fetch origin --tags` still shows no `v0.2.40` at implementation time,
   is reading `engine/src/dsv41/*` from upstream's GitHub at tag `v0.2.40` (web fetch, source named
   in the doc) acceptable, or should Part 1.2 wait for the fork to sync first?
2. Depth of the DeepSeek section: the request names `ds4_engram_io.hpp` "and its callers" — if the
   callers are large, is reading the I/O header plus 2-3 callers enough for Part 1.2?
3. For the first experiment: should the doc assume rented cloud time (e.g. one 80 GB GPU for a few
   hours) is available, or should it also price a CPU-only gradient sanity run (much slower, but
   needs no rental)?
