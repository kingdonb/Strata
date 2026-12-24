# pr-body-draft.md — ready to open (the coordinator opens the PR)

All numbers below are real measurements from this sandbox; nothing left to
fill in. Base: fork `main` at `89d7f2462`; branch
`feature/001130-cascade-3-route-replay`, head commit `8eba595de` (single
commit; rebased on `main` — `main` was an ancestor when pushed, verified with
`git merge-base --is-ancestor`).

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

## Problem and result

On a 16 GB card only part of Cascade-3's 2,944 routed experts fits in the
VRAM expert pool and every miss copies ~5.35 MiB over the bus. Before
proposing a better pool rule we need to know whether the pool is short of
room or badly used. This PR adds the offline instrument for that question and
changes no engine code: `tools/cascade3_route_replay.py` reads a prefill
routing trace — the parity dump's `routes_prefill.bin` (cut into passes of
`--chunk 512`) or an upstream-format `--dump-routing` file (records of one
layer in a row are one pass; a layer drop starts the next) — and replays the
same lookups (one distinct expert per MoE block and pass, first-seen order —
the unit the engine's `expert_hits`/`expert_misses` counters use) under four
admission policies: `engine` (the current prefill rule, exactly), `lru` and
`lfu-decay` (reused from `terminal/tools/bench_eviction.py`), and `best`
(Belady's rule with the choice not to seat — a bound, not a buildable
policy). It prints lookups/hits/copies/evictions per policy, the per-pass
room bound `min(1, slots / experts touched)`, the pass-to-pass expert overlap
and the top-N concentration; `--json FILE` writes every printed number.
`--slots` is required with no default; the block count comes from the dump's
header (or the records' highest layer + 1, or `--blocks N`), is printed and
goes into the JSON; layers ≥ 23 and expert ids ≥ 128 are refused. A cut-off
or out-of-range file is refused with a one-line error, never a traceback.
The tool's `--help` carries the exact calibration commands: trace a prompt
with `--path-parity`, serve it with `GEN 1`, then the `engine` replay row
with `--warm-bos` must equal the `[c3] perf` line's `hits=`/`misses=` (a gap
up to 0.1% may be flipped ids; larger means the replay is wrong — stop and
find out why). `--warm-bos` seats token 0's ≤ 138 experts the way the
server's startup BOS step does and counts them nowhere. Part 2
(`--dump-routing` for decode traces) is a separate ticket.

## Related discussion

Helix spec task 001130, "Cascade-3: is the expert pool short of room, or
badly used? Trace and replay" — Part 1 scope agreed by the coordinator
(2026-12-24): the tool and its tests only; no pack download and no GPU use in
the sandbox; the coordinator runs the tool on real traces on another machine.
The design was reviewed and approved (Claude Code, for the owner, 2026-12-24)
with seven corrections, all applied. The PR is 794 changed lines across 3
files — above the 600-line flag line, with the linked scope-approved ticket
as the rule requires; most of the size is the tests and the `--help`/
calibration text.

## Scope and cleanroom

Single area: the fork's Python `tools/` layer (no engine file touched; the
default path stays byte for byte the same). Cleanroom:
`python3 tools/check_no_ggml.py --sources` → "73 files carry provenance
wording, 0 problem(s)". No binary was produced, so `check_no_mmq.py` does not
apply. No ggml, llama.cpp, MMQ or MITNC-1.0 code. AI assistance: written by
the Helix coding agent; every line was read and the checks below were run in
this sandbox.

## Approach

A lookup is one distinct expert within one (MoE block, pass) in first-seen
order — the same unit the engine's counters use, which is what makes the
calibration match possible. The `engine` policy reproduces `prefill_chunk`'s
rule exactly: per-block quota `max(1, slots/23) (+1 on the first slots%23
blocks)`, the quota reduced by the block's whole resident range, candidates
sorted by `(−count, first-seen)`, nothing admitted into a full pool, no
eviction during prefill. `lru`/`lfu-decay` call upstream's
`bench_eviction.run(..., per_layer=False)` with 23 blocks and 128 experts;
`--warm-bos` reaches them through `run(..., prefill_pairs=reversed(warm))`
(upstream reads the list as a ranking whose head lands MRU), and a test
proves that equals a hand loop that looks the warm experts up first and then
zeroes the counters. `best` precomputes next-use positions and seats into a
free slot; into a full pool it seats only when its next use is strictly
nearer than the farthest resident's — on a tie it skips the new expert (so
evictions are never inflated by swaps that bring nothing). The
upstream-record reader refuses out-of-range layers/ids instead of skipping
them (upstream's reader skips) — deliberate, so calibration cannot silently
desync.

## Validation

**Passed:**

- `python3 -m pytest tools/test_cascade3_route_replay.py -q -p no:cacheprovider`
  → **9 passed** in 2.42 s — Helix sandbox (Ubuntu 24.04, CPython 3.13 venv,
  no GPU used), fork `main` at `89d7f2462` + this branch (commit
  `8eba595de`). The 9 tests pin every hand-worked trace: micro `lru` 3/7/4
  and `best` 5/5/0 at 3 slots; 5 copies at 8 slots; overlap 2 of 8; top-2
  7 of 10; engine rule 14/3/11/0 cold with seated sets {0,1,2}+{5,6}, 7/7
  warm; both input formats equal; six refusal cases; `--slots` required;
  the lru warm mechanism equal to the hand loop.
- Real-size synthetic replay (23 blocks × 128 experts × top-6, 4,608 tokens,
  `random.Random(42)`, `--slots 1784,2592`, all four policies): **0.29 s**
  wall time, under the 60 s bound (measured by the test itself).
- `python3 tools/check_no_ggml.py --sources` → 0 problem(s).
- `python3 -m pytest tools/test_cascade3_block_compare.py -q` → 13 passed
  (the neighboring tool's tests unaffected).

**Failed:**

none observed

**Not run:**

- The four real 4,608-id prompt traces and the 19.51 GiB
  `cascade3-q4g32-bf16trunk.c3q` pack — not downloaded, per the coordinator's
  sandbox rule (the shared server's disk; the coordinator runs the tool on
  real traces on another machine). The tool is proven on the hand-worked
  traces and the synthetic real-size trace only.
- Calibration against the engine's `[c3] perf` line — needs the card and the
  pack; the exact commands are in the tool's `--help`.
- Any GPU run, and the `--vram-experts-mb 13874` (2,592-slot) repeat — same
  reason.
- No engine/C++ file changed, so no CUDA/HIP/SYCL/Metal build applies.

## Quality and parity

n/a — no model math, kernels or engine code changed; the tool only reads
routing ids that existing engine flags already write.

## Limits

`best` assumes a fixed future (Belady): it is a bound on any online policy,
not a candidate; if only `best` recovers headroom, the trace cannot say a
buildable policy could. The engine row's calibration match is asserted by
design and tested against the tool's own model, not yet demonstrated against
the running engine (see Not run); the 0.1% tolerance for flipped ids is a
proposal from the ticket, not a measured threshold. The real-size synthetic
trace is uniform-random ids — a worst case for distinct-expert counts, not a
quality statement about real routing. `--warm-bos` with fewer slots than
warm experts is refused rather than simulated, because the engine's decode
step would evict there and this tool models prefill admission.
