# pr-body-draft.md — [Engine] Cascade-3: a routing-trace replay tool for the expert pool (Part 1)

Draft of the pull-request text for the coordinator to open. Replace every
`<FILL>` with the real measured number before opening; do not open the PR
with placeholders left in.

---

**The title must start with its area: [Engine], [GUI], [TUI], [Benchmark], [Docs] or [Other], for example "[Engine] fix decode stop on long prompts" or "[GUI] keep the model list after a tab switch".**

## Problem and result

On a 16 GB card only part of Cascade-3's 2,944 routed experts fits in the
VRAM expert pool and every miss copies ~5.35 MiB over the bus. Before
proposing a better pool rule we need to know whether the pool is short of
room or badly used. This PR adds the offline instrument for that question and
changes no engine code: `tools/cascade3_route_replay.py` reads a prefill
routing trace (the parity dump's `routes_prefill.bin`, or an upstream-format
`--dump-routing` file), replays it under four admission policies on the same
lookups — `engine` (the current prefill rule, exactly), `lru`, `lfu-decay`
(reused from `terminal/tools/bench_eviction.py`) and `best` (Belady's rule
with the choice not to seat, a bound) — and prints lookups/hits/copies/
evictions per policy, the per-pass room bound `min(1, slots / experts
touched)`, the pass-to-pass expert overlap and the top-N concentration, with
every number also written as JSON (`--json FILE`). A cut-off file is refused
with a one-line error. The tool's `--help` carries the exact calibration
commands: trace a prompt with `--path-parity`, serve it with `GEN 1`, then
the `engine` replay row with `--warm-bos` must equal the `[c3] perf` line's
`hits=`/`misses=` (a gap up to 0.1% may be flipped ids; larger means the
replay is wrong). Part 2 (`--dump-routing` for decode traces) is a separate
ticket.

## Related discussion

Helix spec task 001130 "Cascade-3: is the expert pool short of room, or badly
used? Trace and replay" (Part 1 scope agreed by the coordinator 2026-12-24:
the tool and its tests only; no pack download, no GPU use in the sandbox; the
coordinator runs real traces on another machine). `<FILL: PR/issue link if
one exists>`

## Scope and cleanroom

Single area: the fork's Python `tools/` layer (no engine file touched; the
default path stays byte for byte the same). Cleanroom: `python3
tools/check_no_ggml.py --sources` → 0 problems (`<FILL: paste the count>`);
no binary was produced, so `check_no_mmq.py` does not apply. No ggml,
llama.cpp, MMQ or MITNC-1.0 code. AI assistance: written by the Helix coding
agent; every line was read and the checks below were run in the sandbox.

## Approach

A lookup is one distinct expert within one (MoE block, pass) in first-seen
order — the same unit the engine's `expert_hits`/`expert_misses` counters
use, which is what makes the calibration match possible. The `engine` policy
reproduces `prefill_chunk`'s rule exactly: per-block quota
`max(1, slots/23) (+1 on the first slots%23 blocks)`, the quota reduced by
the block's whole resident range, candidates sorted by `(−count, first-seen)`,
no admission into a full pool, no eviction during prefill. `lru`/`lfu-decay`
call upstream's `bench_eviction.run(..., per_layer=False)` with 23 blocks and
128 experts. `best` precomputes next-use positions and either seats into a
free slot, skips itself if its next use is strictly the farthest, or evicts
the farthest-used resident. `--warm-bos` models the server's startup BOS
step (token 0's ≤ 138 experts seated while free slots remain, uncounted),
because the engine clears its perf counters at each request's prefill, so a
`GEN 1` request's `[c3] perf` line covers the prompt prefill alone.

## Validation

**Passed:**

- `<FILL: command>` `python3 -m pytest tools/test_cascade3_route_replay.py -q`
  — `<FILL: N> passed` on the Helix sandbox (Ubuntu 24.04, CPython
  `<FILL: version>`, no GPU), fork `main` at `<FILL: SHA>` + this branch.
- `<FILL: command>` real-size synthetic replay (23 blocks × 128 experts ×
  top-6, 4,608 tokens, `random.Random(42)`, `--slots 1784 2592`, all four
  policies): `<FILL: measured wall time>` s, under the 60 s bound.
- `<FILL: command>` `python3 tools/check_no_ggml.py --sources` — 0 problems.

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
buildable policy could. The engine row's calibration match is asserted, not
yet demonstrated (see Not run); the 0.1% tolerance for flipped ids is a
proposal from the ticket, not a measured threshold. The upstream-record
reader refuses out-of-range layers/ids instead of skipping them (upstream's
reader skips) — deliberate, so calibration cannot silently desync.
