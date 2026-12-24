# Design: Cascade-3 Route Replay Tool (Part 1)

Baseline: fork `main` at `89d7f2462` (or later; main has moved — look
functions up by name). Three files change: `tools/cascade3_route_replay.py`
(new, ~380 lines), `tools/test_cascade3_route_replay.py` (new, ~260 lines),
`.github/workflows/fork-check.yml` (+1 line). Total well under 600. No engine
file is touched, so the default path stays byte for byte identical.

## What a lookup is

The engine's counters (`perf_.expert_hits` / `expert_misses`) count one event
per **group** = one distinct expert within one (MoE block, prefill chunk), no
matter how many (token, k) slots routed to it. The replay must count the same
unit, or calibration can never match:

- **Lookup** = one distinct expert in one block and one pass, in first-seen
  order (pass = one `--chunk`-token chunk, default 512).
- **Hit** = the expert is resident in the pool when its lookup comes up.
- **Copy** = every miss (seated into the pool, or streamed to scratch — both
  cross the bus, so `copies == lookups − hits` for every policy).
- **Eviction** = a seated miss pushed a resident out (`engine` ≡ 0 during
  prefill; `lru`/`lfu-decay` evict on a full-pool miss; `best` evicts only
  when it seats over a resident).

## Input format 1: the parity routes dump

`--path-parity --parity-dump-dir DIR` writes `routes_prefill.bin`
(`c3_main.cpp` `path_parity`, `wr("routes_prefill.bin", "routes", n_moe, n,
k_topk, ...)`): 32-byte header — 8 bytes magic `C3PARDMP`, 8 bytes kind
(`routes`, NUL-padded), 3 little-endian int32 dims `[n_moe, tokens, topk]` =
`[23, tokens, 6]` — then the int32 LE ids. `read_dump` in
`tools/cascade3_block_compare.py` (line 44) already parses it and already
raises one-line ValueErrors for wrong magic, negative dims, truncated and
oversized payloads — **import it** (`import cascade3_block_compare`, same
directory) instead of re-writing the parser. Passes: cut `arr` along tokens
into `ceil(tokens / chunk)` passes; within a pass, blocks 0..n_moe−1 in
order; within a (block, pass), distinct experts in first-seen token-then-k
order.

## Input format 2: upstream `--dump-routing` records

One record = `<ii` (layer, k) + k int32 ids + k float32 weights, no file
header; 56 bytes at k=6. Upstream's `read_trace`
(`terminal/tools/bench_eviction.py:66`) returns a flat, pass-blind list —
write our own reader:

- Read records sequentially; skip the weights. Reject `k < 0` or `k > 1024`
  as malformed. A record cut off mid-way → exit 1, one line:
  `PATH: truncated at record N (byte B): need M more bytes` (coordinator
  requirement). Unlike `bench_eviction`, out-of-range layers or expert ids
  are also refused, not skipped — silent skips would desync calibration from
  the engine.
- **Pass splitting**: consecutive records of one layer belong to one pass;
  when the layer number drops, a new pass starts (prefill is block-major, so
  a chunk is layers 0..22 in a row; a drop back to 0 starts the next chunk).
  `--chunk` is ignored for this format.

## Policy `engine` (the prefill rule, exactly)

From `c3_gpu_engine.cu` `prefill_chunk` (admission L4231–4264, res/cold
split L4265–4272, counting L4406/L4424). State: one global pool of `slots`
residents (as the engine's single `lru_`), a resident-count per block, and
free-slot count. Per pass, per block in order:

1. Group the pass's tokens for this block: distinct experts with counts,
   first-seen order.
2. If `free_slots > 0`: `quota = max(1, slots // n_moe) + (1 if block <
   slots % n_moe else 0)`; `layer_left = quota − (residents among this
   block's experts)` — the count is over the block's whole expert range, so
   earlier chunks' seats and warm-bos seats count; candidates = this (block,
   pass)'s non-resident experts sorted by `(−count, first-seen index)`; admit
   while `layer_left > 0 and free_slots > 0`. A full pool admits nothing.
3. Lookups in first-seen order: resident → hit; admitted → seat (copy, no
   eviction); else → cold copy. No expert is ever evicted during prefill.

## Policies `lru` and `lfu-decay` (reuse upstream)

```python
sys.path.insert(0, str(REPO / "terminal" / "tools"))   # REPO = tools/..'
import bench_eviction
kw = {}
if warm_pairs is not None:                       # --warm-bos (see below)
    kw["prefill_pairs"] = list(reversed(warm_pairs))  # head lands MRU (reviewer R1)
rows = bench_eviction.run(codes, n_layers=n_blocks, n_expert=128,
                          slots_list=slots_list, per_layer=False,
                          policy_names=["lru", "lfu-decay"], **kw)
```

`prefill_pairs` entries are `(layer, expert)` tuples (upstream's `prefill`
unpacks them), and upstream reads the list as a ranking whose head lands at
the MRU end — so the chronological seat list is passed reversed. The review
requires the equivalence test: on the engine-rule trace at 5 slots, lru with
`--warm-bos` (via `prefill_pairs`) must equal a hand loop that looks the four
warm experts up first and then zeroes the counters — both give 2 hits,
12 copies, 11 evictions, and the test pins that.

`per_layer=False` gives the single shared pool the engine has. `run()`'s two
known limits (flat list without passes; oracle must seat every miss) do not
apply to these two candidates: a pass-blind flat list is exactly what a
server-side LRU/LFU would see, and neither uses the oracle. `copies =
lookups − hits` from the returned rows. `bench_eviction`'s import-time
dependency `make_profile` is pure stdlib (argparse/struct/collections/
pathlib), so importing it in CI is safe. Do **not** use
`tools/replay_cache_policy.py` — it is hardwired to 48 layers × 512 experts.

## Policy `best` (Belady with the not-seat choice)

A bound, not a buildable policy. Precompute each code's next-use index by one
reverse scan of the whole lookup list (never used again = ∞). On a miss:

- A free slot exists → seat (never worse; matches what any server would do).
- Pool full: if the new expert's next use is **strictly farther** than every
  resident's → skip it (scratch copy, no state change); else seat it and
  evict a resident with the farthest next use (ties: the least-recently
  seated).

Hand-check on the micro trace at 3 slots gives 5 hits, 5 copies, **0
evictions** — the tie rule (`>=`, not `>`, per the review) means the never-
again experts are skipped rather than swapped for each other, and the test
pins all three numbers.

## `--warm-bos`

The server's startup BOS step (a decode step run when `STRATA_CPU_EXPERTS=0`)
seats token 0's experts before any prompt prefill; the engine clears the perf
counters at each request's prefill (`c3_main.cpp:5013` comment), so with
`GEN 1` the `[c3] perf` line covers the prompt prefill alone and the warm
seats show up only as pool state. Replay equivalent: for blocks 0..22, token
0's distinct experts in first-seen order, **seat while a free slot remains**
(the decode warm rule — no per-block quota; with 1,784 or 2,592 slots every
block's quota ≥ 77 > 6, so this equals the prefill rule's seating), then
reset all counters and replay the file's passes as usual. If a requested slot
count is **below the warm expert count, refuse** with a one-line error and
exit 1: the engine's decode step would evict, not skip (review point 2).
Token 0's experts:
format 1 → `arr[:, 0, :]`; format 2 → the first record of each layer-run
inside pass 1. Without `--warm-bos`, no warm seats (and the calibration match
is then expected to fail — say so in `--help`).

## CLI and output

```
python3 tools/cascade3_route_replay.py TRACE [--chunk 512] [--slots N]...
            [--warm-bos] [--blocks N] [--top 64] [--json FILE]
```

Auto-detect the format from the first 8 bytes (`C3PARDMP` → dump, else
upstream records). `--slots` is **required, no default** (review point 7: a
silent default would be some other card's number; missing → exit 2);
repeatable, and a comma list is accepted. The block count comes from the
dump's header, or for records from the highest layer + 1; it is printed and
put into the JSON (`blocks`, `blocks_source`); `--blocks N` overrides a
records trace that lacks the last blocks (must cover every observed layer,
max 23; a dump refuses a mismatching `--blocks`). Layers ≥ 23 and expert ids
≥ 128 are refused in both formats. Exit codes: 0 clean, 1 refusal (one-line
stderr reason), 2 usage (argparse) — the house convention
`cascade3_block_compare.py` documents. Stdout: an input line (path, format,
sha256, block count and source, shape, pass count), then per slot count a
4-row policy table plus the per-pass room bounds; the overlap and top-N
lines print once above the tables. `--json` writes every printed number:

```json
{"tool": "cascade3-route-replay",
 "input": {"path": "...", "format": "dump", "sha256": "...", "blocks": 23,
           "blocks_source": "header", "experts_per_block": 128,
           "tokens": 4608, "topk": 6, "passes": 9, "chunk": 512,
           "warm_bos": true, "warm_experts": 138},
 "results": [{"slots": 1784, "policy": "engine", "lookups": 22104,
              "hits": 8124, "copies": 13980, "evictions": 0,
              "room_bound_per_pass": [0.73], "room_bound_min": 0.71,
              "room_bound_mean": 0.72}],
 "passes": [{"tokens": 512, "experts": 2449, "per_block": [107, ...]}],
 "overlap": {"shared": 1234, "of": 2601, "share": 0.474,
             "per_pass": [[1, 2], [1, 2], [0, 2]]},
 "top_n": {"n": 64, "lookups": 18210, "of": 22104, "share": 0.824}}
```

A records file's per-pass count is under the key `records` (each record is
one (token, block) pair) instead of `tokens` — the two formats count
different units, so the two-format test compares the pass list on its
segmentation (`experts`, `per_block`, pass count), and `results`/`overlap`/
`top_n` wholesale (review point 6: whole-JSON equality cannot hold — path,
format and sha256 differ).
```

Top-N ranks each block's experts by lookup count desc, expert id asc at the
tie; the share sums the top-N lookups over all blocks. Overlap follows the
hand-worked form: `Σ |pass_i ∩ pass_{i−1}|` over `Σ |experts of pass_i|` for
i ≥ 2 (micro trace: 2 of 8).

## `--help` embeds the calibration command

The help text ends with this block verbatim (the coordinator copies it; note
the engine's `--slots 1` is conversation slots, not the expert pool):

```
Calibration against the engine (on a machine with the card and the pack
P.c3q; BOTH CPU switches off in both runs - a CPU expert changes the last
bits and then some ids):

  export LD_LIBRARY_PATH="$PWD/.scratch/cudalibs" \
         STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0
  C3=.scratch/build-c3cuda/strata-cascade3; mkdir -p .scratch/dump
  timeout 1800 $C3 --path-parity --pack P.c3q --ctx 8192 \
    --parity-tokens-file .scratch/prose.ids --parity-dump-dir .scratch/dump
  echo "GEN 1 $(tr -s '[:space:]' ',' < .scratch/prose.ids)" | \
    timeout 600 $C3 --serve --pack P.c3q --ctx 8192 --slots 1 \
    --vram-experts-mb 9549 > .scratch/prose.out 2> .scratch/prose.err
  grep -E "resident_experts=|\[c3\] perf" .scratch/prose.err
  grep "DONE" .scratch/prose.out
  python3 tools/cascade3_route_replay.py .scratch/dump/routes_prefill.bin \
    --slots 1784 --warm-bos --json .scratch/prose.json

Keep routes_prefill.bin, delete the rest of the dump dir. The ids file is
whitespace-separated; the server wants them comma-joined (the tr above). The
engine prints its protocol lines (DONE among them) on stdout and its
diagnostics (resident_experts=, [c3] perf) on stderr, hence the two greps
(review point 5). resident_experts= must say 1784 slots and DONE must count
4,608 prompt tokens. The [c3] perf line's hits= and misses= must equal the
engine policy row (hits == hits, lookups == hits + misses). A gap up to 0.1%
may be ids that flipped between the two runs - report it; a larger gap means
the replay is wrong: stop and find out why. Repeat one prompt with
--vram-experts-mb 13874 and --slots 2592.
```

Assumptions baked into the match (state them in the help too): the plain
`--serve` run preloads no experts besides the BOS step (no `--expert-profile`
on the command line), and the upstream-record reader refuses out-of-range
ids instead of skipping them.

## Tests (each fails against a stub)

unittest + subprocess, the house pattern of `tools/test_cascade3_block_compare.py`
(`run_tool` helper; local 10-line `write_dump` writer; `--json` parsing as
the assertion surface; stdlib `random.Random(seed)`, no numpy needed in the
test). `--chunk 1` makes the micro trace one pass per token.

| Case | Pinned |
|---|---|
| micro, 3 slots | `lru` 3/7/4 (hits/copies/evictions); `best` 5/5/**0**, all three pinned (review point 4) |
| micro, 8 slots | all four policies 5 copies (5 hits) |
| micro stats | overlap 2 of 8; `--top 2` → 7 of 10 lookups |
| engine rule, 5 slots | 14 lookups, 3 hits, 11 copies, 0 evictions, seated {0,1,2}+{5,6} |
| engine rule + `--warm-bos` | 7 hits, 7 copies (token 0 = (0,1) block 0, (5,6) block 1); slots 3 < 4 warm experts → refused, exit 1 (review point 2) |
| both formats | dump (`--chunk 4`) vs records → equal `results`, `overlap`, `top_n` and pass segmentation (review point 6) |
| lru warm mechanism | `prefill_pairs=reversed(warm)` equals the hand-loop-then-zero counters, both 2/12/11 (review point 1) |
| refusals | truncated dump, truncated record, oversized dump, missing file, layer 23, expert 128 — all exit 1, one-line stderr, no traceback |
| `--blocks` | records `--blocks 23` accepted (blocks=23); `--blocks 1` refused (trace has layer 1); dump `--blocks 3` refused (header says 2) |
| `--slots` | missing → exit 2 (review point 7) |
| real size | 23×128×6, 4,608 tokens, `random.Random(42)`; `--slots 1784,2592`, all policies; < 60 s (measured 0.29 s); `lookups == hits + copies` per row; `engine` evictions == 0 |

The real-size trace is uniform-random ids (a worst case for distinct-expert
counts; the real traces are the coordinator's). Expected tool cost: ~26k
lookups × 4 policies × 2 slot counts ≈ 0.2 M sim steps plus a 2.5 MB parse —
seconds, not minutes; the 60 s bound has ample margin.

## Learnings for the implementer

- The engine's prefill admission is quota-balanced per MoE layer, not
  greedy-first-seen: sort candidates by `(−count, first-seen)`, subtract the
  block's whole resident range from the quota, admit nothing once the pool is
  full, never evict during prefill. Getting the resident-subtraction wrong is
  the easy mistake (it is why the "seated before" variant gives 7/7, not 8/6).
- `bench_eviction.Lru.prefill(pairs)` treats its list as a *ranking* (head
  ends up MRU), not a chronology — `prefill_pairs=list(reversed(warm))` is
  the way to hand it chronological seats (review point 1), and the hand-loop
  equivalence test proves the two agree (2/12/11 both ways).
- Keep every sim in ONE code space: the `best` sim first mixed BE-encoded
  int codes (play) with `(block, expert)` tuples (warm) and crashed on heap
  ties (`'<' not supported between int and tuple`). The BE-encoded list is
  only for `bench_eviction.run`; the sims work on tuples.
- A parity dump is `[blocks][tokens][topk]` — block-major. A fixture written
  token-major reads as a different, perfectly valid trace: no error, only
  wrong numbers.
- The engine prints protocol lines (DONE) on stdout and diagnostics
  (resident_experts=, [c3] perf) on stderr — grep each in its own file.
- The `[c3] perf` line's counters are cleared at each request's prefill, so a
  `GEN 1` request reports prefill-only numbers; the startup BOS seats persist
  as pool state but are not counted. This is why `--warm-bos` exists and why
  its seats must be uncounted.
- `read_dump` (`tools/cascade3_block_compare.py`) is the only parser the
  C3PARDMP header needs; it already gives the one-line truncated/oversized
  errors the coordinator asked for.
- Tests in `tools/` are subprocess-driven unittests run from the repo root by
  fork-check; `make_profile` (pulled in by `bench_eviction`) is stdlib-only,
  so importing upstream's sim layer in CI is safe.

## Part 2 pointer (not this ticket)

`--dump-routing FILE` writes upstream records (writer in a CUDA-free header,
`layer 0..22`, `k = 6`, weights 0.0, 56 bytes/record); decode replay seeds
`run(..., prefill_pairs=<engine pool MRU-first>)` and replays per-token
passes with `lru`/`lfu-decay`/`best`. Own task, after Part 1 merges.
