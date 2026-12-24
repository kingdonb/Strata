# Requirements: Cascade-3 Route Replay Tool (Part 1)

## Background

On a 16 GB card only part of Cascade-3's 2,944 routed experts (128 per MoE
block, 23 blocks) fits in the VRAM expert pool; every miss copies ~5.35 MiB
over the bus. Before anyone proposes a better pool rule we need to know
whether the pool is short of **room** or **badly used**. Part 1 delivers the
offline measurement instrument only: a Python replay tool that reads a routing
trace and answers "what would each admission policy have cost on this trace?"
No engine change, no `--dump-routing` flag (that is Part 2, its own task), no
pack download, no GPU use — the coordinator runs the tool on real traces on
another machine (2026-12-24 coordinator note, which overrides the older
ticket text).

## User stories

- As the ticket coordinator, I point the tool at a real `routes_prefill.bin`
  (or an upstream-format routing trace), get lookups/hits/copies/evictions for
  `engine`, `lru`, `lfu-decay` and `best` (Belady) side by side, plus the
  per-pass room bound, pass-to-pass overlap and top-N concentration — and get
  every number also as JSON, so I can compute headroom and write the verdict.
- As the coordinator running calibration, I read the tool's `--help` and find
  the exact engine commands to trace a prompt and the exact replay command to
  compare against, so the `engine` row must equal the engine's own `[c3] perf`
  counts.
- As CI (the fork-check workflow), I run the tool's test file and it stays
  green, so the tool cannot silently rot between tickets.
- As a fork developer, I get a clear one-line error (not a traceback) when a
  trace file is cut off, and the same numbers from either input format.

## Scope

In (Part 1 exactly, per the coordinator note):

- `tools/cascade3_route_replay.py` — the replay tool.
- `tools/test_cascade3_route_replay.py` — its tests (hand-worked traces + one
  real-size synthetic trace, fixed seed, must finish under a minute).
- One line in `.github/workflows/fork-check.yml` adding that test to the
  fork's pytest list.
- `pr-body-draft.md` (this spec folder) — the pull-request text; the
  coordinator opens the PR.

Out (not this ticket): steps 5–7 of the ticket (the four prompt files, real
traces, calibration runs), the result tables, the room-vs-policy verdict, the
`docs/CASCADE3.md` section, any engine/C++ change, the `--dump-routing` flag
(Part 2), Metal, look-ahead prediction, any change to what the pool keeps.
Downloading the pack or any model file is forbidden in this sandbox.

## Acceptance criteria

1. The tool reads both input formats and auto-detects them: (a) a C3PARDMP
   `routes` dump (`routes_prefill.bin`, ids as `[blocks][tokens][topk]`,
   cut into passes of `--chunk` tokens, default 512); (b) upstream
   `--dump-routing` records (int32 layer, int32 k, k int32 ids, k float32
   weights, no header), where a pass ends when the layer number drops.
2. A lookup is one distinct expert within one (block, pass), taken in
   first-seen order. Repeats inside a pass collapse; repeats across passes do
   not.
3. Policies on the same lookups reproduce the hand-worked numbers exactly
   (see design.md for the traces):
   - micro trace (1 block, 8 experts, `--chunk 1`, five 1-token passes), 3
     slots: `lru` = 3 hits, 7 copies, 4 evictions; `best` = 5 hits, 5
     copies, 0 evictions (all three pinned — ties skip the new expert, per
     review point 4); 8 slots: all four policies 5 copies; overlap 2 of 8;
     `--top 2` covers 7 of 10 lookups.
   - engine-rule trace (2 blocks, 8 experts, top-2, 5 slots, two passes):
     14 lookups, 3 hits, 11 copies, 0 evictions, seated `{0,1,2}` and
     `{5,6}`; with `{0,1}` and `{5,6}` seated before (the same trace with
     `--warm-bos`): 7 hits, 7 copies.
4. The engine-rule trace gives equal `results`, `overlap`, `top_n` and pass
   segmentation from both input formats (whole-JSON equality cannot hold:
   path, format and sha256 differ — review point 6).
5. A cut-off, oversized, out-of-range (layer ≥ 23 or expert id ≥ 128), or
   unreadable file is refused with a one-line error on stderr and exit 1
   (both formats; no traceback, no partial report).
6. `--warm-bos` first seats the distinct experts of token 0 (≤ 138 = 23×6)
   the way the server's startup BOS step does — seat while a free slot
   remains, no per-block quota — and those seats are not counted in the
   report. A slot count below the warm expert count is refused with a
   one-line error and exit 1 (the engine's decode step would evict, not
   skip — review point 2).
7. The report prints, per slot count: lookups, hits, copies, evictions for
   each policy; the per-pass room bound `min(1, slots / distinct experts of
   the pass)`; the share of a pass's experts that the pass before also used;
   and the share of lookups going to each block's `--top N` most-used
   experts (default 64). The block count is printed and put into the JSON
   (dump header, or records' highest layer + 1, or `--blocks N`; review
   point 3).
8. `--slots` is required with no default; running without it exits 2
   (review point 7).
9. `--json FILE` writes every printed number (options, per-pass stats,
   per-policy rows).
10. `--help` contains the exact calibration command block for the coordinator
    (trace with `--path-parity`, serve with `GEN 1`, both CPU switches off,
    the replay command with `--warm-bos`, and the pass/fail rule for the
    `[c3] perf` comparison; `resident_experts=`/`[c3] perf` grepped in the
    stderr file and `DONE` in the stdout file — review point 5).
11. `tools/test_cascade3_route_replay.py` passes and is listed in the
    fork-check pytest list beside the other `tools/test_cascade3_*.py`
    entries.
12. A synthetic trace of real size (23 blocks, 128 experts, top 6, 4,608
    tokens, fixed seed) replays in under 60 s; the measured time is reported
    in the PR.
13. `python3 tools/check_no_ggml.py --sources` reports 0 problems; no file
    under `engine/` is touched; `terminal/data/settings-register.json` is not
    regenerated.

## Non-goals

- Any verdict on room-vs-policy from real data (the coordinator's).
- Headroom math, prefill-time measurement, any GPU run.
- Part 2 (`--dump-routing`, decode replay) — becomes its own task after Part 1
  merges.
- The older open question "can token ids predict the experts?" (ticket
  spt_01maj0b2yepf06rvepddb5qp3s) — not touched here.

## Open Questions

None — both were answered by the design review: `best` skips the new expert
on a tie (compare with `>=`, review point 4), and the tool takes exactly one
trace per run.
