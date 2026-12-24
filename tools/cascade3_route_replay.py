#!/usr/bin/env python3
"""tools/cascade3_route_replay.py - replay a Cascade-3 prefill routing trace under admission policies.

Answers "is the expert pool short of room, or badly used?" for one trace: the
same lookups (one distinct expert per MoE block and pass, first-seen order)
replayed under `engine` (the current prefill rule, exactly), `lru`,
`lfu-decay` (upstream's bench_eviction) and `best` (Belady's rule with the
choice not to seat - a bound, not a buildable policy).  Prints lookups, hits,
copies, evictions per policy, the per-pass room bound, the pass-to-pass
expert overlap and the top-N concentration; `--json FILE` writes every
printed number.  The calibration command block for comparing the `engine`
row against the engine's own `[c3] perf` line is in --help.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import struct
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "terminal" / "tools"))

import bench_eviction as BE  # noqa: E402  (upstream's trace tool: encode, run, Lru, LfuDecay)
import cascade3_block_compare as CBC  # noqa: E402  (the C3PARDMP dump reader)

DEFAULT_CHUNK = 512
DEFAULT_TOP = 64
MAX_BLOCKS = 23    # the model's MoE block count; a larger layer is not Cascade-3
MAX_EXPERTS = 128  # routed experts per MoE block

CALIBRATION = """\
Calibration against the engine (on a machine with the card and the pack
P.c3q; BOTH CPU switches off in both runs - a CPU expert changes the last
bits and then some ids):

  export LD_LIBRARY_PATH="$PWD/.scratch/cudalibs" \\
         STRATA_CPU_EXPERTS=0 STRATA_CPU_PREFILL_MAX_TOKENS=0
  C3=.scratch/build-c3cuda/strata-cascade3; mkdir -p .scratch/dump
  timeout 1800 $C3 --path-parity --pack P.c3q --ctx 8192 \\
    --parity-tokens-file .scratch/prose.ids --parity-dump-dir .scratch/dump
  echo "GEN 1 $(tr -s '[:space:]' ',' < .scratch/prose.ids)" | \\
    timeout 600 $C3 --serve --pack P.c3q --ctx 8192 --slots 1 \\
    --vram-experts-mb 9549 > .scratch/prose.out 2> .scratch/prose.err
  grep -E "resident_experts=|\\[c3\\] perf" .scratch/prose.err
  grep "DONE" .scratch/prose.out
  python3 tools/cascade3_route_replay.py .scratch/dump/routes_prefill.bin \\
    --slots 1784 --warm-bos --json .scratch/prose.json

Keep routes_prefill.bin, delete the rest of the dump dir.  The ids file is
whitespace-separated; the server wants them comma-joined (the tr above).
The engine prints its protocol lines (DONE among them) on stdout and its
diagnostics (resident_experts=, [c3] perf) on stderr, hence the two greps.
The engine's --slots 1 above is its conversation-slot flag, not the expert
pool.  resident_experts= must say 1784 slots and DONE must count the prompt's
4,608 tokens.  The [c3] perf line's hits= and misses= must equal the engine
policy row with --warm-bos: hits == hits, lookups == hits + misses.  The
counters are cleared at each request's prefill, so with GEN 1 they cover the
prompt prefill alone.  A gap up to 0.1% may be ids that flipped between the
two runs - report it; a larger gap means the replay is wrong: stop and find
out why.  Repeat one prompt with --vram-experts-mb 13874 and --slots 2592."""


class Refusal(Exception):
    """A one-line refusal: printed to stderr, exit 1."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ordered_counts(lst):
    cnt = Counter(lst)
    return [(e, cnt[e]) for e in lst]


class Trace:
    """A trace cut into passes: passes[p][b] = [(expert, count), ...] in
    first-seen order; first_token[b] = token 0's distinct experts in order."""

    def __init__(self, path, fmt, sha256, n_blocks, blocks_source, tokens, topk,
                 chunk, passes, pass_tokens, first_token):
        self.path = path
        self.fmt = fmt
        self.sha256 = sha256
        self.n_blocks = n_blocks
        self.blocks_source = blocks_source
        self.tokens = tokens
        self.topk = topk
        self.chunk = chunk
        self.passes = passes
        self.pass_tokens = pass_tokens
        self.first_token = first_token

    @property
    def lookups(self):
        """Every (block, expert) lookup in replay order: pass by pass, block by
        block, first-seen within a (block, pass)."""
        return [(b, e) for entries in self.passes for b, elist in enumerate(entries)
                for e, _ in elist]

    @property
    def pass_sets(self):
        return [{(b, e) for b, elist in enumerate(entries) for e, _ in elist}
                for entries in self.passes]


def check_dump_ids(path, arr):
    """Refuse ids the engine cannot have routed (another model's count would
    make the quotas wrong)."""
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= MAX_EXPERTS):
        raise Refusal(f"{path}: expert id outside 0..{MAX_EXPERTS - 1} in the dump")


def read_dump_trace(path, chunk, blocks_arg):
    """A C3PARDMP routes dump (ids as [blocks][tokens][topk]): one pass per
    --chunk tokens, blocks 0..n_moe-1 in order within a pass."""
    try:
        kind, dims, arr = CBC.read_dump(path)
    except ValueError as e:  # read_dump's one-line magic/dims/truncated reasons
        raise Refusal(str(e)) from None
    if kind != "routes":
        raise Refusal(f"{path}: kind '{kind}', want 'routes'")
    n_hdr, tokens, topk = (int(d) for d in dims)
    if n_hdr > MAX_BLOCKS:
        raise Refusal(f"{path}: {n_hdr} blocks in the header; Cascade-3 has {MAX_BLOCKS}")
    if tokens < 1:
        raise Refusal(f"{path}: the dump holds no tokens")
    if topk < 1:
        raise Refusal(f"{path}: the dump holds no routed slots (topk {topk})")
    if blocks_arg is not None and blocks_arg != n_hdr:
        raise Refusal(f"{path}: --blocks {blocks_arg} but the dump header says {n_hdr}")
    check_dump_ids(path, arr)
    passes, pass_tokens = [], []
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        entries = []
        for b in range(n_hdr):
            lst, seen = [], set()
            for row in arr[b, start:end]:
                for e in row:
                    e = int(e)
                    if e not in seen:
                        seen.add(e)
                        lst.append(e)
            entries.append(ordered_counts(lst))
        passes.append(entries)
        pass_tokens.append(end - start)
    first_token = []
    for b in range(n_hdr):
        lst, seen = [], set()
        for e in arr[b, 0]:
            e = int(e)
            if e not in seen:
                seen.add(e)
                lst.append(e)
        first_token.append(lst)
    return Trace(path, "dump", sha256_file(path), n_hdr, "header", tokens, topk,
                 chunk, passes, pass_tokens, first_token)


def read_records_trace(path, blocks_arg):
    """A file of upstream --dump-routing records: <ii layer, k> + k int32 ids +
    k float32 weights, no header.  Records of one layer in a row are one pass;
    a layer drop starts the next one.  Each record is one (token, block) pair."""
    try:
        blob = Path(path).read_bytes()
    except OSError as e:
        raise Refusal(f"{path}: {e.strerror or e}") from None
    off, rec_no = 0, 0
    passes, pass_tokens = [], []
    cur, cur_seen, cur_layer, cur_records = None, None, None, 0
    first_token, max_layer, topk = None, -1, 0
    while off < len(blob):
        if len(blob) - off < 8:
            raise Refusal(f"{path}: truncated at record {rec_no} (byte {off}): "
                          f"{8 - (len(blob) - off)} more bytes for the (layer, k) header")
        layer, k = struct.unpack_from("<ii", blob, off)
        if k < 0 or k > 1024:
            raise Refusal(f"{path}: record {rec_no} (byte {off}): absurd k={k}")
        need = 8 + 8 * k
        if len(blob) - off < need:
            raise Refusal(f"{path}: record {rec_no} (byte {off}): truncated, "
                          f"need {need - (len(blob) - off)} more bytes (k={k})")
        ids = struct.unpack_from("<%di" % k, blob, off + 8) if k else ()
        off += need
        rec_no += 1
        if layer < 0 or layer >= MAX_BLOCKS:
            raise Refusal(f"{path}: record {rec_no} (byte {off - need}): layer {layer} "
                          f"outside 0..{MAX_BLOCKS - 1}")
        if any(e < 0 or e >= MAX_EXPERTS for e in ids):
            raise Refusal(f"{path}: record {rec_no} (byte {off - need}): expert id "
                          f"outside 0..{MAX_EXPERTS - 1}")
        if cur_layer is not None and layer < cur_layer:  # the layer dropped: new pass
            passes.append(cur)
            pass_tokens.append(cur_records)
            cur, cur_seen, cur_records = None, None, 0
        if cur is None:
            cur, cur_seen, cur_layer = {}, {}, layer
            if first_token is None:
                first_token = {}
        cur_layer = layer
        cur_records += 1
        lst = cur.setdefault(layer, [])
        seen = cur_seen.setdefault(layer, set())
        for e in ids:
            if e not in seen:
                seen.add(e)
                lst.append(e)
        if not passes and layer not in first_token:  # pass 0: capture token 0
            ft, fs = [], set()
            for e in ids:
                if e not in fs:
                    fs.add(e)
                    ft.append(e)
            first_token[layer] = ft
        max_layer = max(max_layer, layer)
        topk = max(topk, k)
    if cur is not None:
        passes.append(cur)
        pass_tokens.append(cur_records)
    if not passes:
        raise Refusal(f"{path}: the file holds no records")
    n_blocks = max_layer + 1
    blocks_source = "highest layer + 1"
    if blocks_arg is not None:
        if blocks_arg < n_blocks:
            raise Refusal(f"--blocks {blocks_arg}: the trace has layer {n_blocks - 1}")
        n_blocks, blocks_source = blocks_arg, "--blocks"
    norm = [[ordered_counts(p.get(b, [])) for b in range(n_blocks)] for p in passes]
    ft = [first_token.get(b, []) for b in range(n_blocks)]
    return Trace(path, "records", sha256_file(path), n_blocks, blocks_source,
                 rec_no, topk, None, norm, pass_tokens, ft)


class EngineSim:
    """prefill_chunk's rule, exactly: one shared pool, each block seats its
    hottest non-resident experts up to its quota (quota reduced by the block's
    whole resident range), nothing admitted into a full pool, no eviction
    ever during prefill."""

    name = "engine"

    def __init__(self, n_blocks, slots):
        self.n_blocks = n_blocks
        self.slots = slots
        self.resident = set()          # (block, expert)
        self.block_res = [0] * n_blocks
        self.seat_order = []
        self.hits = self.copies = self.evictions = 0

    def warm(self, first_token):
        """The server's startup BOS step: a decode step that seats every miss
        while a free slot remains."""
        for b, lst in enumerate(first_token):
            for e in lst:
                if len(self.resident) >= self.slots:
                    return
                self._seat(b, e)

    def _seat(self, b, e):
        self.resident.add((b, e))
        self.block_res[b] += 1
        self.seat_order.append((b, e))

    def play(self, trace):
        base = max(1, self.slots // self.n_blocks)
        extra = self.slots % self.n_blocks
        for entries in trace.passes:
            free = self.slots - len(self.resident)
            admitted = set()
            if free > 0:
                for b, elist in enumerate(entries):
                    left = base + (1 if b < extra else 0) - self.block_res[b]
                    if left <= 0:
                        continue
                    cand = [(e, c) for (e, c) in elist if (b, e) not in self.resident]
                    cand.sort(key=lambda t: -t[1])  # stable: ties keep first-seen order
                    for e, _ in cand:
                        if left <= 0 or free <= 0:
                            break
                        admitted.add((b, e))
                        left -= 1
                        free -= 1
            for b, elist in enumerate(entries):
                for e, _ in elist:
                    code = (b, e)
                    if code in self.resident:
                        self.hits += 1
                    else:
                        self.copies += 1
                        if code in admitted:
                            self._seat(b, e)


class BestSim:
    """Belady's rule with the choice not to seat.  A miss with a free slot
    seats; a miss into a full pool seats only when its next use is strictly
    nearer than the farthest resident's - on a tie (or worse) the new expert
    is skipped, which keeps evictions free of swaps that bring nothing."""

    name = "best"

    def __init__(self, n_blocks, slots, codes):
        self.slots = slots
        self.codes = codes
        t = len(codes)
        nxt = [t] * t
        last = {}
        for i in range(t - 1, -1, -1):
            c = codes[i]
            nxt[i] = last.get(c, t)
            last[c] = i
        self.t = t
        self.nxt = nxt
        self.pool = {}   # code -> its next use at the current position
        self.heap = []   # (-next_use, code); stale entries pop when they surface
        self.hits = self.copies = self.evictions = 0

    def warm(self, first_token):
        first = {}
        for i, c in enumerate(self.codes):
            if c not in first:
                first[c] = i
        for b, lst in enumerate(first_token):
            for e in lst:
                if len(self.pool) >= self.slots:
                    return
                code = (b, e)
                if code not in self.pool:
                    nu = first.get(code, self.t)
                    self.pool[code] = nu
                    heapq.heappush(self.heap, (-nu, code))

    def play(self, trace):
        pool, heap, nxt = self.pool, self.heap, self.nxt
        for i, c in enumerate(self.codes):
            nu = nxt[i]
            if c in pool:
                self.hits += 1
                pool[c] = nu
                heapq.heappush(heap, (-nu, c))
                continue
            self.copies += 1
            if len(pool) < self.slots:
                pool[c] = nu
                heapq.heappush(heap, (-nu, c))
                continue
            while heap:  # drop stale entries until the true farthest surfaces
                neg, cand = heap[0]
                if pool.get(cand) == -neg:
                    break
                heapq.heappop(heap)
            far = -heap[0][0]
            if nu >= far:
                continue
            _, victim = heapq.heappop(heap)
            del pool[victim]
            self.evictions += 1
            pool[c] = nu
            heapq.heappush(heap, (-nu, c))


def policy_rows(trace, slots, warm_pairs):
    """One replay per policy at this slot count; returns row dicts."""
    codes = [BE.encode(b, e) for b, e in trace.lookups]  # bench_eviction's code space
    tuples = trace.lookups                               # the sims' (block, expert) space
    rows = []

    eng = EngineSim(trace.n_blocks, slots)
    if warm_pairs is not None:
        eng.warm(trace.first_token)
    eng.play(trace)
    rows.append(_row(slots, "engine", len(codes), eng.hits, eng.copies, eng.evictions))

    kw = {}
    if warm_pairs is not None:
        # upstream's prefill() reads its list as a ranking whose head lands at
        # the MRU end; reversed(chronological seats) puts the last seat first.
        kw["prefill_pairs"] = list(reversed(warm_pairs))
    for r in BE.run(codes, trace.n_blocks, MAX_EXPERTS, [slots], False,
                    ["lru", "lfu-decay"], **kw):
        rows.append(_row(slots, r["policy"], r["lookups"], r["hits"],
                         r["lookups"] - r["hits"], r["evictions"]))

    best = BestSim(trace.n_blocks, slots, tuples)
    if warm_pairs is not None:
        best.warm(trace.first_token)
    best.play(trace)
    rows.append(_row(slots, "best", len(codes), best.hits, best.copies, best.evictions))
    return rows


def _row(slots, policy, lookups, hits, copies, evictions):
    return {"slots": slots, "policy": policy, "lookups": lookups, "hits": hits,
            "copies": copies, "evictions": evictions,
            "hit_rate": round(hits / lookups, 4) if lookups else None}


def build_report(trace, slots_list, top_n, warm_pairs, warm_count):
    lookups = trace.lookups
    pass_sets = trace.pass_sets
    shared, ofs, per_pass_overlap = 0, 0, []
    for prev, cur in zip(pass_sets, pass_sets[1:]):
        s, o = len(cur & prev), len(cur)
        shared += s
        ofs += o
        per_pass_overlap.append([s, o])
    overlap = {"shared": shared, "of": ofs,
               "share": round(shared / ofs, 4) if ofs else None,
               "per_pass": per_pass_overlap}

    per_block = [Counter() for _ in range(trace.n_blocks)]
    for b, e in lookups:
        per_block[b][e] += 1
    top_n_lookups, per_block_top = 0, []
    for b, cnt in enumerate(per_block):
        ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        take = {e for e, _ in ranked[:top_n]}
        got = sum(cnt[e] for e in take)
        top_n_lookups += got
        per_block_top.append([b, got, sum(cnt.values())])
    top = {"n": top_n, "lookups": top_n_lookups, "of": len(lookups),
           "share": round(top_n_lookups / len(lookups), 4) if lookups else None,
           "per_block": per_block_top}

    units = "tokens" if trace.fmt == "dump" else "records"
    passes = [{units: t, "experts": len(s),
               "per_block": [len(elist) for elist in entries]}
              for t, s, entries in zip(trace.pass_tokens, pass_sets, trace.passes)]

    results = []
    for slots in slots_list:
        if warm_pairs is not None and slots < warm_count:
            raise Refusal(f"--warm-bos: slots {slots} < token 0's {warm_count} warm "
                          f"experts; the engine's decode step would evict, not skip")
        bound = [min(1.0, slots / len(s)) if s else None for s in pass_sets]
        bounds = [b for b in bound if b is not None]
        rows = policy_rows(trace, slots, warm_pairs)
        for r in rows:
            r["room_bound_per_pass"] = [round(b, 4) for b in bound]
            r["room_bound_min"] = round(min(bounds), 4) if bounds else None
            r["room_bound_mean"] = round(sum(bounds) / len(bounds), 4) if bounds else None
        results.extend(rows)
    return {"tool": "cascade3-route-replay",
            "input": {"path": str(trace.path), "format": trace.fmt,
                      "sha256": trace.sha256, "blocks": trace.n_blocks,
                      "blocks_source": trace.blocks_source,
                      "experts_per_block": MAX_EXPERTS, units: trace.tokens,
                      "topk": trace.topk, "passes": len(trace.passes),
                      "chunk": trace.chunk, "warm_bos": warm_pairs is not None,
                      "warm_experts": warm_count},
            "passes": passes, "overlap": overlap, "top_n": top,
            "results": results}


def print_report(rep):
    i = rep["input"]
    units = "tokens" if i["format"] == "dump" else "records"
    print(f"trace: {i['path']} (format={i['format']}, sha256={i['sha256'][:16]}..., "
          f"blocks={i['blocks']} ({i['blocks_source']}), {units}={i[units]}, "
          f"topk={i['topk']}, passes={i['passes']})")
    if i["warm_bos"]:
        print(f"warm-bos: {i['warm_experts']} experts of token 0 seated (not counted below)")
    ov = rep["overlap"]
    if ov["of"]:
        print(f"overlap with the pass before: {ov['shared']} of {ov['of']} experts "
              f"({ov['share'] * 100:.1f}%)")
    else:
        print("overlap with the pass before: n/a (one pass)")
    tn = rep["top_n"]
    print(f"top-{tn['n']} lookups: {tn['lookups']} of {tn['of']} ({(tn['share'] or 0) * 100:.1f}%)")
    for slots in dict.fromkeys(r["slots"] for r in rep["results"]):
        rows = [r for r in rep["results"] if r["slots"] == slots]
        print(f"\nslots = {slots}")
        print(f"  {'policy':<10} {'lookups':>10} {'hits':>10} {'copies':>10} "
              f"{'evictions':>10} {'hit-rate':>9}")
        for r in rows:
            print(f"  {r['policy']:<10} {r['lookups']:>10} {r['hits']:>10} {r['copies']:>10} "
                  f"{r['evictions']:>10} {r['hit_rate']:>9.4f}")
        print(f"  room bound per pass (min(1, slots/experts)): "
              f"{' '.join(f'{x:.4f}' for x in rows[0]['room_bound_per_pass'])} | "
              f"min {rows[0]['room_bound_min']} mean {rows[0]['room_bound_mean']}")


def build_arg_parser():
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=CALIBRATION,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace", help="a routes_prefill.bin parity dump or an upstream "
                                 "--dump-routing records file (auto-detected)")
    p.add_argument("--slots", required=True, action="append",
                   help="expert-pool slot count; repeat the flag or comma-separate "
                        "to replay several pools (no default: it is some card's number)")
    p.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                   help="tokens per pass for a dump (default 512, the engine's "
                        "chunk; records segment themselves)")
    p.add_argument("--warm-bos", action="store_true",
                   help="first seat token 0's experts the way the server's startup "
                        "BOS step does (not counted); calibration needs it")
    p.add_argument("--blocks", type=int, default=None,
                   help="MoE block count for a records trace that lacks the last "
                        "blocks (default: highest layer + 1; a dump's header decides)")
    p.add_argument("--top", type=int, default=DEFAULT_TOP,
                   help="the top-N concentration's N (default 64)")
    p.add_argument("--json", help="also write every printed number to this file")
    return p


def main(argv=None):
    p = build_arg_parser()
    a = p.parse_args(argv)
    if a.chunk < 1:
        p.error("--chunk must be at least 1")
    if a.top < 1:
        p.error("--top must be at least 1")
    if a.blocks is not None and not 1 <= a.blocks <= MAX_BLOCKS:
        p.error(f"--blocks must be 1..{MAX_BLOCKS}")
    slots_list = []
    for s in a.slots:
        for part in s.split(","):
            part = part.strip()
            if not part.isdigit() or int(part) < 1:
                p.error(f"--slots: bad slot count '{part}'")
            slots_list.append(int(part))
    try:
        with open(a.trace, "rb") as f:
            head = f.read(8)
    except OSError as e:
        print(f"{a.trace}: {e.strerror or e}", file=sys.stderr)
        return 1
    try:
        if head == CBC.MAGIC:
            trace = read_dump_trace(a.trace, a.chunk, a.blocks)
        else:
            trace = read_records_trace(a.trace, a.blocks)
        warm_pairs, warm_count = None, 0
        if a.warm_bos:
            warm_pairs = [(b, e) for b, lst in enumerate(trace.first_token) for e in lst]
            warm_count = len(set(warm_pairs))
        rep = build_report(trace, slots_list, a.top, warm_pairs, warm_count)
    except Refusal as e:
        print(str(e), file=sys.stderr)
        return 1
    print_report(rep)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
