#!/usr/bin/env python3
"""tools/test_cascade3_route_replay.py - the route-replay tool's arithmetic, pinned.

Hand-worked traces (the ticket's "must fail without the change" list): the
micro trace pins lru 3/7/4 and best 5/5/0 at 3 slots and 5 copies at 8; the
engine-rule trace pins 14 lookups / 3 hits / 11 copies / 0 evictions cold,
7 hits / 7 copies with --warm-bos, and the seated sets {0,1,2} + {5,6}; the
same numbers arrive from both input formats; cut-off and out-of-range files
are refused with one line; --slots has no default; and a real-size synthetic
trace (23 blocks x 128 experts, top 6, 4,608 tokens, seed 42) replays in
under a minute.
"""

import json
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
TOOL = TOOLS / "cascade3_route_replay.py"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / "terminal" / "tools"))

import bench_eviction as BE  # noqa: E402
import cascade3_route_replay as CRR  # noqa: E402


def run_tool(*argv):
    return subprocess.run([sys.executable, str(TOOL), *argv], capture_output=True, text=True)


def write_dump(path, dims, ints):
    """A synthetic C3PARDMP routes dump: 32-byte header, then int32 ids."""
    hdr = bytearray(32)
    hdr[0:8] = b"C3PARDMP"
    hdr[8:14] = b"routes"
    struct.pack_into("<3i", hdr, 16, *dims)
    with open(path, "wb") as f:
        f.write(bytes(hdr))
        f.write(struct.pack("<%di" % len(ints), *ints))


def write_records(path, records):
    """Upstream --dump-routing records: <ii layer, k> + k ids + k weights."""
    with open(path, "wb") as f:
        for layer, ids in records:
            f.write(struct.pack("<ii", layer, len(ids)))
            f.write(struct.pack("<%di" % len(ids), *ids))
            f.write(struct.pack("<%df" % len(ids), *([0.0] * len(ids))))


MICRO_TOKENS = [(0, 1), (0, 2), (0, 1), (3, 4), (0, 1)]  # five 1-token passes
ENG_B0 = [(0, 1), (0, 2), (0, 3), (1, 4), (0, 1), (3, 4), (3, 4), (3, 4)]
ENG_B1 = [(5, 6), (5, 6), (5, 7), (5, 6), (5, 7), (5, 7), (5, 7), (5, 7)]
ENG_RECORDS = ([(0, list(p)) for p in ENG_B0[:4]] + [(1, list(p)) for p in ENG_B1[:4]]
               + [(0, list(p)) for p in ENG_B0[4:]] + [(1, list(p)) for p in ENG_B1[4:]])


class Cascade3RouteReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()  # the sandbox's own scratch is .scratch/
        d = Path(cls.tmp.name)
        cls.dir = d
        cls.micro = d / "micro.bin"
        write_dump(cls.micro, (1, 5, 2), [e for t in MICRO_TOKENS for e in t])
        cls.eng_dump = d / "eng.bin"
        write_dump(cls.eng_dump, (2, 8, 2),
                   [e for pair in ENG_B0 for e in pair] + [e for pair in ENG_B1 for e in pair])
        cls.eng_rec = d / "eng.rec"
        write_records(cls.eng_rec, ENG_RECORDS)
        for name, src, cut in (("eng-cut.bin", cls.eng_dump, 6),
                               ("eng-cut.rec", cls.eng_rec, 20)):
            data = src.read_bytes()
            (d / name).write_bytes(data[:len(data) - cut])
        cls.out = d / "out.json"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def replay(self, *argv):
        """A clean run whose JSON report is returned."""
        r = run_tool(*argv, "--json", str(self.out))
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(self.out.read_text())

    def by_policy(self, rep):
        return {(r["slots"], r["policy"]): r for r in rep["results"]}

    @staticmethod
    def counts(row):
        return (row["lookups"], row["hits"], row["copies"], row["evictions"])

    def test_micro_pinned(self):
        rep = self.replay(str(self.micro), "--chunk", "1", "--slots", "3", "--slots", "8",
                          "--top", "2")
        by = self.by_policy(rep)
        self.assertEqual(self.counts(by[(3, "lru")]), (10, 3, 7, 4))
        self.assertEqual(self.counts(by[(3, "best")]), (10, 5, 5, 0))
        for pol in ("engine", "lru", "lfu-decay", "best"):
            self.assertEqual(self.counts(by[(8, pol)]), (10, 5, 5, 0), pol)
        self.assertEqual((rep["overlap"]["shared"], rep["overlap"]["of"]), (2, 8))
        self.assertEqual((rep["top_n"]["n"], rep["top_n"]["lookups"], rep["top_n"]["of"]),
                         (2, 7, 10))

    def test_engine_rule_pinned(self):
        rep = self.replay(str(self.eng_dump), "--chunk", "4", "--slots", "5")
        self.assertEqual(self.counts(self.by_policy(rep)[(5, "engine")]), (14, 3, 11, 0))
        trace = CRR.read_dump_trace(str(self.eng_dump), 4, None)
        sim = CRR.EngineSim(trace.n_blocks, 5)
        sim.play(trace)
        self.assertEqual(sim.resident, {(0, 0), (0, 1), (0, 2), (1, 5), (1, 6)})

    def test_engine_seats_the_most_used_not_the_first_seen(self):
        """One block, 2 slots, two passes of 4 tokens.  Pass 1 routes 0 and 1 once, 2 three times and 3
        three times: the pool must take 2 and 3.  A tool that lost the counts would seat 0 and 1, and
        pass 2 (2 and 3 only) would then have 0 hits instead of 2."""
        ids = [0, 1, 2, 3, 2, 3, 2, 3] + [2, 3] * 4
        dump, recs = self.dir / "hot.bin", self.dir / "hot.rec"
        write_dump(dump, (1, 8, 2), ids)
        trace = CRR.read_dump_trace(str(dump), 4, None)
        self.assertEqual(trace.passes[0][0], [(0, 1), (1, 1), (2, 3), (3, 3)])
        sim = CRR.EngineSim(1, 2)
        sim.play(trace)
        self.assertEqual(sim.resident, {(0, 2), (0, 3)})
        self.assertEqual((sim.hits, sim.copies, sim.evictions), (2, 4, 0))
        # the same counts from records: a second block marks where the first pass ends
        write_records(recs, [(0, ids[i:i + 2]) for i in range(0, 8, 2)] + [(1, [5, 6])]
                      + [(0, ids[i:i + 2]) for i in range(8, 16, 2)])
        self.assertEqual(CRR.read_records_trace(str(recs), None).passes[0][0], trace.passes[0][0])

    def test_engine_rule_warm(self):
        rep = self.replay(str(self.eng_dump), "--chunk", "4", "--slots", "5", "--warm-bos")
        by = self.by_policy(rep)
        self.assertEqual(self.counts(by[(5, "engine")]), (14, 7, 7, 0))
        self.assertEqual(rep["input"]["warm_experts"], 4)
        r = run_tool(str(self.eng_dump), "--chunk", "4", "--slots", "3", "--warm-bos")
        self.assertEqual(r.returncode, 1)
        self.assertIn("warm", r.stderr)
        self.assertEqual(len(r.stderr.strip().splitlines()), 1)

    def test_formats_agree(self):
        """The engine-rule trace gives the same numbers from both input formats.
        The pass lists are compared on their segmentation (experts, per_block):
        a dump's per-pass "tokens" are prompt tokens and a records file's are
        records (one (token, block) pair each), so those two fields differ by
        design."""
        dump = self.replay(str(self.eng_dump), "--chunk", "4", "--slots", "5", "--warm-bos")
        recs = self.replay(str(self.eng_rec), "--slots", "5", "--warm-bos")
        for key in ("results", "overlap", "top_n"):
            self.assertEqual(dump[key], recs[key], key)
        self.assertEqual(len(dump["passes"]), len(recs["passes"]))
        for pd, pr in zip(dump["passes"], recs["passes"]):
            self.assertEqual((pd["experts"], pd["per_block"]),
                             (pr["experts"], pr["per_block"]))

    def test_refusals_are_one_line(self):
        for path in (self.dir / "eng-cut.bin", self.dir / "eng-cut.rec",
                     self.dir / "missing.bin"):
            r = run_tool(str(path), "--slots", "5")
            self.assertEqual(r.returncode, 1, path)
            self.assertNotIn("Traceback", r.stderr, path)
            self.assertEqual(len(r.stderr.strip().splitlines()), 1, path)
        oversized = self.dir / "oversized.bin"
        oversized.write_bytes(self.eng_dump.read_bytes() + b"\x00\x00\x00\x00")
        r = run_tool(str(oversized), "--slots", "5")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(len(r.stderr.strip().splitlines()), 1)

    def test_blocks_flag_and_range_refusals(self):
        rep = self.replay(str(self.eng_rec), "--slots", "5", "--blocks", "23")
        self.assertEqual(rep["input"]["blocks"], 23)
        self.assertEqual(rep["input"]["blocks_source"], "--blocks")
        self.assertEqual(self.counts(self.by_policy(rep)[(5, "engine")])[0], 14)
        r = run_tool(str(self.eng_rec), "--slots", "5", "--blocks", "1")
        self.assertEqual(r.returncode, 1)  # the trace has layer 1
        r = run_tool(str(self.eng_dump), "--chunk", "4", "--slots", "5", "--blocks", "3")
        self.assertEqual(r.returncode, 1)  # the dump header says 2
        bad_layer = self.dir / "bad-layer.rec"
        write_records(bad_layer, [(0, [0]), (23, [0])])
        r = run_tool(str(bad_layer), "--slots", "5")
        self.assertEqual(r.returncode, 1)
        bad_expert = self.dir / "bad-expert.rec"
        write_records(bad_expert, [(0, [0]), (1, [128])])
        r = run_tool(str(bad_expert), "--slots", "5")
        self.assertEqual(r.returncode, 1)

    def test_slots_required(self):
        r = run_tool(str(self.eng_dump))
        self.assertEqual(r.returncode, 2)

    def test_lru_warm_matches_a_hand_loop(self):
        """--warm-bos for lru goes through upstream's prefill_pairs; it must
        equal a plain loop that looks the warm experts up first and zeroes the
        counters (the seats' recency is what matters, not how they arrived)."""
        trace = CRR.read_dump_trace(str(self.eng_dump), 4, None)
        warm = [(b, e) for b, lst in enumerate(trace.first_token) for e in lst]
        codes = [BE.encode(b, e) for b, e in trace.lookups]
        sim = BE.Lru(trace.n_blocks, CRR.MAX_EXPERTS, 5, False)
        for i, (b, e) in enumerate(warm):
            sim.lookup(BE.encode(b, e), i)
        sim.hits = sim.evictions = 0
        for i, c in enumerate(codes):
            sim.lookup(c, i)
        hand = (sim.hits, len(codes) - sim.hits, sim.evictions)
        row = BE.run(codes, trace.n_blocks, CRR.MAX_EXPERTS, [5], False, ["lru"],
                     prefill_pairs=list(reversed(warm)))[0]
        via_flag = (row["hits"], row["lookups"] - row["hits"], row["evictions"])
        self.assertEqual(hand, via_flag)
        self.assertEqual(via_flag, (2, 12, 11))

    def test_real_size_under_a_minute(self):
        """23 blocks, 128 experts, top 6, 4,608 tokens, seed 42: the replay of
        both pool sizes under all four policies finishes in under 60 s."""
        n_blocks, tokens, topk = CRR.MAX_BLOCKS, 4608, 6
        rng = random.Random(42)
        ints = [rng.randrange(CRR.MAX_EXPERTS) for _ in range(n_blocks * tokens * topk)]
        big = self.dir / "big.bin"
        write_dump(big, (n_blocks, tokens, topk), ints)
        start = time.monotonic()
        rep = self.replay(str(big), "--slots", "1784,2592")
        elapsed = time.monotonic() - start
        print(f"\nreal-size replay: {elapsed:.2f} s")  # the PR reports this number
        self.assertLess(elapsed, 60.0)
        self.assertEqual(rep["input"]["blocks"], n_blocks)
        self.assertEqual(rep["input"]["topk"], topk)
        self.assertEqual(rep["input"]["passes"], 9)
        self.assertEqual(rep["top_n"]["of"], rep["results"][0]["lookups"])
        self.assertEqual(len(CRR.read_dump_trace(str(big), 512, None).lookups),
                         rep["results"][0]["lookups"])
        for row in rep["results"]:
            self.assertEqual(row["lookups"], row["hits"] + row["copies"], row["policy"])
            self.assertLessEqual(row["evictions"], row["copies"], row["policy"])
            if row["policy"] == "engine":
                self.assertEqual(row["evictions"], 0)


if __name__ == "__main__":
    unittest.main()
