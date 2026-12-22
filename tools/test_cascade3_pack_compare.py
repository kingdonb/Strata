"""tools/cascade3_pack_compare.py as pytest cases (subprocess, like test_cascade3_reference.py).

No GPU, no model, no network, no tokenizer: the dump files are built here in
pure Python (struct + hashlib) to the format the merged header
(engine/src/cascade3/c3_logits_dump.hpp) defines, with offset 80 written as 0 -
reserved since slice 1 dropped the timestamp.  Skips cleanly without numpy.
"""
import json
import math
import re
import struct
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
TOOL = TOOLS / "cascade3_pack_compare.py"
PROMPTS = TOOLS / "cascade3_prompts"
PROMPT_NAMES = ["prose-01", "prose-02", "code-01", "code-02", "json-01", "json-02"]

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover - CI installs numpy
    HAVE_NUMPY = False

need_numpy = unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")


def run_tool(*argv):
    import subprocess
    return subprocess.run(
        [sys.executable, str(TOOL), *argv], capture_output=True, text=True
    )


def write_dump(path, rows, vocab, token_sha=bytes(32), backend=b"cpu",
               engine=b"0.0.0-test", provenance=b"source=test;tokens=test.ids"):
    """A synthetic .c3logits: the 256-byte little-endian header, then FP16 rows."""
    buf = bytearray(256)
    buf[0:4] = b"C3LD"
    struct.pack_into("<HH", buf, 4, 1, 256)          # version, header size
    struct.pack_into("<II", buf, 8, vocab, 1)        # vocab, dtype (1 = FP16 LE)
    struct.pack_into("<QQ", buf, 16, len(rows), vocab * 2)  # rows, row bytes
    buf[32:64] = token_sha[:32]
    buf[64:72] = backend[:8].ljust(8, b"\x00")
    buf[72:80] = engine[:8].ljust(8, b"\x00")
    buf[96:96 + min(len(provenance), 160)] = provenance[:160]
    with open(path, "wb") as f:
        f.write(buf)
        np.asarray(rows, dtype="<f2").tofile(f)
    return path


def kl_vocab2(c):
    """KL of p = softmax([0,0]) vs q = softmax([0,c]), in closed form:
    ln cosh(c/2) - derived once in the ticket, not computed by the tool."""
    return math.log(math.cosh(c / 2))


@need_numpy
class CompareMath(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.sha = bytes(range(32))
        self.sha2 = bytes(range(32, 64))

    def known_kl_case(self):
        """vocab 2: base rows [0,0],[0,0]; cand rows [0,0],[0,2].  KLs = 0, ln cosh(1)."""
        base = write_dump(self.d / "base.c3logits", [[0, 0], [0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 0], [0, 2]], 2, self.sha)
        return base, cand

    def test_known_kl_matches_closed_form(self):
        base, cand = self.known_kl_case()
        out = run_tool(str(base), str(cand), "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        r = json.loads(out.stdout)
        k1 = kl_vocab2(2)
        self.assertAlmostEqual(r["mean_kl"], k1 / 2, places=5)
        self.assertAlmostEqual(r["max_kl"], k1, places=5)
        self.assertEqual(r["max_kl_position"], 1)
        self.assertAlmostEqual(r["worst"][0]["kl"], k1, places=5)

    def test_multi_row_mean_p99_max_and_worst_order(self):
        """7 rows, KLs [0, k1, k2, k3, k1, 0, k2]; every expectation hand-derived."""
        cs = [0, 2, 4, 6, 2, 0, 4]
        base = write_dump(self.d / "base.c3logits", [[0, 0]] * 7, 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, c] for c in cs], 2, self.sha)
        out = run_tool(str(base), str(cand), "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        r = json.loads(out.stdout)
        k1, k2, k3 = kl_vocab2(2), kl_vocab2(4), kl_vocab2(6)
        kls = [0, k1, k2, k3, k1, 0, k2]
        self.assertAlmostEqual(r["mean_kl"], sum(kls) / 7, places=5)
        # p99 of 7 values, linear interpolation: index 0.99*6 = 5.94 into the sorted list
        s = sorted(kls)
        self.assertAlmostEqual(r["p99_kl"], s[5] + 0.94 * (s[6] - s[5]), places=5)
        self.assertAlmostEqual(r["max_kl"], k3, places=5)
        self.assertEqual(r["max_kl_position"], 3)
        self.assertEqual([w["position"] for w in r["worst"]], [3, 2, 6, 1, 4])
        # only the two c=0 rows agree (base top-1 0 vs cand top-1 1 everywhere else)
        self.assertAlmostEqual(r["top1_agreement_pct"], 100.0 * 2 / 7, places=9)
        self.assertEqual([w["cand_top1"] for w in r["worst"]], [1, 1, 1, 1, 1])

    def test_identical_dumps_kl0_and_100pct_top1(self):
        base, cand = self.known_kl_case()
        out = run_tool(str(base), str(base), "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        r = json.loads(out.stdout)
        self.assertEqual(r["mean_kl"], 0.0)
        self.assertEqual(r["max_kl"], 0.0)
        self.assertEqual(r["top1_agreement_pct"], 100.0)

    def test_argmax_tie_takes_the_lower_id(self):
        """base [2,0,0] vs cand [2,2,0]: cand's top-1 is the tie's lower id (0)."""
        base = write_dump(self.d / "base.c3logits", [[2, 0, 0]], 3, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[2, 2, 0]], 3, self.sha)
        out = run_tool(str(base), str(cand), "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        r = json.loads(out.stdout)
        self.assertEqual(r["worst"][0]["base_top1"], 0)
        self.assertEqual(r["worst"][0]["cand_top1"], 0)  # the tie went to the lower id
        self.assertEqual(r["top1_agreement_pct"], 100.0)

    def test_table_and_json_agree(self):
        base, cand = self.known_kl_case()
        table = run_tool(str(base), str(cand))
        self.assertEqual(table.returncode, 0, table.stderr)
        js = json.loads(run_tool(str(base), str(cand), "--json").stdout)
        self.assertEqual(int(re.search(r"positions compared\s+(\d+)", table.stdout).group(1)),
                         js["positions"])
        for label, key in (("mean KL", "mean_kl"), ("p99 KL", "p99_kl"), ("max KL", "max_kl")):
            got = float(re.search(label + r"\s+([-\d.eE+]+)", table.stdout).group(1))
            self.assertAlmostEqual(got, js[key], delta=5e-7, msg=label)
        self.assertEqual(
            int(re.search(r"max KL\s+\S+\s+\(position (\d+)\)", table.stdout).group(1)),
            js["max_kl_position"])
        got_agree = float(re.search(r"top-1 agreement\s+([\d.]+)%", table.stdout).group(1))
        self.assertAlmostEqual(got_agree, js["top1_agreement_pct"], delta=0.05)

    def test_json_carries_both_headers_metadata(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0], [0, 0]], 2, self.sha,
                          engine=b"engtest1")
        cand = write_dump(self.d / "cand.c3logits", [[0, 0], [0, 2]], 2, self.sha,
                          engine=b"engtest1")
        r = json.loads(run_tool(str(base), str(cand), "--json").stdout)
        for side, path in (("base", base), ("cand", cand)):
            h = r[side]
            self.assertEqual(h["file"], str(path))
            self.assertEqual(h["backend"], "cpu")
            self.assertEqual(h["engine"], "engtest1")
            self.assertEqual(h["vocab"], 2)
            self.assertEqual(h["rows"], 2)
            self.assertEqual(h["tokens_sha256"], self.sha.hex())
            self.assertEqual(h["provenance"], "source=test;tokens=test.ids")


@need_numpy
class Refusals(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.sha = bytes(range(32))

    def test_wrong_magic(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        with open(base, "r+b") as f:
            f.write(b"XXXX")
        out = run_tool(str(base), str(base))
        self.assertEqual(out.returncode, 1)
        self.assertIn("magic is not C3LD", out.stderr)

    def test_wrong_version(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        with open(base, "r+b") as f:
            f.seek(4)
            f.write(struct.pack("<H", 2))
        out = run_tool(str(base), str(base))
        self.assertEqual(out.returncode, 1)
        self.assertIn("version 2", out.stderr)

    def test_wrong_dtype(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        with open(base, "r+b") as f:
            f.seek(12)
            f.write(struct.pack("<I", 2))
        cand = write_dump(self.d / "cand.c3logits", [[0, 1]], 2, self.sha)
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("dtype code 2", out.stderr)

    def test_different_vocab(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 1, 2]], 3, self.sha)
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("different vocab", out.stderr)

    def test_different_row_count(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 1], [1, 0]], 2, self.sha)
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("different row counts", out.stderr)

    def test_different_token_sha(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 1]], 2, bytes([1] + [0] * 31))
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("different token files", out.stderr)

    def test_different_backend(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha, b"cpu")
        cand = write_dump(self.d / "cand.c3logits", [[0, 1]], 2, self.sha, b"cuda")
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("different backends", out.stderr)

    def test_truncated_file(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 1]], 2, self.sha)
        data = cand.read_bytes()
        cand.write_bytes(data[:-2])
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("truncated", out.stderr)

    def test_trailing_bytes(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 1]], 2, self.sha)
        with open(cand, "ab") as f:
            f.write(b"\x00")
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("promises", out.stderr)

    def test_non_finite_row(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, np.float16(np.nan)]], 2, self.sha)
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 1)
        self.assertIn("not finite", out.stderr)

    def test_missing_file_exit_2(self):
        out = run_tool(str(self.d / "nope.c3logits"), str(self.d / "nope.c3logits"))
        self.assertEqual(out.returncode, 2)
        self.assertTrue(out.stderr.strip())

    def test_clean_compare_exits_0_even_with_big_kl(self):
        base = write_dump(self.d / "base.c3logits", [[0, 0]], 2, self.sha)
        cand = write_dump(self.d / "cand.c3logits", [[0, 6]], 2, self.sha)
        out = run_tool(str(base), str(cand))
        self.assertEqual(out.returncode, 0, out.stderr)


class CommittedPrompts(unittest.TestCase):
    """The prompt data files, as committed: long ids + short ids + the texts."""

    def test_pairs_are_well_formed(self):
        for name in PROMPT_NAMES:
            with self.subTest(name=name):
                ids = [int(t) for t in (PROMPTS / f"{name}.ids").read_text().split()]
                self.assertTrue(250 <= len(ids) <= 350, f"{name}: {len(ids)} ids")
                self.assertEqual(ids[0], 1, f"{name}: BOS 1 first")
                for i in ids:
                    self.assertTrue(0 <= i < 131072, f"{name}: id {i} out of range")
                self.assertTrue((PROMPTS / f"{name}.txt").is_file(), f"{name}: no .txt")

    def test_short_files_are_the_first_64_ids(self):
        for name in PROMPT_NAMES:
            with self.subTest(name=name):
                ids = [int(t) for t in (PROMPTS / f"{name}.ids").read_text().split()]
                short = [int(t) for t in (PROMPTS / f"{name}-short.ids").read_text().split()]
                self.assertEqual(short, ids[:64])


if __name__ == "__main__":
    unittest.main()
