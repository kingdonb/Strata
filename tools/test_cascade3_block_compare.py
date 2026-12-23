#!/usr/bin/env python3
"""tools/test_cascade3_block_compare.py - the block-compare tool's arithmetic, pinned.

Synthetic C3PARDMP dumps (the 32-byte header the engine writes; the writer itself is
memcpy-only C++, so this test is where the compare side's behavior is actually held):
identical files compare bitwise-clean, a single-element delta lands the right
first-position / first-point report, the threshold picks the right block, and the
refusals (dims mismatch, truncation) exit 1.
"""

import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
TOOL = TOOLS / "cascade3_block_compare.py"

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover - CI installs numpy
    HAVE_NUMPY = False

need_numpy = unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")


def run_tool(*argv):
    return subprocess.run([sys.executable, str(TOOL), *argv], capture_output=True, text=True)


def write_dump(path, kind, dims, payload):
    """A synthetic C3PARDMP dump: 32-byte header (magic, kind, 3 int32 dims), then payload."""
    hdr = bytearray(32)
    hdr[0:8] = b"C3PARDMP"
    hdr[8:8 + len(kind)] = kind.encode("ascii")
    struct.pack_into("<3i", hdr, 16, *dims)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(payload)


def rows_payload(rows, vocab, seed=7):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((rows, vocab)) * 0.5).astype("<f4").tobytes()


def blocks_payload(points, rows, d_model, seed=11):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((points, rows, d_model)) * 0.5).astype("<f4").tobytes()


def routes_payload(blocks_n, rows, topk, seed=13):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 100, (blocks_n, rows, topk)).astype("<i4").tobytes()


def patch_payload(payload, dtype, index, value):
    """Returns the payload with one element (flat index) replaced - a minimal delta."""
    arr = np.frombuffer(payload, dtype=dtype).copy()
    arr[index] = value
    return arr.tobytes()


@need_numpy
class TestRows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.payload = rows_payload(5, 16)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "rows", (5, 16, 0), self.payload)
        write_dump(b, "rows", (5, 16, 0), self.payload)
        r = run_tool("rows", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("identical: yes (bitwise)", r.stdout)

    def test_first_differing_position(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "rows", (5, 16, 0), self.payload)
        patched = patch_payload(self.payload, "<f4", 2 * 16 + 3, 1.25)
        write_dump(b, "rows", (5, 16, 0), patched)
        r = run_tool("rows", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("first differing position: 2", r.stdout)
        self.assertIn("identical: no", r.stdout)


@need_numpy
class TestBlocks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.payload = blocks_payload(53, 4, 8)

    def tearDown(self):
        self.tmp.cleanup()

    def write_pair(self, b_payload):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "blocks", (53, 4, 8), self.payload)
        write_dump(b, "blocks", (53, 4, 8), b_payload)
        return a, b

    def test_identical_all_points(self):
        a, b = self.write_pair(self.payload)
        r = run_tool("blocks", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("identical: yes (bitwise, all points)", r.stdout)
        self.assertIn("| 0 |", r.stdout)  # the per-point table printed

    def test_first_differing_point_and_block(self):
        # One element inside point 10 (block 9) changes: the bisect names it.
        patched = patch_payload(self.payload, "<f4", 10 * 4 * 8 + 2, 3.5)
        a, b = self.write_pair(patched)
        r = run_tool("blocks", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("first differing point 10 (block 9)", r.stdout)

    def test_threshold_picks_first_block_past_it(self):
        # A 1e-4 delta at point 2 (under the 1e-3 default), a 1e-2 delta at point 7 (past
        # it): the deltas add to the original values, so the element's own magnitude
        # cannot masquerade as the delta.
        arr = np.frombuffer(self.payload, dtype="<f4").copy()
        arr[2 * 4 * 8] += np.float32(1e-4)
        arr[7 * 4 * 8] += np.float32(1e-2)
        a, b = self.write_pair(arr.tobytes())
        r = run_tool("blocks", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("first differing point 2 (block 1)", r.stdout)
        self.assertIn("first point past 0.001: 7 (block 6)", r.stdout)


@need_numpy
class TestRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.payload = routes_payload(23, 4, 6)

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "routes", (23, 4, 6), self.payload)
        write_dump(b, "routes", (23, 4, 6), self.payload)
        r = run_tool("routes", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("routing ids identical in every MoE block", r.stdout)

    def test_first_differing_moe_block(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "routes", (23, 4, 6), self.payload)
        patched = patch_payload(self.payload, "<i4", 5 * 4 * 6 + 1, 99)
        write_dump(b, "routes", (23, 4, 6), patched)
        r = run_tool("routes", str(a), str(b))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("first MoE block with differing ids: 5 (1 of 24 slots differ)", r.stdout)


@need_numpy
class TestRefusals(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dims_mismatch_refused(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "rows", (5, 16, 0), rows_payload(5, 16))
        write_dump(b, "rows", (6, 16, 0), rows_payload(6, 16))
        r = run_tool("rows", str(a), str(b))
        self.assertEqual(r.returncode, 1)
        self.assertIn("dims mismatch", r.stderr)

    def test_truncated_refused(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "rows", (5, 16, 0), rows_payload(5, 16))
        write_dump(b, "rows", (5, 16, 0), rows_payload(5, 16)[:64])
        r = run_tool("rows", str(a), str(b))
        self.assertEqual(r.returncode, 1)
        self.assertIn("truncated", r.stderr)

    def test_wrong_kind_refused(self):
        a, b = self.dir / "a.bin", self.dir / "b.bin"
        write_dump(a, "rows", (5, 16, 0), rows_payload(5, 16))
        write_dump(b, "blocks", (5, 16, 1), rows_payload(5, 16))
        r = run_tool("rows", str(a), str(b))
        self.assertEqual(r.returncode, 1)
        self.assertIn("want 'rows'", r.stderr)


if __name__ == "__main__":
    unittest.main()
