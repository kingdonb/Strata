#!/usr/bin/env python3
"""tools/cascade3_block_compare.py - compare two Cascade-3 path-parity dump files.

Takes the raw float32/int32 binaries `strata-cascade3 --path-parity --parity-dump-dir`
writes (a 32-byte header: magic "C3PARDMP", a kind tag, three little-endian int32 dims;
then the payload) and answers the 001113 ticket's comparison questions:

  rows A B             two rows_* dumps (one logits row per position): the first position
                       whose rows differ at all, that position's max abs, the overall max
                       abs, and the mean over positions of each position's max abs (not the
                       mean_abs --path-parity prints, which is over every logit) - the
                       run-to-run identity check (A.1/A.2).
  blocks A B           two blocks_* dumps (53 points x rows x d_model; point 0 is the
                       trunk's input row, point 1 + b is the residual stream after block
                       b): the per-point max/mean table, the first point that differs at
                       all, the first point past a threshold, and the largest-mean point
                       - the block bisect (A.3) and the prefill-vs-decode table (B).
  routes A B           two routes_* dumps (23 MoE blocks x rows x top_k int ids): the
                       first MoE block whose routing ids differ, or their equality.

"identical" means every value compares equal: +0.0 equals -0.0, and a NaN counts as a
difference even against itself. The sha256 lines are the byte check.

All math runs in float64 on rows widened from float32 at read time; everything is
in-memory (the dumps these experiments make are tens of MB).

Exit codes: 0 a clean compare (a difference is a finding, not an error); 1 a refusal
(wrong magic/kind, mismatched dims, truncated or unreadable file) with the reason on
stderr; 2 usage error.
"""

import argparse
import hashlib
import struct
import sys

import numpy as np

MAGIC = b"C3PARDMP"
HEADER = 32
KINDS = {"rows": ("<", 4, np.float32), "blocks": ("<", 4, np.float32), "routes": ("", 4, np.int32)}


def read_dump(path):
    """Returns (kind, dims[3], np.ndarray) or raises ValueError with a one-line reason."""
    with open(path, "rb") as f:
        hdr = f.read(HEADER)
        if len(hdr) != HEADER or hdr[0:8] != MAGIC:
            raise ValueError(f"{path}: not a C3PARDMP dump (magic mismatch)")
        kind = hdr[8:16].split(b"\x00", 1)[0].decode("ascii", "replace")
        if kind not in KINDS:
            raise ValueError(f"{path}: unknown dump kind '{kind}'")
        dims = struct.unpack("<3i", hdr[16:28])
        if any(d < 0 for d in dims):
            raise ValueError(f"{path}: negative dim in {dims}")
        count = dims[0] * dims[1] * max(dims[2], 1)
        payload = f.read()
        need = count * 4
        if len(payload) < need:
            raise ValueError(f"{path}: truncated ({len(payload)} payload bytes, want {need})")
        if len(payload) > need:
            raise ValueError(f"{path}: oversized ({len(payload)} payload bytes, want {need})")
        dtype = np.dtype(np.float32 if kind != "routes" else np.int32)
        arr = np.frombuffer(payload[:need], dtype=dtype).reshape(dims[0], dims[1], max(dims[2], 1))
        return kind, dims, arr


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pair(a_path, b_path, want_kind):
    ka, da, arr_a = read_dump(a_path)
    kb, db, arr_b = read_dump(b_path)
    if ka != want_kind or kb != want_kind:
        raise ValueError(f"{a_path} is '{ka}', {b_path} is '{kb}'; want '{want_kind}'")
    if da != db:
        raise ValueError(f"dims mismatch: {a_path} {da} vs {b_path} {db}")
    return arr_a.astype(np.float64), arr_b.astype(np.float64), da


def cmd_rows(a_path, b_path):
    a, b, dims = check_pair(a_path, b_path, "rows")
    print(f"rows: {dims[0]} positions x {dims[1]} vocab")
    print(f"  sha256 {a_path}: {sha256_file(a_path)}")
    print(f"  sha256 {b_path}: {sha256_file(b_path)}")
    if np.array_equal(a, b):
        print("  identical: yes (every value equal)")
        return
    print("  identical: no")
    flat_a, flat_b = a.reshape(dims[0], -1), b.reshape(dims[0], -1)
    row_diff = np.any(flat_a != flat_b, axis=1)
    first = int(np.argmax(row_diff))
    per_pos = np.abs(flat_a - flat_b).max(axis=1)
    print(f"  first differing position: {first} (its max abs {per_pos[first]:.6g})")
    print(f"  overall max abs {per_pos.max():.6g}, mean of per-position max abs {per_pos.mean():.6g}")


def cmd_blocks(a_path, b_path, threshold):
    a, b, dims = check_pair(a_path, b_path, "blocks")
    points, rows, d_model = dims
    print(f"blocks: {points} points x {rows} rows x {d_model} d_model")
    print(f"  sha256 {a_path}: {sha256_file(a_path)}")
    print(f"  sha256 {b_path}: {sha256_file(b_path)}")
    print("  point | max abs | mean abs   (point 0 = the input row; point 1+b = after block b)")
    maxes = np.zeros(points)
    means = np.zeros(points)
    for p in range(points):
        d = np.abs(a[p] - b[p])
        d[a[p] == b[p]] = 0.0  # inf - inf is NaN, but the values are equal
        maxes[p] = d.max()
        means[p] = d.mean()
        print(f"  {p:5d} | {maxes[p]:.6g} | {means[p]:.6g}")
    diff_points = np.nonzero(~(maxes == 0.0))[0]  # a NaN max is a difference too
    if diff_points.size == 0:
        print("  identical: yes (every value equal, all points)")
        return
    print(f"  identical: no; first differing point {int(diff_points[0])}"
          f" (block {diff_points[0] - 1})")
    past = np.nonzero(~(maxes <= threshold))[0]
    print(f"  first point past {threshold:g}: "
          + ("none" if past.size == 0 else f"{int(past[0])} (block {past[0] - 1})"))
    worst = int(np.argmax(means))
    print(f"  largest-mean point {worst} (block {worst - 1}), mean {means[worst]:.6g}")


def cmd_routes(a_path, b_path):
    a, b, dims = check_pair(a_path, b_path, "routes")
    blocks_n, rows, topk = dims
    print(f"routes: {blocks_n} MoE blocks x {rows} rows x {topk} ids")
    neq = a != b
    per_block = neq.reshape(blocks_n, -1).any(axis=1)
    if not per_block.any():
        print("  routing ids identical in every MoE block")
        return
    first = int(np.argmax(per_block))
    slots = int(neq[first].sum())
    print(f"  first MoE block with differing ids: {first} ({slots} of {rows * topk} slots differ)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows", help="compare two rows_* dumps")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("blocks", help="compare two blocks_* dumps (the per-point table)")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--threshold", type=float, default=1e-3,
                   help="the first-past threshold (default 1e-3)")
    p = sub.add_parser("routes", help="compare two routes_* dumps")
    p.add_argument("a")
    p.add_argument("b")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "rows":
            cmd_rows(args.a, args.b)
        elif args.cmd == "blocks":
            cmd_blocks(args.a, args.b, args.threshold)
        else:
            cmd_routes(args.a, args.b)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
