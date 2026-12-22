#!/usr/bin/env python3
"""tools/cascade3_pack_compare.py - compare two Cascade-3 logits dumps (.c3logits).

Takes two dumps made by `strata-cascade3 --logits-dump` from the same token file
(the header carries the token file's sha256) and reports how far one pack's
logits moved from the other's: per-position KL divergence (baseline ->
candidate, nats), its mean / 99th percentile / max, top-1 agreement, and the
worst positions.  All math runs in float64 on rows widened from FP16 at read
time; rows stream one at a time, so memory stays flat however long the prompt
was (2,000 x 131,072 is about half a GiB on disk and one row of RAM).

Exit codes: 0 a clean compare (whatever the KL says - a big KL is a finding,
not an error); 1 a refusal, one-line reason on stderr (the dumps cannot be
compared: wrong magic/version/dtype, mismatched vocab/row count/token file/
backend, truncated or oversized file, a non-finite row); 2 usage or IO error.

Layout of a .c3logits file (engine/src/cascade3/c3_logits_dump.hpp, little-
endian throughout): 256-byte header, then rows * row_bytes of IEEE FP16 rows.
Offsets 80 and 88 are reserved in the merged format (slice 1 dropped the
timestamp so same-weights reruns are byte-identical); this reader never reads
them.
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"C3LD"
VERSION = 1
HEADER_BYTES = 256
DTYPE_FP16_LE = 1
WORST_SHOWN = 5


class Refused(Exception):
    """The two dumps cannot be compared (or one is not a well-formed dump)."""


def _field(buf, start, width):
    """A NUL-padded ASCII header field as a string."""
    return buf[start : start + width].split(b"\x00", 1)[0].decode("ascii", "replace")


def parse_header(path):
    """The dump's header as a dict, after the per-file checks; Refused with a one-line reason."""
    with open(path, "rb") as f:
        buf = f.read(HEADER_BYTES)
    if len(buf) < HEADER_BYTES:
        raise Refused(f"{path}: shorter than a logits dump header ({len(buf)} bytes)")
    if buf[:4] != MAGIC:
        raise Refused(f"{path}: not a Cascade-3 logits dump (the magic is not C3LD)")
    version, header_bytes = struct.unpack_from("<HH", buf, 4)
    vocab, dtype = struct.unpack_from("<II", buf, 8)
    rows, row_bytes = struct.unpack_from("<QQ", buf, 16)
    if version != VERSION:
        raise Refused(f"{path}: logits dump format version {version}, this reader knows {VERSION}")
    if header_bytes < HEADER_BYTES:
        raise Refused(f"{path}: logits dump header size {header_bytes}, want at least {HEADER_BYTES}")
    if dtype != DTYPE_FP16_LE:
        raise Refused(f"{path}: logits dump dtype code {dtype}, this reader knows {DTYPE_FP16_LE} (FP16)")
    if vocab == 0 or row_bytes != vocab * 2:
        raise Refused(f"{path}: logits dump row bytes {row_bytes} is not vocab {vocab} x 2")
    size = os.path.getsize(path)
    want = HEADER_BYTES + rows * row_bytes
    if size < want:
        raise Refused(
            f"{path}: {size} bytes, the header promises {want} "
            f"(a truncated dump: {rows} rows of {vocab})"
        )
    if size > want:
        raise Refused(f"{path}: {size} bytes, the header promises {want}")
    return {
        "file": path,
        "vocab": vocab,
        "rows": rows,
        "row_bytes": row_bytes,
        "tokens_sha256": buf[32:64].hex(),
        "backend": _field(buf, 64, 8),
        "engine": _field(buf, 72, 8),
        "provenance": _field(buf, 96, 160),
    }


def check_pair(base, cand):
    """The cross-file refusals, in the header's own order."""
    if base["vocab"] != cand["vocab"]:
        raise Refused(f"different vocab: {base['vocab']} vs {cand['vocab']}")
    if base["rows"] != cand["rows"]:
        raise Refused(f"different row counts: {base['rows']} vs {cand['rows']}")
    if base["tokens_sha256"] != cand["tokens_sha256"]:
        raise Refused(
            "different token files (sha256 " + base["tokens_sha256"][:16] + "... vs "
            + cand["tokens_sha256"][:16] + "...): a comparison needs the same ids"
        )
    if base["backend"] != cand["backend"]:
        raise Refused(f"different backends: '{base['backend']}' vs '{cand['backend']}'")


def log_softmax(x):
    """Stable log-softmax in float64.  Computed straight from the row, never as
    log() of a possibly-0 softmax value, so every entry is finite for any FP16
    input: x - m >= -65504, the sum is >= 1 (the max entry contributes exp(0)),
    and an underflowed p = 0.0 entry contributes exactly 0 to the KL sum."""
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def read_rows(header):
    """Yield one widened (float64) row at a time, starting right after the header."""
    with open(header["file"], "rb") as f:
        f.seek(HEADER_BYTES)
        for _ in range(header["rows"]):
            yield np.fromfile(f, dtype="<f2", count=header["vocab"]).astype(np.float64)


def compare(base, cand):
    """The full compare: KLs, top-1s, worst positions.  Refused on a non-finite row."""
    kls = []
    top1 = []
    for i, (b, c) in enumerate(zip(read_rows(base), read_rows(cand))):
        if b.size != base["vocab"] or c.size != cand["vocab"]:
            raise Refused(f"row {i}: read {max(b.size, c.size)} of {base['vocab']} values (short read)")
        if not (np.isfinite(b).all() and np.isfinite(c).all()):
            raise Refused(f"row {i} is not finite (NaN or inf logits); the dump is corrupt")
        logp = log_softmax(b)
        logq = log_softmax(c)
        kls.append(float((np.exp(logp) * (logp - logq)).sum()))
        top1.append((int(np.argmax(b)), int(np.argmax(c))))  # np.argmax ties -> the lower id
    kls_arr = np.asarray(kls, dtype=np.float64)
    agree = sum(1 for b_am, c_am in top1 if b_am == c_am)
    worst = sorted(range(len(kls)), key=lambda i: (-kls[i], i))[:WORST_SHOWN]
    return {
        "positions": len(kls),
        "mean_kl": float(kls_arr.mean()),
        "p99_kl": float(np.percentile(kls_arr, 99)),  # np.percentile's default method: linear
        "max_kl": float(kls_arr.max()),
        "max_kl_position": int(np.argmax(kls_arr)),
        "top1_agreement_pct": 100.0 * agree / len(kls) if kls else 0.0,
        "worst": [
            {"position": i, "kl": kls[i], "base_top1": top1[i][0], "cand_top1": top1[i][1]}
            for i in worst
        ],
    }


def print_table(base, cand, result):
    print("Cascade-3 logits dump compare (KL in nats, baseline -> candidate)")
    for name, h in (("base", base), ("cand", cand)):
        print(
            f"  {name}: {h['file']}  (backend {h['backend']}, engine {h['engine']}, "
            f"vocab {h['vocab']}, {h['rows']} rows)"
        )
    print(f"  tokens: sha256 {base['tokens_sha256']} (both dumps)")
    print(f"  positions compared  {result['positions']}")
    print(f"  mean KL             {result['mean_kl']:.6f}")
    print(f"  p99 KL              {result['p99_kl']:.6f}")
    print(f"  max KL              {result['max_kl']:.6f}  (position {result['max_kl_position']})")
    print(f"  top-1 agreement     {result['top1_agreement_pct']:.1f}%")
    print("  worst positions:")
    print("    position        KL  base top-1  cand top-1")
    for w in result["worst"]:
        print(f"    {w['position']:>8}  {w['kl']:.6f}  {w['base_top1']:>10}  {w['cand_top1']:>10}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", help="the baseline dump (.c3logits)")
    ap.add_argument("cand", help="the candidate dump (.c3logits)")
    ap.add_argument("--json", action="store_true", help="one JSON object instead of the table")
    args = ap.parse_args(argv)
    try:
        base = parse_header(args.base)
        cand = parse_header(args.cand)
        check_pair(base, cand)
        result = compare(base, cand)
    except Refused as e:
        print(f"cascade3_pack_compare: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"cascade3_pack_compare: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"base": base, "cand": cand, **result}, indent=2))
    else:
        print_table(base, cand, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
