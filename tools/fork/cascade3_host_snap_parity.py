#!/usr/bin/env python3
# tools/fork/cascade3_host_snap_parity.py - the host-snapshot restore's GPU parity check.
#
# The one quick GPU check the host-RAM conversation snapshot cache needs: on real hardware,
# against the real pack, a conversation interrupted by a side request (the production shape:
# a long main chat, a title/sub prompt on the same slot, then the main chat's next turn)
# must continue BITWISE identically to an uninterrupted run, restoring from the host
# snapshot instead of re-prefilling.
#
# Scenario, one slot (the Cascade-3 default, everything lands on slot 0), greedy sampling:
#   reference run (fresh process):   GEN A -> GEN A_ext               -> tokens REF
#   interrupted run (fresh process): GEN A -> GEN B (side, --sides of them) -> GEN A_ext -> tokens INT
# with A_ext = A + 64 more synthetic tokens.  GEN B ring-misses on slot 0, so the engine
# stashes A's live state and A's ring checkpoint into host RAM before its reset destroys
# them; GEN A_ext ring-misses on B's checkpoint and must log
#   [c3] prefix_cache: host_snap hit <reuse>/<total> (<ms>)
# and generate REF == INT bitwise.  A divergence means the restore is unsound.
#
# Both runs read the prompt in the same steps, and all experts run on the card.  Until 2026-12-27 the reference read A_ext
# in one go: 832 tokens as 512 + 320 against 512 + 256 + 64 round differently, and on random ids the greedy choice then
# flips (measured at the default sizes; the restore was right).
#
# Needs a machine with the card and the pack (no tokenizer: the GEN line takes raw ids, so
# the prompts are deterministic LCG streams over the vocab):
#
#   python3 tools/fork/cascade3_host_snap_parity.py --engine <strata-cascade3> \
#       --pack <cascade3-q4g32-bf16trunk.c3q> [--ctx 4096] [--prompt 768] [--sides 1] [--side-len 64]
#
# With --sides 3 --side-len 1500 the side requests are parked too: until engine 0.1.96.1 two of
# them left nothing of A.
#
# Exit 0 on parity, 1 on any mismatch or missing host_snap hit.
import argparse
import os
import subprocess
import sys

LCG_MULT = 6364136223846793005
LCG_ADD = 1442695040888963407


def lcg_tokens(n, vocab, seed):
    """The engine's --prefill-parity prompt shape: a deterministic LCG over the vocab."""
    toks, lcg = [], seed & 0xFFFFFFFFFFFFFFFF
    for _ in range(n):
        lcg = (lcg * LCG_MULT + LCG_ADD) & 0xFFFFFFFFFFFFFFFF
        toks.append((lcg >> 33) % vocab)
    return toks


class Serve:
    """One strata-cascade3 --serve session; gen() returns the generated token ids."""

    def __init__(self, argv, log_path):
        self.log = open(log_path, "w", encoding="utf-8", errors="replace")
        env = dict(os.environ, STRATA_CPU_EXPERTS="0", STRATA_CPU_PREFILL_MAX_TOKENS="0")
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    def _readline(self):
        line = self.proc.stdout.readline()
        if line == "":
            raise RuntimeError("the engine exited early (see %s)" % self.log.name)
        line = line.rstrip("\n")
        self.log.write(line + "\n")
        self.log.flush()
        print("    | " + line)  # the run's own log, for the record
        return line

    def ready(self):
        while True:
            line = self._readline()
            if line.startswith("ERR") or line.startswith("FATAL"):
                raise RuntimeError(line)
            if line.startswith("READY"):
                return

    def gen(self, prompt, max_new=32):
        ids = ",".join(str(t) for t in prompt)
        self.proc.stdin.write("GEN %d seed=77 %s\n" % (max_new, ids))
        self.proc.stdin.flush()
        toks = []
        while True:
            line = self._readline()
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                return toks, line
            elif line.startswith("ERR"):
                raise RuntimeError(line)

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()
        self.log.close()


def run_scenario(argv, log_path, gens, label):
    print("%s:" % label)
    s = Serve(argv, log_path)
    try:
        s.ready()
        return [s.gen(p, mx) for p, mx in gens]
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description="the Cascade-3 host-snapshot GPU parity check")
    ap.add_argument("--engine", required=True, help="the strata-cascade3 binary")
    ap.add_argument("--pack", required=True, help="the .c3q pack")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--prompt", type=int, default=768, help="GEN A's token count")
    ap.add_argument("--suffix", type=int, default=64, help="what A_ext adds to A")
    ap.add_argument("--sides", type=int, default=1, help="how many side requests come between")
    ap.add_argument("--side-len", type=int, default=64, help="a side request's token count")
    ap.add_argument("--vocab", type=int, default=131072)
    ap.add_argument("--log-dir", default=".")
    a = ap.parse_args()

    A = lcg_tokens(a.prompt, a.vocab, 0xA)
    sides = [(lcg_tokens(a.side_len, a.vocab, 0xB00 + k), 8) for k in range(a.sides)]
    SUFFIX = lcg_tokens(a.suffix, a.vocab, 0xC)
    A_ext = A + SUFFIX

    argv = [a.engine, "--serve", "--pack", a.pack, "--ctx", str(a.ctx)]
    ref = run_scenario(argv, a.log_dir + "/parity_ref.log", [(A, 32), (A_ext, 32)],
                       "reference run: GEN A -> GEN A_ext (%d tokens, nothing in between)" % len(A_ext))
    int_run = run_scenario(argv, a.log_dir + "/parity_int.log",
                           [(A, 32), *sides, (A_ext, 32)],
                           "interrupted run: GEN A -> GEN B (side) -> GEN A_ext")
    ref_toks, ref_done = ref[-1]
    int_toks, int_done = int_run[-1]

    ok = True
    if not ref_toks:
        print("FAIL: the reference run generated no tokens (%s)" % ref_done)
        ok = False
    if ref_toks != int_toks:
        print("FAIL: the interrupted run's continuation diverged from the reference")
        print("  reference:   %s" % ref_toks)
        print("  interrupted: %s" % int_toks)
        ok = False
    else:
        print("PASS: %d generated tokens bitwise identical (%s)" % (len(ref_toks), ref_done))

    with open(a.log_dir + "/parity_int.log", "r", errors="replace") as f:
        hits = [ln for ln in f.read().splitlines() if "host_snap hit" in ln]
    if not hits:
        print("FAIL: no [c3] prefix_cache: host_snap hit line in the interrupted run")
        ok = False
    else:
        print("PASS: %s" % hits[0].strip())
        if ("host_snap hit %d/%d" % (a.prompt, len(A_ext))) not in hits[0]:
            print("FAIL: expected the hit at reuse=%d, got %s" % (a.prompt, hits[0].strip()))
            ok = False
    print("parity check: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
