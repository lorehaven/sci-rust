#!/usr/bin/env python3
"""Hardware counters per call, Rust against Fortran, for routines of the catalog.

Runs `catalog --child NAME SIDE` with LAPACK_COUNTERS=1 (the harness counts cycles, instructions, branch misses,
L1D and dTLB read misses, front-end and back-end stalls and page faults around the timed batches, through
perf_event_open, user space only) and prints one table: per call, cycles and IPC of both sides and the ratio of
each other counter.

usage: tools/counters.py [--bin PATH] NAME [NAME ...]
       tools/counters.py --file names.txt
"""
import os
import re
import subprocess
import sys


def find_bin(arg):
    if arg:
        return arg
    deps = os.path.join(os.path.dirname(__file__), "..", "..", "target", "release", "deps")
    cands = [os.path.join(deps, f) for f in os.listdir(deps) if re.fullmatch(r"catalog-[0-9a-f]+", f)]
    return max(cands, key=os.path.getmtime)


def counters(binary, name, side):
    env = dict(os.environ, LAPACK_BENCH="1", LAPACK_COUNTERS="1")
    out = subprocess.run([binary, "--child", name, side], env=env, capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        if line.startswith("COUNTERS\t"):
            f = line.split("\t")
            if f[2] == "unavailable":
                return None
            return {kv.split("=")[0]: float(kv.split("=")[1]) for kv in f[3:]}
    return None


def main():
    args = sys.argv[1:]
    binary = None
    if "--bin" in args:
        i = args.index("--bin")
        binary = args[i + 1]
        del args[i:i + 2]
    names = []
    if "--file" in args:
        i = args.index("--file")
        names = open(args[i + 1]).read().split()
        del args[i:i + 2]
    names += args
    binary = find_bin(binary)
    cols = ["cycles", "instructions", "branch-misses", "L1D-read-miss", "dTLB-read-miss", "stall-frontend", "stall-backend", "page-faults"]
    print(f"{'routine':14s} {'cyc F':>10s} {'cyc R':>10s} {'R/F':>5s} {'IPC F':>6s} {'IPC R':>6s} " + " ".join(f"{c[:11]:>11s}" for c in cols[1:]))
    for n in names:
        f, r = counters(binary, n, "fortran"), counters(binary, n, "rust")
        if not f or not r:
            print(f"{n:14s} (counters unavailable)")
            continue
        def ipc(d):
            return d["instructions"] / d["cycles"] if d.get("cycles") else float("nan")
        cells = []
        for c in cols[1:]:
            if c in f and c in r:
                cells.append(f"{r[c]:>5.0f}/{f[c]:<5.0f}")
            else:
                cells.append(f"{'-':>11s}")
        print(f"{n:14s} {f['cycles']:>10.0f} {r['cycles']:>10.0f} {r['cycles'] / f['cycles']:>5.2f} {ipc(f):>6.2f} {ipc(r):>6.2f} " + " ".join(cells))


if __name__ == "__main__":
    main()
