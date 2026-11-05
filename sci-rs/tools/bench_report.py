#!/usr/bin/env python3
"""Merges the timings of catalog.rs and catalog.py: usage `bench_report.py rust.tsv scipy.tsv` -> a Markdown table on stdout."""
import math
import sys


def load(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if "\t" in line:
            name, secs = line.rsplit("\t", 1)
            out[name] = float(secs)
    return out


def fmt(t):
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9)):
        if t >= scale:
            return f"{t / scale:.3g} {unit}"
    return f"{t / 1e-9:.3g} ns"


rust, scipy = load(sys.argv[1]), load(sys.argv[2])
common = [n for n in scipy if n in rust]
rows = [(n, scipy[n], rust[n], scipy[n] / rust[n]) for n in common]
geo = math.exp(sum(math.log(r[3]) for r in rows) / len(rows)) if rows else float("nan")
print(f"{len(rows)} cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.\n")
print(f"Geometric mean of the factor: **{geo:.2f}**; sci-rs is faster in {sum(r[3] > 1 for r in rows)} cases, slower in {sum(r[3] <= 1 for r in rows)}.\n")
print("| case | SciPy | sci-rs | factor |\n| --- | ---: | ---: | ---: |")
for n, s, r, f in sorted(rows, key=lambda r: r[3]):
    print(f"| {n} | {fmt(s)} | {fmt(r)} | {f:.2f} |")
missing = [n for n in scipy if n not in rust] + [n for n in rust if n not in scipy]
if missing:
    print("\nNot compared: " + ", ".join(missing))
