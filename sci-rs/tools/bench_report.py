#!/usr/bin/env python3
"""Merges the timings of catalog.rs and catalog.py.

    bench_report.py rust.tsv scipy.tsv [--csv results.csv]

Prints a Markdown report on stdout; with --csv also writes one row per case (case, group, n, status, scipy_ns, rust_ns,
scipy_over_rust, note), the file `sci-rs/perf/results.csv` and the performance page are made from. The group of a case is the SciPy
module in front of its name (`special.erf 1e5` -> `special`); `n` is the size when the name ends in one (`1e5`, `2000`), else blank.
"""
import csv
import math
import re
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


def group(name):
    return name.split(".", 1)[0] if "." in name else "other"


def size(name):
    m = re.search(r"(?:^|\s)(\d+(?:e\d+)?)(?:x\d+(?:e\d+)?)?$", name)
    return str(int(float(m.group(1)))) if m else ""


def main():
    args = sys.argv[1:]
    csv_path = None
    if "--csv" in args:
        i = args.index("--csv")
        csv_path = args[i + 1]
        del args[i:i + 2]
    rust, scipy = load(args[0]), load(args[1])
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
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "group", "n", "status", "scipy_ns", "rust_ns", "scipy_over_rust", "note"])
            for n, s, r, x in sorted(rows):
                w.writerow([n, group(n), size(n), "ok", f"{s * 1e9:.1f}", f"{r * 1e9:.1f}", f"{x:.4f}", ""])


main()
