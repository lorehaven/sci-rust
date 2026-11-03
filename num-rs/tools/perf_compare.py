#!/usr/bin/env python3
"""Compares two runs of the catalog (the `results.csv` of bench_report.py) as a short markdown report: the geometric mean of
NumPy over num-rs, and the cases that moved most.

    perf_compare.py NEW.csv BASELINE.csv [--out report.md] [--min-ns 20000] [--moved 1.25] [--fail-below 0.90]

Only cases with a NumPy time of at least --min-ns are listed as moved (shorter calls are timer and loop overhead and swing by
a third from run to run); a case is listed when its factor changed by --moved or more either way. The exit status is 0 unless
--fail-below is given and the new geometric mean is under that fraction of the baseline's (a gate for a pipeline that wants
one; the nightly run only reports).
"""
import argparse
import csv
import math
import sys


def load(path):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                rows[r["case"]] = (float(r["numpy_over_rust"]), float(r["numpy_ns"]))
    return rows


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("baseline")
    ap.add_argument("--out")
    ap.add_argument("--min-ns", type=float, default=20000.0)
    ap.add_argument("--moved", type=float, default=1.25)
    ap.add_argument("--fail-below", type=float)
    args = ap.parse_args()
    new, old = load(args.new), load(args.baseline)
    common = sorted(set(new) & set(old))
    gm_new, gm_old = geomean([new[k][0] for k in common]), geomean([old[k][0] for k in common])
    moved = []
    for k in common:
        if max(new[k][1], old[k][1]) < args.min_ns:
            continue
        change = new[k][0] / old[k][0]
        if change >= args.moved or change <= 1 / args.moved:
            moved.append((change, k))
    moved.sort()
    lines = ["# num-rs against the baseline", "",
             f"{len(common)} cases in both runs. Geometric mean of NumPy over num-rs: {gm_new:.3f} now, {gm_old:.3f} in the baseline "
             f"({gm_new / gm_old:.3f}x; above 1 is better).", ""]
    if moved:
        lines += ["| case | baseline | now | change |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {k} | {old[k][0]:.2f} | {new[k][0]:.2f} | {c:.2f}x |" for c, k in moved]
    else:
        lines.append(f"No case with a NumPy time of {args.min_ns:.0f} ns or more moved by {args.moved}x.")
    only_new, only_old = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    if only_new:
        lines += ["", "New cases: " + ", ".join(only_new)]
    if only_old:
        lines += ["", "Gone: " + ", ".join(only_old)]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    if args.fail_below and gm_new < args.fail_below * gm_old:
        print(f"perf_compare: the geometric mean fell below {args.fail_below} of the baseline", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
