#!/usr/bin/env python3
"""Compares two catalog runs (the `results.csv` that `catalog_report.py` writes) as a short markdown report:
the geometric mean of Rust/Fortran, how many routines are over 2x, and the routines that moved most.

    perf_compare.py NEW.csv BASELINE.csv [--out report.md] [--min-ns 1000] [--moved 1.25] [--fail-above 1.10]

Only routines with a Fortran time of at least --min-ns are listed as moved (the faster calls are timer and loop
overhead, and swing by a third from run to run); a routine is listed when its Rust/Fortran ratio changed by --moved or
more either way. Exit status is 0 unless --fail-above is given and the geometric mean of the new run exceeds the
baseline's by that factor (a gate for a pipeline that wants one; the nightly run only reports).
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
                rows[r["routine"]] = (float(r["rust_over_fortran"]), float(r["fortran_ns"]))
    return rows


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("baseline")
    ap.add_argument("--out")
    ap.add_argument("--min-ns", type=float, default=1000.0)
    ap.add_argument("--moved", type=float, default=1.25)
    ap.add_argument("--fail-above", type=float)
    args = ap.parse_args()

    new, old = load(args.new), load(args.baseline)
    common = sorted(set(new) & set(old))
    gm_new, gm_old = geomean([new[k][0] for k in new]), geomean([old[k][0] for k in old])

    moved = []
    for k in common:
        if max(new[k][1], old[k][1]) < args.min_ns:
            continue
        change = new[k][0] / old[k][0]
        if change >= args.moved or change <= 1 / args.moved:
            moved.append((change, k))
    worse = sorted((m for m in moved if m[0] > 1), reverse=True)
    better = sorted(m for m in moved if m[0] < 1)

    def over(rows, limit):
        return sum(1 for v in rows.values() if v[0] > limit)

    out = [
        "# Catalog run against the committed baseline",
        "",
        "| | this run | baseline |",
        "|---|---|---|",
        f"| routines timed | {len(new)} | {len(old)} |",
        f"| geometric mean Rust/Fortran | {gm_new:.3f}x | {gm_old:.3f}x |",
        f"| routines over 2x | {over(new, 2)} | {over(old, 2)} |",
        f"| routines over 3x | {over(new, 3)} | {over(old, 3)} |",
        "",
        f"Routines with a Fortran time of {args.min_ns:.0f} ns or more whose ratio moved by {args.moved:.2f}x or more.",
        "",
    ]
    for title, items in (("Slower than the baseline", worse), ("Faster than the baseline", better)):
        out.append(f"## {title} ({len(items)})")
        out.append("")
        if items:
            out += ["| routine | baseline | this run |", "|---|---|---|"]
            out += [f"| `{k}` | {old[k][0]:.2f}x | {new[k][0]:.2f}x |" for _, k in items[:40]]
            if len(items) > 40:
                out.append(f"| ... | {len(items) - 40} more | |")
        else:
            out.append("None.")
        out.append("")
    only_new, only_old = sorted(set(new) - set(old)), sorted(set(old) - set(new))
    if only_new or only_old:
        out.append(
            f"Timed now but not in the baseline: {len(only_new)}; in the baseline but not timed now: {len(only_old)}."
        )
        out.append("")
    text = "\n".join(out)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)

    if args.fail_above is not None and gm_new > gm_old * args.fail_above:
        print(
            f"geometric mean {gm_new:.3f}x is more than {args.fail_above:.2f}x the baseline's {gm_old:.3f}x",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
