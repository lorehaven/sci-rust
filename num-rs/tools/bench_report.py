#!/usr/bin/env python3
"""Joins the two sides of the catalog (benches/catalog.rs and benches/catalog.py) into the report.

    bench_report.py RUST.tsv NUMPY.tsv --out-dir DIR

Writes DIR/results.csv (one row per case: case, group, n, status, numpy_ns, rust_ns, numpy_over_rust, note), DIR/report.md
and DIR/report.html. `numpy_over_rust` is the factor by which num-rs is faster: above 1, num-rs wins. A case is "ok" when
both sides timed it; otherwise its status says which side failed or is missing. The last line of the summary on stdout is
"N compared of M", which scripts/ci-numpy-bench.sh reads.
"""
import argparse
import csv
import html
import math
import os


def load(path):
    rows = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            name, group, size, value = parts[:4]
            try:
                rows[name] = (group, int(size), float(value))
            except ValueError:
                rows[name] = (group, int(size), None)
    return rows


def fmt_ns(ns):
    if ns < 1e3:
        return f"{ns:.0f} ns"
    if ns < 1e6:
        return f"{ns / 1e3:.1f} us"
    if ns < 1e9:
        return f"{ns / 1e6:.2f} ms"
    return f"{ns / 1e9:.2f} s"


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rust")
    ap.add_argument("numpy")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    rust, numpy = load(args.rust), load(args.numpy)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for name in sorted(set(rust) | set(numpy)):
        group, size = (rust.get(name) or numpy.get(name))[:2]
        r = rust.get(name, (None, None, None))[2]
        p = numpy.get(name, (None, None, None))[2]
        if name not in rust:
            status, note = "missing", "not in the Rust run"
        elif name not in numpy:
            status, note = "missing", "not in the NumPy run"
        elif r is None:
            status, note = "rust failed", ""
        elif p is None:
            status, note = "numpy failed", ""
        else:
            status, note = "ok", ""
        rows.append({"case": name, "group": group, "n": size, "status": status, "numpy_ns": p, "rust_ns": r,
                     "numpy_over_rust": (p / r) if status == "ok" else None, "note": note})

    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "group", "n", "status", "numpy_ns", "rust_ns", "numpy_over_rust", "note"])
        for r in rows:
            w.writerow([r["case"], r["group"], r["n"], r["status"],
                        "" if r["numpy_ns"] is None else f"{r['numpy_ns']:.1f}",
                        "" if r["rust_ns"] is None else f"{r['rust_ns']:.1f}",
                        "" if r["numpy_over_rust"] is None else f"{r['numpy_over_rust']:.4f}", r["note"]])

    ok = [r for r in rows if r["status"] == "ok"]
    groups = {}
    for r in ok:
        groups.setdefault(r["group"], []).append(r)
    slower = sorted((r for r in ok if r["numpy_over_rust"] < 1.0), key=lambda r: r["numpy_over_rust"])
    lines = ["# num-rs against NumPy", "",
             f"{len(ok)} cases compared of {len(rows)}. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.", "",
             f"Geometric mean of the factor: **{geomean([r['numpy_over_rust'] for r in ok]):.2f}**; "
             f"num-rs is faster in {sum(1 for r in ok if r['numpy_over_rust'] >= 1.0)} cases, "
             f"slower in {len(slower)}.", "", "| group | cases | geometric mean | slowest case (factor) |", "| --- | ---: | ---: | --- |"]
    for g in sorted(groups):
        rs = groups[g]
        worst = min(rs, key=lambda r: r["numpy_over_rust"])
        lines.append(f"| {g} | {len(rs)} | {geomean([r['numpy_over_rust'] for r in rs]):.2f} | {worst['case']} ({worst['numpy_over_rust']:.2f}) |")
    lines += ["", "## Slower than NumPy", ""]
    if slower:
        lines += ["| case | NumPy | num-rs | factor |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {r['case']} | {fmt_ns(r['numpy_ns'])} | {fmt_ns(r['rust_ns'])} | {r['numpy_over_rust']:.2f} |" for r in slower]
    else:
        lines.append("None.")
    for g in sorted(groups):
        lines += ["", f"## {g}", "", "| case | NumPy | num-rs | factor |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {r['case']} | {fmt_ns(r['numpy_ns'])} | {fmt_ns(r['rust_ns'])} | {r['numpy_over_rust']:.2f} |"
                  for r in sorted(groups[g], key=lambda r: r["case"])]
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        lines += ["", "## Not compared", ""]
        lines += [f"- {r['case']}: {r['status']} {r['note']}".rstrip() for r in bad]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write(md)

    body = []
    for line in lines:
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
    table_rows = "".join(
        f"<tr class=\"{'slow' if r['numpy_over_rust'] < 1 else 'fast'}\"><td>{html.escape(r['group'])}</td><td>{html.escape(r['case'])}</td>"
        f"<td>{fmt_ns(r['numpy_ns'])}</td><td>{fmt_ns(r['rust_ns'])}</td><td>{r['numpy_over_rust']:.2f}</td></tr>"
        for r in sorted(ok, key=lambda r: (r["group"], r["case"])))
    page = ("<!doctype html><meta charset=utf-8><title>num-rs against NumPy</title>"
            "<style>body{font:14px sans-serif;margin:2em}table{border-collapse:collapse}td,th{padding:2px 10px;border-bottom:1px solid #ccc}"
            "td:nth-child(n+3){text-align:right}.slow{background:#fde8e8}</style>"
            f"<h1>num-rs against NumPy</h1><p>{len(ok)} cases compared of {len(rows)}; factor = NumPy's time over num-rs's (above 1: num-rs is faster).</p>"
            "<table><tr><th>group<th>case<th>NumPy<th>num-rs<th>factor</tr>" + table_rows + "</table>")
    with open(os.path.join(args.out_dir, "report.html"), "w") as f:
        f.write(page)
    print(f"{len(ok)} compared of {len(rows)}")


if __name__ == "__main__":
    main()
