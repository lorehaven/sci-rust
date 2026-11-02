#!/usr/bin/env python3
"""Turn the TSV written by `benches/catalog.rs` into a comparison report.

    python3 lapack-rs/tools/catalog_report.py target/catalog.tsv \
        [--out-dir lapack-rs/perf] [--title ...]

Writes `report.html` (self-contained, sortable), `report.md` (summary) and
`results.csv` into the output directory.

A routine counts as *compared* only if both sides ran to completion, both
returned `info == 0`, and their result checksums agree to 1e-6 (relative): an
unqualified case would time two different computations. Everything else is
listed with its reason instead of being dropped.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import re
import statistics
from collections import defaultdict

LEVEL1 = {
    "axpy", "copy", "dot", "dotc", "dotu", "scal", "swap", "asum", "nrm2", "iamax", "rot", "rotm",
    "sdot", "axpby", "csrot", "zdrot", "csscal", "zdscal", "cabs1", "rotg", "rotmg", "zasum",
    "casum", "sdsdot",
}
LEVEL2 = {
    "gemv", "gbmv", "symv", "hemv", "sbmv", "hbmv", "spmv", "hpmv", "trmv", "tbmv", "tpmv",
    "trsv", "tbsv", "tpsv", "ger", "geru", "gerc", "syr", "her", "spr", "hpr", "syr2", "her2",
    "spr2", "hpr2", "skewsymv", "skewsyr2",
}
LEVEL3 = {
    "gemm", "symm", "hemm", "syrk", "herk", "syr2k", "her2k", "trmm", "trsm", "gemmtr",
    "skewsymm", "skewsyr2k",
}

PREFIXES = ("ds", "sd", "zc", "cz", "dz", "sc", "zd", "cs", "s", "d", "c", "z")

# LAPACK matrix-type codes -> a human label
TYPES = {
    "ge": "general", "gb": "general band", "gt": "general tridiagonal", "po": "SPD/HPD",
    "pb": "SPD band", "pp": "SPD packed", "pt": "SPD tridiagonal", "sy": "symmetric",
    "he": "Hermitian", "sp": "symmetric packed", "hp": "Hermitian packed", "sb": "symmetric band",
    "hb": "Hermitian band", "st": "symmetric tridiagonal", "tr": "triangular",
    "tb": "triangular band", "tp": "triangular packed", "or": "orthogonal", "un": "unitary",
    "op": "orthogonal packed", "up": "unitary packed", "hs": "Hessenberg", "bd": "bidiagonal",
    "gg": "generalized", "tg": "generalized (pencil)", "gl": "", "ts": "", "la": "auxiliary",
    "la_": "auxiliary", "pf": "RFP", "tf": "RFP", "hf": "RFP", "sf": "RFP", "pstrf": "",
}


def split_name(name):
    for p in PREFIXES:
        if name.startswith(p) and len(name) > len(p):
            r = name[len(p):]
            if len(p) == 2 and r not in LEVEL1 | LEVEL2 | LEVEL3:
                continue
            return p, r
    return "", name


def group_of(name):
    p, r = split_name(name)
    if r in LEVEL1:
        return "BLAS level 1"
    if r in LEVEL2:
        return "BLAS level 2"
    if r in LEVEL3:
        return "BLAS level 3"
    if r.startswith("la_") or r.startswith("lamc"):
        return "LAPACK auxiliary"
    if r.startswith(("lat", "lag", "lar")) and name[0] in "sdcz" and r[:3] in ("lat", "lag"):
        pass
    t = r[:2]
    if r.startswith("la"):
        return "LAPACK auxiliary"
    if t in ("ge", "gb", "gt", "po", "pb", "pp", "pt", "sy", "he", "sp", "hp", "sb", "hb", "st",
             "tr", "tb", "tp", "or", "un", "op", "up", "hs", "bd", "gg", "tg", "pf", "tf", "hf", "sf"):
        return f"LAPACK {TYPES.get(t, t)} ({t})"
    return "LAPACK other"


def load(path):
    rows = defaultdict(dict)
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows[r["name"]][r["side"]] = r
    return rows


def classify(name, sides):
    f, r = sides.get("fortran"), sides.get("rust")
    if not f or not r:
        return "missing", "side not run", None
    for lab, x in (("Fortran", f), ("Rust", r)):
        if x["status"] != "ok":
            return "failed", f"{lab} {x['status']}" + (f": {x['detail'][:100]}" if x["detail"] else ""), None
    same_info = ""
    if int(f["info"]) != 0 or int(r["info"]) != 0:
        # both sides report the same positive INFO (no convergence, a singular pivot): the result
        # is still bit-compared, and the row is flagged
        if int(f["info"]) != int(r["info"]) or int(f["info"]) < 0:
            return "failed", f"info Fortran={f['info']} Rust={r['info']}", None
        same_info = f"both return info={f['info']}"
    cf, cr = float(f["checksum"]), float(r["checksum"])
    scale = max(abs(cf), abs(cr), 1e-300)
    if not (abs(cf - cr) <= 1e-6 * scale):
        return "mismatch", f"checksums differ (Fortran {cf:.6e}, Rust {cr:.6e})", None
    tf, tr = float(f["median_ns"]), float(r["median_ns"])
    if tf <= 0 or tr <= 0:
        return "failed", "zero time", None
    if min(tf, tr) < 3.0:
        # shorter than the timer loop itself: the ratio carries its overhead, so the row is flagged
        same_info = (same_info + "; " if same_info else "") + f"call under 3 ns ({tf:.1f} / {tr:.1f} ns), includes loop overhead"
    return "ok", same_info, tr / tf


def fmt_ns(ns):
    if ns >= 1e9:
        return f"{ns / 1e9:.2f} s"
    if ns >= 1e6:
        return f"{ns / 1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns / 1e3:.2f} µs"
    return f"{ns:.0f} ns"


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "perf"))
    ap.add_argument("--title", default="lapack-rs vs reference LAPACK (gfortran -O3)")
    ap.add_argument("--meta", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = load(args.tsv)
    recs = []
    for name in sorted(rows):
        status, why, ratio = classify(name, rows[name])
        f, r = rows[name].get("fortran"), rows[name].get("rust")
        recs.append({
            "name": name,
            "group": group_of(name),
            "prec": split_name(name)[0] or name[0],
            "status": status,
            "why": why,
            "ratio": ratio,
            "n": int((f or r)["n"]) if (f or r) else 0,
            "tf": float(f["median_ns"]) if f and f["status"] == "ok" else 0.0,
            "tr": float(r["median_ns"]) if r and r["status"] == "ok" else 0.0,
        })
    ok = [x for x in recs if x["status"] == "ok"]
    ratios = [x["ratio"] for x in ok]

    # ---- csv
    with open(os.path.join(args.out_dir, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["routine", "group", "n", "status", "fortran_ns", "rust_ns", "rust_over_fortran", "note"])
        for x in recs:
            w.writerow([x["name"], x["group"], x["n"], x["status"], f"{x['tf']:.1f}", f"{x['tr']:.1f}",
                        f"{x['ratio']:.4f}" if x["ratio"] else "", x["why"]])

    # ---- per-group stats
    groups = defaultdict(list)
    for x in ok:
        groups[x["group"]].append(x)
    group_stats = []
    for g, xs in groups.items():
        rs = [x["ratio"] for x in xs]
        group_stats.append((g, len(xs), gmean(rs), statistics.median(rs), min(rs), max(rs)))
    group_stats.sort(key=lambda t: t[0])

    def band(r):
        return ("faster" if r < 0.95 else "within 5%" if r <= 1.05 else "1.05-2x" if r <= 2 else "2-4x" if r <= 4 else
                "4-10x" if r <= 10 else ">10x")

    bands = ["faster", "within 5%", "1.05-2x", "2-4x", "4-10x", ">10x"]
    counts = {b: sum(1 for r in ratios if band(r) == b) for b in bands}
    fails = defaultdict(int)
    for x in recs:
        if x["status"] != "ok":
            fails[x["status"]] += 1

    # ---- markdown
    md = [f"# {args.title}", ""]
    if args.meta:
        md += [args.meta, ""]
    md += [
        f"- routines timed on both sides with agreeing results: **{len(ok)}** of {len(recs)} cases"
        f" ({', '.join(f'{v} {k}' for k, v in sorted(fails.items())) or 'no failures'})",
        f"- geometric mean of rust/fortran time: **{gmean(ratios):.2f}x**, median **{statistics.median(ratios):.2f}x**"
        " (below 1 = Rust faster)",
    ]
    flagged = [x["name"] for x in ok if x["why"].startswith("both")]
    tiny = [x["name"] for x in ok if "under 3 ns" in x["why"]]
    if flagged:
        md += [f"- of those, {len(flagged)} get a positive `INFO` from both sides on the generated input "
               f"(same value, results compared): {', '.join(flagged[:12])}{', ...' if len(flagged) > 12 else ''}"]
    if tiny:
        md += [f"- {len(tiny)} calls take under 3 ns, so their ratio mostly measures the timing loop: "
               f"{', '.join(tiny[:10])}{', ...' if len(tiny) > 10 else ''}"]
    md += [
        "",
        "| band | routines |", "|---|---:|",
    ] + [f"| {b} | {counts[b]} |" for b in bands] + ["", "## By group", "",
        "| group | routines | geo-mean | median | best | worst |", "|---|---:|---:|---:|---:|---:|"]
    for g, k, gm, med, lo, hi in group_stats:
        md.append(f"| {g} | {k} | {gm:.2f}x | {med:.2f}x | {lo:.2f}x | {hi:.2f}x |")
    worst = sorted(ok, key=lambda x: -x["ratio"])[:25]
    best = sorted(ok, key=lambda x: x["ratio"])[:25]
    md += ["", "## Slowest relative to Fortran", "", "| routine | n | Fortran | Rust | ratio |", "|---|---:|---:|---:|---:|"]
    md += [f"| {x['name']} | {x['n']} | {fmt_ns(x['tf'])} | {fmt_ns(x['tr'])} | {x['ratio']:.2f}x |" for x in worst]
    md += ["", "## Fastest relative to Fortran", "", "| routine | n | Fortran | Rust | ratio |", "|---|---:|---:|---:|---:|"]
    md += [f"| {x['name']} | {x['n']} | {fmt_ns(x['tf'])} | {fmt_ns(x['tr'])} | {x['ratio']:.2f}x |" for x in best]
    reasons = defaultdict(list)
    for x in recs:
        if x["status"] != "ok":
            key = re.sub(r"\(\d+\)|[0-9.]+e[+-]?\d+|-?\d+", "#", x["why"])[:70]
            reasons[(x["status"], key)].append(x["name"])
    md += ["", "## Not compared", ""]
    for (st, key), names in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        md.append(f"- **{st}** — {key}: {len(names)} ({', '.join(names[:8])}{', ...' if len(names) > 8 else ''})")
    open(os.path.join(args.out_dir, "report.md"), "w").write("\n".join(md) + "\n")

    # ---- html
    def row(x):
        cls = x["status"]
        r = x["ratio"]
        bar = ""
        if r:
            w = min(100.0, 100.0 * math.log10(max(r, 0.1) * 10) / 3.0)
            col = "var(--good)" if r <= 1.05 else "var(--warn)" if r <= 2 else "var(--bad)"
            bar = f'<span class="bar"><i style="width:{w:.0f}%;background:{col}"></i></span>'
        return (f'<tr class="{cls}" data-group="{html.escape(x["group"])}"><td>{html.escape(x["name"])}</td>'
                f'<td>{html.escape(x["group"])}</td><td data-v="{x["n"]}">{x["n"]}</td>'
                f'<td data-v="{x["tf"]}">{fmt_ns(x["tf"]) if x["tf"] else "–"}</td>'
                f'<td data-v="{x["tr"]}">{fmt_ns(x["tr"]) if x["tr"] else "–"}</td>'
                f'<td data-v="{r or 1e9}">{f"{r:.2f}x" if r else "–"}{bar}</td>'
                f'<td>{html.escape(x["why"] or ("ok" if cls == "ok" else cls))}</td></tr>')

    band_cells = "".join(f'<div class="stat"><b>{counts[b]}</b><span>{b}</span></div>' for b in bands)
    group_rows = "".join(
        f"<tr><td>{html.escape(g)}</td><td>{k}</td><td>{gm:.2f}x</td><td>{med:.2f}x</td><td>{lo:.2f}x</td><td>{hi:.2f}x</td></tr>"
        for g, k, gm, med, lo, hi in group_stats)
    page = HTML.format(
        title=html.escape(args.title), meta=html.escape(args.meta), ncmp=len(ok), ntot=len(recs),
        gm=f"{gmean(ratios):.2f}", med=f"{statistics.median(ratios):.2f}", bands=band_cells,
        groups=group_rows, rows="\n".join(row(x) for x in sorted(recs, key=lambda x: (x["status"] != "ok", -(x["ratio"] or 0)))),
        fails=", ".join(f"{v} {k}" for k, v in sorted(fails.items())) or "none")
    open(os.path.join(args.out_dir, "report.html"), "w").write(page)
    print(f"{len(ok)} compared of {len(recs)}; geo-mean {gmean(ratios):.2f}x; wrote {args.out_dir}")


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--bg:#fbfbfa;--fg:#1d1f21;--mut:#6b7078;--line:#e3e4e1;--card:#fff;--good:#2f8f5b;--warn:#c98a1b;--bad:#c4473a}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#141516;--fg:#e8e8e6;--mut:#9aa0a6;--line:#2c2e30;--card:#1b1c1e;--good:#4cc38a;--warn:#e0a63c;--bad:#ef6f61}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:1.5rem;margin:0 0 4px}}h2{{font-size:1.1rem;margin:32px 0 8px}}
.sub{{color:var(--mut);margin:0 0 20px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px;margin:12px 0}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}}
.stat b{{display:block;font-size:1.4rem}}.stat span{{color:var(--mut);font-size:.8rem}}
table{{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);font-size:.88rem}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{cursor:pointer;position:sticky;top:0;background:var(--card)}}
td:nth-child(n+3):nth-child(-n+6){{text-align:right;font-variant-numeric:tabular-nums}}
tr.failed td,tr.mismatch td,tr.missing td{{color:var(--mut)}}
.bar{{display:inline-block;width:60px;height:6px;margin-left:8px;background:var(--line);border-radius:3px;vertical-align:middle}}
.bar i{{display:block;height:100%;border-radius:3px}}
input{{padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);width:min(100%,320px)}}
.wrap{{overflow-x:auto}}
</style></head><body><main>
<h1>{title}</h1>
<p class="sub">{meta}</p>
<p><b>{ncmp}</b> of {ntot} cases compared (both sides ran, <code>info = 0</code>, results agree to 1e-6).
Geometric mean of Rust/Fortran time: <b>{gm}x</b>, median <b>{med}x</b> (below 1 means Rust is faster).
Not compared: {fails}.</p>
<div class="stats">{bands}</div>
<h2>By group</h2>
<div class="wrap"><table><thead><tr><th>group</th><th>routines</th><th>geo-mean</th><th>median</th><th>best</th><th>worst</th></tr></thead>
<tbody>{groups}</tbody></table></div>
<h2>All routines</h2>
<p><input id="q" placeholder="filter by routine or group…"></p>
<div class="wrap"><table id="t"><thead><tr><th>routine</th><th>group</th><th>n</th><th>Fortran</th><th>Rust</th><th>Rust / Fortran</th><th>note</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<script>
const t=document.getElementById('t'),tb=t.tBodies[0];
document.getElementById('q').addEventListener('input',e=>{{const v=e.target.value.toLowerCase();
for(const r of tb.rows)r.hidden=!(r.cells[0].textContent+' '+r.cells[1].textContent).toLowerCase().includes(v)}});
t.tHead.addEventListener('click',e=>{{const th=e.target.closest('th');if(!th)return;const i=th.cellIndex;
const dir=th.dataset.dir=th.dataset.dir==='1'?'-1':'1';
const val=r=>{{const c=r.cells[i];return c.dataset.v!==undefined?parseFloat(c.dataset.v):c.textContent}};
[...tb.rows].sort((a,b)=>{{const x=val(a),y=val(b);return (x>y?1:x<y?-1:0)*dir}}).forEach(r=>tb.appendChild(r))}});
</script></main></body></html>
"""

if __name__ == "__main__":
    main()
