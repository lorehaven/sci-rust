#!/usr/bin/env python3
"""Render the pretty lapack-rs vs Fortran benchmark report from criterion data.

Reads the raw estimates criterion writes under ``target/criterion`` and injects
them into ``bench_report_template.html`` (next to this script), producing a
single self-contained HTML file. Re-run it after any

    LAPACK_BENCH=1 cargo bench -p scirust-lapack --bench fortran_vs_rust

and the report reflects that run — the numbers are never hand-copied.

Usage:
    python lapack-rs/tools/bench_report.py [--criterion DIR] [--out FILE]

Defaults: criterion dir is ``<repo>/target/criterion``; output is written to
``<criterion>/lapack-rs-summary.html``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Routine -> BLAS/LAPACK level. Every benched family is listed; anything the
# criterion tree contains that is not here lands in "Other" so nothing is lost.
GROUPS: dict[str, list[str]] = {
    "Level 1 — vectors": [
        "dasum", "daxpy", "dcopy", "ddot", "dnrm2", "drot", "dscal", "dswap",
        "dzsum1", "idamax", "izmax1",
    ],
    "Level 2 — matrix·vector": [
        "dgemv", "dgbmv", "dsymv", "dsbmv", "dspmv", "dtrmv", "dtbmv", "dtpmv",
        "dtrsv", "dtbsv", "dtpsv", "dger", "dsyr", "dsyr2", "dspr", "dspr2",
    ],
    "Level 3 — matrix·matrix": [
        "dgemm", "dsymm", "dsyrk", "dsyr2k", "dtrmm", "dtrsm", "zherk",
    ],
    "LAPACK auxiliary": [
        "dlange_one", "dlacpy", "dlaset", "dlassq", "dlarscl2", "zlacgv",
        "iladlc", "iladlr", "zlacrt", "dlapmr",
    ],
    "Scalar kernels": [
        "dlapy2", "dlapy3", "dlartg", "dlartgp", "dlartgs", "dlae2", "dlaev2",
        "dlas2", "dlasv2", "zlaesy",
    ],
}
GROUP_ORDER = list(GROUPS) + ["Other"]
NAME_TO_GROUP = {n: g for g, names in GROUPS.items() for n in names}


def mean_ns(estimates_path: str) -> float:
    with open(estimates_path, encoding="utf-8") as fh:
        return json.load(fh)["mean"]["point_estimate"]


def collect(criterion_dir: str) -> list[dict]:
    """Walk the criterion tree; return one record per (group, size) with the
    rust and fortran means, keeping only the largest size per routine."""
    # (group, size) -> {side: ns}
    raw: dict[tuple[str, str | None], dict[str, float]] = {}
    for root, _dirs, files in os.walk(criterion_dir):
        if "estimates.json" not in files:
            continue
        comps = os.path.relpath(root, criterion_dir).split(os.sep)
        if comps[-1] != "new" or len(comps) < 3:
            continue
        group, side = comps[0], comps[1]
        if side not in ("rust", "fortran"):
            continue
        size = comps[2] if comps[2] != "new" else None
        raw.setdefault((group, size), {})[side] = mean_ns(os.path.join(root, "estimates.json"))

    def size_key(s: str | None) -> int:
        return int(s) if s and s.isdigit() else -1

    best: dict[str, tuple[str | None, float, float]] = {}
    for (name, size), sides in raw.items():
        if "rust" not in sides or "fortran" not in sides:
            continue
        if name not in best or size_key(size) > size_key(best[name][0]):
            best[name] = (size, sides["rust"], sides["fortran"])

    records: list[dict] = []
    seen: set[str] = set()
    for group, names in GROUPS.items():
        for name in names:
            if name in best:
                size, rust, fort = best[name]
                records.append(_record(group, name, size, rust, fort))
                seen.add(name)
    for name, (size, rust, fort) in sorted(best.items()):
        if name not in seen:
            records.append(_record("Other", name, size, rust, fort))
    return records


def _record(group: str, name: str, size: str | None, rust: float, fort: float) -> dict:
    return {
        "g": group, "n": name, "sz": size,
        "rust": round(rust, 1), "ft": round(fort, 1),
        "r": round(rust / fort, 3),
    }


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--criterion", default=os.path.join(repo, "target", "criterion"),
                    help="criterion output directory (default: <repo>/target/criterion)")
    ap.add_argument("--out", default=None,
                    help="output HTML path (default: <criterion>/lapack-rs-summary.html)")
    args = ap.parse_args()

    if not os.path.isdir(args.criterion):
        print(f"error: no criterion data at {args.criterion}\n"
              f"run:  LAPACK_BENCH=1 cargo bench -p scirust-lapack --bench fortran_vs_rust",
              file=sys.stderr)
        return 1

    records = collect(args.criterion)
    if not records:
        print(f"error: found no rust/fortran pairs under {args.criterion}", file=sys.stderr)
        return 1

    template_path = os.path.join(here, "bench_report_template.html")
    with open(template_path, encoding="utf-8") as fh:
        template = fh.read()
    html = template.replace("__DATA__", json.dumps(records, ensure_ascii=False))

    out = args.out or os.path.join(args.criterion, "lapack-rs-summary.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)

    under = sum(1 for r in records if r["r"] <= 1.2)
    faster = sum(1 for r in records if r["r"] < 1.0)
    print(f"wrote {out}")
    print(f"  {len(records)} families · {under} within 1.2× · {faster} faster than reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
