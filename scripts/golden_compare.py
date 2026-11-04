#!/usr/bin/env python3
"""Compares a freshly generated golden file with the committed one: python3 scripts/golden_compare.py COMMITTED FRESH.

What the check is for is to notice that NumPy changed what it does: a different exception, shape, type, a tuple where there
was a list, a case that appeared or went. All of that must be identical, character for character. The *digits* of a floating
point result are not NumPy's alone: they depend on the BLAS and libm it runs on and on the CPU's SIMD dispatch (a PyPI wheel's
OpenBLAS against a distribution's LAPACK, AVX-512 against AVX2), so `inv`, `multivariate_normal` (an SVD) or a float32 sum
differ in the last digits from one machine to the next. Numbers are therefore compared with a tolerance (rel 1e-6, abs 1e-12)
and the cases that differ only within it are listed, not failed. Exit 1 on any other difference.
"""
import math
import re
import sys

NUM = re.compile(r"-?\d+\.\d*(?:[eE][+-]?\d+)?|-?\d+[eE][+-]?\d+")
REL, ABS = 1e-6, 1e-12


def load(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f]


def split(line):
    name, _, value = line.partition("\t")
    return name, value


def main(committed, fresh):
    a, b = load(committed), load(fresh)
    names_a = [split(x)[0] for x in a]
    names_b = [split(x)[0] for x in b]
    if names_a != names_b:
        sa, sb = set(names_a), set(names_b)
        print(f"golden-compare: the cases differ: only in committed {sorted(sa - sb)[:10]}, only in fresh {sorted(sb - sa)[:10]}"
              + ("" if sa != sb else " (same set, other order)"))
        return 1
    bad, tolerated = [], []
    for x, y in zip(a, b):
        if x == y:
            continue
        name, va = split(x)
        _, vb = split(y)
        fa, fb = NUM.findall(va), NUM.findall(vb)
        if NUM.sub("#", va) != NUM.sub("#", vb) or len(fa) != len(fb):
            bad.append((name, va, vb))
            continue
        if all(math.isclose(float(p), float(q), rel_tol=REL, abs_tol=ABS) for p, q in zip(fa, fb)):
            tolerated.append(name)
        else:
            bad.append((name, va, vb))
    if tolerated:
        print(f"golden-compare: {len(tolerated)} case(s) differ in the last digits only (BLAS/libm/CPU), within rel {REL} / abs {ABS}:")
        print("  " + ", ".join(tolerated))
    for name, va, vb in bad[:20]:
        print(f"golden-compare: {name}\n  committed: {va[:200]}\n  fresh:     {vb[:200]}", file=sys.stderr)
    if bad:
        print(f"golden-compare: {len(bad)} case(s) differ beyond the tolerance", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
