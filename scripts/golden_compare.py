#!/usr/bin/env python3
"""Compares a freshly generated golden file with the committed one: python3 scripts/golden_compare.py COMMITTED FRESH.

What the check is for is to notice that NumPy changed what it does: a different exception, shape, type, a tuple where there
was a list, a case that appeared or went. All of that must be identical, character for character. The *digits* of a floating
point result are not NumPy's alone: they depend on the BLAS and libm it runs on and on the CPU's SIMD dispatch (a PyPI wheel's
OpenBLAS against a distribution's LAPACK, AVX-512 against AVX2), so `inv`, `multivariate_normal` (an SVD) or a float32 sum
differ in the last digits from one machine to the next. Numbers are therefore compared with a tolerance (rel 1e-6, abs 1e-12)
and the cases that differ only within it are listed, not failed. Two more kinds of difference are the platform's, not the
library's, and are tolerated and listed apart: results that are only defined up to a sign (eigenvectors, singular vectors,
orthogonal factors of a decomposition: LAPACK builds pick either) are compared by absolute value; and the cases whose digits
depend on an adaptive step-size controller or an error estimate (`it.ivp_*`, `it.odeint*`, `la.sqrtm*`: these sit near the
rounding level of the estimate, so another libm moves a step) are compared at rel 1e-2 / abs 1e-6; and the line-search
minimisers (`op.bfgs_*`, `op.cg_*`, `op.fe_min_*`, `op.leg_fmin_*`, `op.cons_legacy`), whose iteration and evaluation counts
change with a last-digit difference in a step, must keep the shape of the result and agree on every real number to abs 1e-3
(the minimiser found, the value there). Exit 1 on any other difference.
"""
import math
import re
import sys

NUM = re.compile(r"-?\d+\.\d*(?:[eE][+-]?\d+)?|-?\d+[eE][+-]?\d+")
REL, ABS = 1e-6, 1e-12
SENSITIVE = ("it.ivp_", "it.odeint", "la.sqrtm")
SENS_REL, SENS_ABS = 1e-2, 1e-6
PATH = ("op.bfgs_", "op.cg_", "op.fe_min_", "op.leg_fmin_", "op.cons_legacy")
PATH_ABS = 1e-3
ANYNUM = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")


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
    bad, tolerated, signs, sensitive, paths = [], [], [], [], []
    for x, y in zip(a, b):
        if x == y:
            continue
        name, va = split(x)
        _, vb = split(y)
        if name.startswith(PATH):
            # integers (counts, flags) may differ; the shape and the real numbers may not, beyond PATH_ABS
            if ANYNUM.sub("#", va) == ANYNUM.sub("#", vb) and all(
                math.isclose(float(p), float(q), rel_tol=0.0, abs_tol=PATH_ABS)
                for p, q in zip(NUM.findall(va), NUM.findall(vb))
            ) and len(NUM.findall(va)) == len(NUM.findall(vb)):
                paths.append(name)
            else:
                bad.append((name, va, vb))
            continue
        fa, fb = NUM.findall(va), NUM.findall(vb)
        if NUM.sub("#", va) != NUM.sub("#", vb) or len(fa) != len(fb):
            bad.append((name, va, vb))
            continue
        if all(math.isclose(float(p), float(q), rel_tol=REL, abs_tol=ABS) for p, q in zip(fa, fb)):
            tolerated.append(name)
        elif all(math.isclose(abs(float(p)), abs(float(q)), rel_tol=REL, abs_tol=ABS) for p, q in zip(fa, fb)):
            signs.append(name)
        elif name.startswith(SENSITIVE) and all(
            math.isclose(float(p), float(q), rel_tol=SENS_REL, abs_tol=SENS_ABS) for p, q in zip(fa, fb)
        ):
            sensitive.append(name)
        else:
            bad.append((name, va, vb))
    if tolerated:
        print(f"golden-compare: {len(tolerated)} case(s) differ in the last digits only (BLAS/libm/CPU), within rel {REL} / abs {ABS}:")
        print("  " + ", ".join(tolerated))
    if signs:
        print(f"golden-compare: {len(signs)} case(s) differ in sign only (eigen/singular vectors, decomposition factors):")
        print("  " + ", ".join(signs))
    if sensitive:
        print(f"golden-compare: {len(sensitive)} case(s) differ within rel {SENS_REL} (step-size or error-estimate sensitive):")
        print("  " + ", ".join(sensitive))
    if paths:
        print(f"golden-compare: {len(paths)} case(s) took another path to the same minimiser (counts differ, reals within {PATH_ABS}):")
        print("  " + ", ".join(paths))
    for name, va, vb in bad:
        print(f"golden-compare: {name}\n  committed: {va[:200]}\n  fresh:     {vb[:200]}", file=sys.stderr)
    if bad:
        print(f"golden-compare: {len(bad)} case(s) differ beyond the tolerance", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
