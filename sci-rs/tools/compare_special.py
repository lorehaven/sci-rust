#!/usr/bin/env python3
"""Compares the scalar special functions of sci-rs with the installed SciPy on dense random inputs and on edge cases (NaN, +-inf,
signed zeros, the boundaries between the branches of the algorithms), and reports for every function the worst relative error and
the number of inputs that differ by more than 1e-13.

    cargo build --release -p scirust-sci --example special_check
    python3 sci-rs/tools/compare_special.py [function ...]

The functions are those of `sci-rs/examples/special_check.rs`. The golden tests of the crate fix a few dozen values per function;
this checks thousands, and is what the ports of the Cephes and Faddeeva routines were verified with (most agree bit for bit).
"""
import math
import os
import subprocess
import sys

import numpy as np
import scipy.special as sp

BINARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "target", "release", "examples", "special_check")


rng = np.random.default_rng(7)
inf, nan = np.inf, np.nan
edge = [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-12, 1e-8, 1e-5, 0.5, 1.0, 2.0, 5.0, 8.0, 10.0, 30.0, 700.0, 710.0, 1e5]
def dense(lo, hi, n, log=False):
    return list(np.exp(rng.uniform(np.log(lo), np.log(hi), n)) if log else rng.uniform(lo, hi, n))
specs = {
 'j0': edge + dense(0,60,3000) + [-v for v in dense(0,60,300)], 'j1': edge + dense(0,60,3000) + [-v for v in dense(0,60,300)],
 'y0': edge + dense(0,60,3000) + [-1.0], 'y1': edge + dense(0,60,3000) + [-1.0],
 'i0': edge + dense(0,30,3000) + dense(30,720,500) + [-v for v in dense(0,20,200)], 'i0e': edge + dense(0,30,3000) + dense(30,1e6,500,True) + [-v for v in dense(0,20,200)],
 'i1': edge + dense(0,30,3000) + dense(30,720,500) + [-v for v in dense(0,20,200)], 'i1e': edge + dense(0,30,3000) + dense(30,1e6,500,True) + [-v for v in dense(0,20,200)],
 'k0': edge + dense(1e-10,30,3000,True) + dense(30,800,300) + [-1.0], 'k0e': edge + dense(1e-10,30,3000,True) + dense(30,1e6,300,True) + [-1.0],
 'k1': edge + dense(1e-10,30,3000,True) + dense(30,800,300) + [-1.0], 'k1e': edge + dense(1e-10,30,3000,True) + dense(30,1e6,300,True) + [-1.0],
 'ndtri': [nan, 0.0, 1.0, -0.1, 1.1, 1e-300, 1e-20, 1e-10, 0.5, 1-1e-16] + dense(0,1,4000) + dense(1e-300,1e-3,1000,True),
 'erfinv': [nan, 0.0, -0.0, 1.0, -1.0, 2.0, 1e-9, 1e-7, 0.5, 1-1e-16] + [s*(1-10.0**-k) for k in range(1,17) for s in (1,-1)] + [s*(1-10.0**-k*m) for k in range(2,16) for m in (2.5,7.1) for s in (1,-1)] + dense(-1,1,4000),
 'erfcinv': [nan, 0.0, 2.0, -1.0, 3.0, 1e-300, 1e-320, 1.0, 1+1e-16] + dense(0,2,4000) + dense(1e-300,1e-3,1000,True),
 'psi': [nan, inf, -inf, 0.0, -0.0, 1.0, 2.0, 10.0, -1.0, -2.5, 1.4616321449683623, 1e17, 1e300] + dense(-30,30,4000) + dense(1,1e6,1000,True),
 'ellipk': [nan, inf, -inf, 0.0, 1.0, 1.5, -1.0, 0.5, 1-1e-16, -1e10] + dense(-5,1,4000),
 'ellipkm1': [nan, inf, 0.0, 1.0, 1.5, -1.0, 1e-20, 1e-300, 2.0] + dense(0,5,2000) + dense(1e-300,1,1000,True),
 'erfcx': edge + [-v for v in edge[3:]] + dense(-30,60,4000) + dense(50,1e8,500,True) + [-26.7,-26.8,-6.1,-6.2,5e7,5e7+1,50.0,50.0000001,-0.0] + dense(-8,8,3000),
 'erfi': edge + [-v for v in edge[3:]] + dense(-27,27,4000) + [26.8328,26.8329,-26.8328,-26.84] + dense(-1,1,2000),
 'dawsn': edge + [-v for v in edge[3:]] + dense(-60,60,4000) + dense(40,1e8,800,True) + [45.0,45.00001,-45.0,-45.00001,5e7,-5e7,0.0099,0.0101] + dense(-1,1,2000),
 'gamma': [nan, inf, -inf, 0.0, -0.0, 1.0, 2.0, 3.0, -1.0, -2.0, 1e-300, -1e-300, 1e-10, -1e-10, 33.0, 34.0, 171.0, 171.62, 171.7, 172.0, -33.5, -34.5, -170.5, -180.5, 1e300, 0.5, 1.5, -0.5] + dense(-40,40,4000) + dense(0,172,2000) + dense(-190,-30,1500) + [k+0.5 for k in range(-30,30)],
 'gammaln': [nan, inf, -inf, 0.0, -0.0, 1.0, 2.0, 3.0, -1.0, -2.0, 1e-300, -1e-300, 1e-10, -1e-10, 33.0, 34.0, 171.0, 171.62, 171.7, 172.0, -33.5, -34.5, -170.5, -180.5, 1e300, 0.5, 1.5, -0.5] + dense(-40,40,4000) + dense(0,1e6,2000,False) + dense(1e-3,1e8,1500,True) + dense(-200,-30,1500) + [1e305, 2.6e305],
 'loggamma': [nan, inf, -inf, 0.0, -0.0, 1.0, 2.0, 3.0, -1.0, -2.0, 1e-300, -1e-300, 1e-10, -1e-10, 33.0, 34.0, 171.0, 171.62, 171.7, 172.0, -33.5, -34.5, -170.5, -180.5, 1e300, 0.5, 1.5, -0.5] + dense(0,40,4000) + dense(0,1e6,1500) + dense(1e-3,1e8,1500,True),
 'sici_si': [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-8, 0.5, 1.0, 3.9999999, 4.0, 4.0000001, 7.99, 8.0, 8.01, 30.0, 1e3, 1e8, 1e9, 1.0000001e9, 1e12, 1e300] + [-v for v in [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-8, 0.5, 1.0, 3.9999999, 4.0, 4.0000001, 7.99, 8.0, 8.01, 30.0, 1e3, 1e8, 1e9, 1.0000001e9, 1e12, 1e300][3:]] + dense(0,12,4000) + dense(-12,0,500) + dense(12,1e7,1000,True),
 'sici_ci': [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-8, 0.5, 1.0, 3.9999999, 4.0, 4.0000001, 7.99, 8.0, 8.01, 30.0, 1e3, 1e8, 1e9, 1.0000001e9, 1e12, 1e300] + [-v for v in [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-8, 0.5, 1.0, 3.9999999, 4.0, 4.0000001, 7.99, 8.0, 8.01, 30.0, 1e3, 1e8, 1e9, 1.0000001e9, 1e12, 1e300][3:]] + dense(0,12,4000) + dense(-12,0,500) + dense(12,1e7,1000,True),
 'ellipe': [nan, inf, -inf, 0.0, 1.0, 1.5, -1.0, 0.5, 1-1e-16, -1e10] + dense(-5,1,4000),
}
_erf_edge = [nan, inf, -inf, 0.0, -0.0, 1e-300, 1e-8, 0.5, 0.999999, 1.0, 1.000001, 5.0, 8.0, 26.0, 26.64, 26.7, 27.3, 30.0]
for _n, _lo, _hi in (('erf', -6, 6), ('erfc', -6, 27), ('ndtr', -40, 40), ('log_ndtr', -40, 40)):
    specs[_n] = _erf_edge + [-v for v in _erf_edge[3:]] + dense(_lo, _hi, 4000) + dense(-30, 30, 1500) + dense(1e-12, 1, 500, True)
specs['log_ndtr'] += [-1.0, -1.0000001, -0.9999999, -1e10, -37.5, -38.5]
specs['spence'] = [nan, inf, 0.0, 1.0, 2.0, 1.5, 0.5, 2.0000001, 1.5000001, 0.4999999, -1.0, 1e-300, 1e300] + dense(0, 10, 4000) + dense(1e-300, 1, 1000, True) + dense(1, 1e12, 1000, True)
_fr = [nan, inf, -inf, 0.0, -0.0, 1e-300, 1.6007, 1.6008, 36974.0, 36975.0, 1e6, 1e10, 1e300]
_fr_all = _fr + [-v for v in _fr[3:]] + dense(-10, 10, 4000) + dense(0, 1e5, 1500, False) + dense(1e-3, 1e8, 1000, True)
specs['fresnel_s'] = specs['fresnel_c'] = _fr_all
_ai = [nan, inf, -inf, 0.0, -0.0, -2.09, -2.0900001, 2.09, 2.0900001, 8.3203353, 8.3203354, 10.0, 10.000001, -10.0, -10.000001, 103.8919, 103.891999, 103.892, 103.893, 200.0, -1e3, 1e3, -1e8]
_ai_all = _ai + dense(-60, 60, 4000) + dense(-2.5, 2.5, 1000) + dense(8, 110, 500)
for _n in ('airy_ai', 'airy_aip', 'airy_bi', 'airy_bip'):
    specs[_n] = _ai_all

_zx = [nan, inf, -inf, 0.0, -0.0, 1.0, 2.0, 3.0, 30.0, 31.0, 50.0, 50.0000001, 127.0, 126.9, 200.0, -1.0, -2.0, -0.005, -0.01, -0.0100001, -0.5, -2.5, -100.5, -170.0, -171.5, -1e10, 1e-300, 0.5, 1.0000001, 10.0, 10.0000001]
specs['zeta'] = _zx + dense(-30, 60, 4000) + dense(1.0001, 130, 1500) + dense(-0.02, 0.02, 500) + [float(k) + 0.5 for k in range(-20, 20)]
specs['zetac'] = specs['zeta']
specs['hurwitz'] = ([(2.0, 1.0), (1.0, 1.0), (0.5, 1.0), (3.0, -2.5), (3.0, -2.0), (2.5, -2.5), (4.0, 0.0), (2.0, 1e9), (2.0, 5e7), (1.5, 1e-10), (nan, 1.0), (2.0, nan), (inf, 2.0), (2.0, inf)]
    + [(float(a), float(b)) for a, b in zip(dense(1.0001, 40, 3000), dense(1e-3, 100, 3000))]
    + [(float(a), float(b)) for a, b in zip(dense(1.0001, 40, 500), dense(-30, 0, 500))] + [(float(k), float(b)) for k in range(2, 20) for b in (-3.5, -0.5, 0.3, 7.0)])

for _kind, _args in (('legendre', [(1,), (2,), (3,), (10,), (50,), (100,), (101,), (500,), (1000,)]),
                     ('hermite', [(1,), (2,), (3,), (10,), (50,), (100,), (101,), (150,), (151,), (152,), (200,), (333,), (500,), (1000,)]),
                     ('laguerre', [(1,), (2,), (3,), (10,), (50,), (100,), (101,), (300,)]),
                     ('genlaguerre', [(5, 0.5), (50, 1.5), (100, -0.5), (20, 3.0)])):
    for _part in ('x', 'w'):
        specs[f'roots_{_kind}_{_part}'] = _args


def compare_roots(name):
    kind, part = name[len('roots_'):].rsplit('_', 1)
    worst = (0.0, ())
    for args in specs[name]:
        inp = f"{name} " + " ".join(repr(float(a)) for a in args) + "\n"
        out = subprocess.run([BINARY], input=inp, capture_output=True, text=True).stdout.strip().split(",")
        got = np.array([float(v) for v in out])
        want = getattr(sp, 'roots_' + kind)(*args)[0 if part == 'x' else 1]
        if part == 'x':
            err = np.max(np.abs(got - want)) / max(np.max(np.abs(want)), 1e-300)   # nodes: against the largest node
        else:
            err = np.max(np.abs(got - want) / np.abs(want))
        worst = max(worst, (float(err), args))
    print(f"{name:22} worst rel err {worst[0]:.2e} at {worst[1]}")


_pairs = lambda xs, ys: [(float(a), float(b)) for a, b in zip(xs, ys)]
_ga = [0.0, 1e-300, 1e-10, 0.01, 0.3, 0.5, 1.0, 1.5, 2.5, 10.0, 19.99, 20.0, 20.01, 50.0, 100.0, 199.9, 200.0, 200.1, 500.0, 1e4, 1e6, 1e10, inf, nan]
_gx = [0.0, 1e-300, 1e-10, 0.01, 0.4, 0.5, 0.51, 1.0, 1.1, 1.2, 2.5, 10.0, 50.0, 200.0, 5e3, 1e6, 1e10, inf, nan]
specs['gammainc'] = [(a, x) for a in _ga for x in _gx] + _pairs(dense(0.01, 30, 3000), dense(0, 60, 3000)) + _pairs(dense(1e-3, 1e3, 3000, True), dense(1e-3, 1e3, 3000, True)) + [(a, a * f) for a in (21.0, 100.0, 250.0, 1000.0, 1e5) for f in (0.7, 0.95, 0.999, 1.0, 1.001, 1.05, 1.3)] + [(-1.0, 1.0), (1.0, -1.0)]
specs['gammaincc'] = specs['gammainc']
_gp = [0.0, 1e-300, 1e-10, 0.1, 0.5, 0.9, 0.9000001, 0.99, 1 - 1e-10, 1.0, -0.1, 1.1, nan]
specs['gammaincinv'] = [(a, p) for a in (0.0, 0.01, 0.1, 0.3, 0.5, 1.0, 2.5, 10.0, 100.0, 499.0, 501.0, 1e4, 1e6, inf, -1.0, nan) for p in _gp] + _pairs(dense(0.01, 50, 3000), dense(0, 1, 3000)) + _pairs(dense(1e-3, 1e4, 1500, True), dense(0, 1, 1500)) + _pairs(dense(0.01, 50, 1000), dense(1e-12, 1e-3, 1000, True))
specs['gammainccinv'] = specs['gammaincinv']

_h = lambda n: [tuple(float(u) for u in row) for row in zip(*n)]
_hx = [0.0, 1e-300, 1e-8, 0.1, 0.5, 0.89, 0.9, 0.91, 0.99, 0.999999, 1.0, 1.0000001, 1.5, -1e-8, -0.3, -0.5, -0.50001, -0.99, -1.0, -1.0001, -1.9, -2.0, -2.0001, -5.0, -50.0, nan, inf, -inf]
_hp = [(1.5, 2.5, 3.5), (0.5, 0.5, 1.0), (1.0, 1.0, 2.0), (2.0, 3.0, 5.0), (-1.0, 2.0, 3.0), (-3.0, 1.5, 2.0), (-3.0, -2.0, -5.0), (1.0, 2.0, -3.0), (2.0, 3.0, 1.0),
       (0.3, 0.7, 1.0), (1.0, 2.0, 3.0), (3.0, 4.0, 2.5), (10.0, 0.5, 3.0), (-30.0, 0.5, 2.5), (50.0, 0.25, 1.5), (0.5, 1.5, 2.0), (1.0, 1.0, 1.0), (2.5, 3.5, 1.0), (1.0, 2.0, 4.0), (0.1, 0.2, 0.3)]
specs['hyp2f1'] = [(a, b, c, x) for (a, b, c) in _hp for x in _hx] + [(float(a), float(b), float(c), float(x)) for a, b, c, x in zip(dense(-6, 10, 3000), dense(-6, 10, 3000), dense(-6, 12, 3000), dense(-3, 0.999, 3000))] + [(float(a), float(b), float(c), float(x)) for a, b, c, x in zip(dense(0.01, 20, 2000), dense(0.01, 20, 2000), dense(0.01, 30, 2000), dense(0, 1, 2000))]

names = sys.argv[1:] or list(specs)
for name in names:
    if name.startswith('roots_'):
        compare_roots(name)
        continue
    xs = [tuple(float(u) for u in v) if isinstance(v, tuple) else float(v) for v in specs[name]]
    inp = "".join(f"{name} " + " ".join(repr(u) for u in (v if isinstance(v, tuple) else (v,))) + "\n" for v in xs)
    out = subprocess.run([BINARY], input=inp, capture_output=True, text=True).stdout.split()
    parts = {'sici': ('si', 'ci'), 'fresnel': ('s', 'c'), 'airy': ('ai', 'aip', 'bi', 'bip')}
    base, _, part = name.partition('_')
    if base in parts and part in parts[base]:
        f = (lambda x, _f=getattr(sp, base), _i=parts[base].index(part): _f(x)[_i])
    else:
        f = sp.zeta if name == 'hurwitz' else getattr(sp, name)
    if len(out) != len(xs):
        sys.exit(f"{name}: the binary printed {len(out)} values for {len(xs)} inputs (is it built? cargo build --release -p scirust-sci --example special_check)")
    worst = (0.0, None, None, None); nbad = 0
    with np.errstate(all='ignore'):
        for x, g in zip(xs, out):
            g = float(g); w = float(f(*x)) if isinstance(x, tuple) else float(f(x))
            if math.isnan(w) and math.isnan(g): continue
            if w == g: continue
            if math.isinf(w) or math.isinf(g) or math.isnan(w) or math.isnan(g):
                nbad += 1; worst = max(worst, (inf, x, w, g)); continue
            err = abs(g - w) / max(abs(w), 1e-300)
            if err > 1e-13: nbad += 1
            worst = max(worst, (err, x, w, g))
    print(f"{name:9} n={len(xs):5} worst rel err {worst[0]:.2e} at x={worst[1]!r}: scipy {worst[2]!r} ours {worst[3]!r}   >1e-13: {nbad}")
