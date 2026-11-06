#!/usr/bin/env python3
"""Compares the scalar special functions of sci-rs with the installed SciPy on dense random inputs and on edge cases (NaN, +-inf,
signed zeros, the boundaries between the branches of the algorithms), and reports for every function the worst relative error and
the number of inputs that differ by more than 1e-13.

    cargo build --release -p sci-rs --example special_check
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
names = sys.argv[1:] or list(specs)
for name in names:
    xs = [float(v) for v in specs[name]]
    inp = "".join(f"{name} {v!r}\n" for v in xs)
    out = subprocess.run([BINARY], input=inp, capture_output=True, text=True).stdout.split()
    f = (lambda x, _i=(0 if name.endswith('_si') else 1): sp.sici(x)[_i]) if name.startswith('sici') else getattr(sp, name)
    worst = (0.0, None, None, None); nbad = 0
    with np.errstate(all='ignore'):
        for x, g in zip(xs, out):
            g = float(g); w = float(f(x))
            if math.isnan(w) and math.isnan(g): continue
            if w == g: continue
            if math.isinf(w) or math.isinf(g) or math.isnan(w) or math.isnan(g):
                nbad += 1; worst = max(worst, (inf, x, w, g)); continue
            err = abs(g - w) / max(abs(w), 1e-300)
            if err > 1e-13: nbad += 1
            worst = max(worst, (err, x, w, g))
    print(f"{name:9} n={len(xs):5} worst rel err {worst[0]:.2e} at x={worst[1]!r}: scipy {worst[2]!r} ours {worst[3]!r}   >1e-13: {nbad}")
