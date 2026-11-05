#!/usr/bin/env python3
"""The benchmark catalog of SciPy: the same cases as catalog.rs, on the same inputs. Prints `name<TAB>seconds` lines."""
import sys
import time

import numpy as np
import scipy.cluster.hierarchy as sch
import scipy.fft as sfft
import scipy.integrate as si
import scipy.interpolate as sip
import scipy.linalg as sl
import scipy.ndimage as ndi
import scipy.optimize as so
import scipy.signal as ss
import scipy.sparse as sps
import scipy.sparse.linalg as spl
import scipy.spatial as sp
import scipy.special as spec
import scipy.stats as st


def best(f):
    f()
    t0 = time.perf_counter()
    f()
    one = max(time.perf_counter() - t0, 1e-9)
    reps = int(min(max(0.02 / one, 1), 1000))
    out = float("inf")
    for _ in range(7):
        t = time.perf_counter()
        for _ in range(reps):
            f()
        out = min(out, (time.perf_counter() - t) / reps)
    return out


def signal(n):
    i = np.arange(n)
    return np.sin(0.01 * i) + 0.3 * np.cos(0.37 * i)


def points(n, d):
    return np.array([[((i * 7919 + j * 104729) % 1009) / 1009.0 for j in range(d)] for i in range(n)])


xs = np.arange(1, 100001) * 1e-4 + 0.1
cases = []
cases.append(("special.gammaln 1e5", lambda: spec.gammaln(xs).sum()))
cases.append(("special.erf 1e5", lambda: spec.erf(xs).sum()))
cases.append(("special.jv 1e5", lambda: spec.jv(2.5, xs).sum()))
cases.append(("special.betainc 1e5", lambda: spec.betainc(2.0, 3.0, np.minimum(xs / 11.0, 1.0)).sum()))
cases.append(("stats.norm.cdf 1e5", lambda: st.norm.cdf(xs - 5.0).sum()))
y5 = signal(100000)
cases.append(("fft.dct 1e5", lambda: sfft.dct(y5, 2)))
cases.append(("integrate.quad sin", lambda: si.quad(lambda x: np.sin(x * x) * np.exp(-x), 0.0, 50.0)))
cases.append(("integrate.solve_ivp RK45", lambda: si.solve_ivp(lambda t, y: [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]], (0.0, 40.0), [10.0, 5.0], rtol=1e-8, atol=1e-10)))
a6 = signal(1000000)
cases.append(("signal.lfilter 1e6", lambda: ss.lfilter([0.2, 0.4, 0.3, 0.1], [1.0, -0.5, 0.2], a6)))
a5, k3 = signal(100000), signal(1000)
cases.append(("signal.fftconvolve 1e5x1e3", lambda: ss.fftconvolve(a5, k3)))
cases.append(("signal.butter sos order 8", lambda: ss.butter(8, 0.3, output="sos")))
a4 = signal(20000)
cases.append(("signal.welch 2e4", lambda: ss.welch(a4, 1.0, "hann", 256)))
x2 = np.arange(2000.0)
y2 = signal(2000)
q2 = np.arange(100000) * 0.01995
cases.append(("interpolate.CubicSpline 2000 eval 1e5", lambda: sip.CubicSpline(x2, y2)(q2)))
p500 = points(500, 3)
cases.append(("spatial.pdist 500x3", lambda: sp.distance.pdist(p500)))
p3000, q300 = points(3000, 3), points(300, 3)
cases.append(("spatial.KDTree query 300 of 3000", lambda: sp.KDTree(p3000).query(q300, k=3)))
p300 = points(300, 3)
cases.append(("cluster.linkage ward 300", lambda: sch.linkage(sp.distance.pdist(p300), "ward")))
img = (np.arange(512 * 512) % 97 * 0.1).reshape(512, 512)
cases.append(("ndimage.gaussian_filter 512x512", lambda: ndi.gaussian_filter(img, 2.0)))
cases.append(("ndimage.uniform_filter 512x512", lambda: ndi.uniform_filter(img, 5)))
n = 2000
A = sps.diags([[-1.0] * (n - 1), [4.0] * n, [-1.0] * (n - 1)], [-1, 0, 1], format="csc")
rhs = np.ones(n)
cases.append(("sparse.spsolve tridiagonal 2000", lambda: spl.spsolve(A, rhs)))
cases.append(("sparse.cg tridiagonal 2000", lambda: spl.cg(A, rhs, rtol=1e-10, atol=0)))
cases.append(("optimize.BFGS rosen 10", lambda: so.minimize(so.rosen, [1.3, 0.7, 0.8, 1.9, 1.2, 0.5, 1.1, 0.9, 1.4, 0.6], method="BFGS")))
cases.append(("optimize.brentq", lambda: so.brentq(lambda x: np.cos(x) - x, 0.0, 1.0)))
M = np.fromfunction(lambda i, j: np.where(i == j, 200.0, ((i * 31 + j * 17) % 23) / 23.0 - 0.5), (200, 200))
cases.append(("linalg.expm 200", lambda: sl.expm(M)))

flt = [a for a in sys.argv[1:] if not a.startswith("-")]
for name, f in cases:
    if flt and not any(p in name for p in flt):
        continue
    print(f"{name}\t{best(f):.9f}")
