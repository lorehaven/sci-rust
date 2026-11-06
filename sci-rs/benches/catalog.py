#!/usr/bin/env python3
"""The benchmark catalog of SciPy: the same cases as catalog.rs, on the same inputs. Prints `name<TAB>seconds` lines."""
import sys
import time

import numpy as np
import scipy.cluster.vq as scv
import scipy.differentiate as dif
import scipy.fftpack as fpk
import scipy.sparse.csgraph as csg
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

# ----------------------------------------------------------------------------------------------------------------------
# The widened catalog: deterministic inputs shared (by formula) with catalog.rs.
# ----------------------------------------------------------------------------------------------------------------------
E3, E4, E5, E6 = 1000, 10000, 100000, 1000000


def tag(n):
    k, m = 0, n
    while m > 1 and m % 10 == 0:
        m //= 10
        k += 1
    return f"1e{k}" if m == 1 and k >= 3 else str(n)


def add(name, f):
    cases.append((name, f))


def lin(n):
    return np.arange(1, n + 1) * (10.0 / n) + 0.1


def samp(n, s):
    i = np.arange(n)
    return np.sin(0.7 * i + s) + 0.5 * np.cos(0.013 * i)


def pos(n, s):
    return samp(n, s) + 3.0


def hashed(n):
    return (np.arange(n, dtype=np.int64) * 2654435761 % 1000) / 1000.0


def rimage(n):
    return hashed(n * n).reshape(n, n)


def binary_image(n):
    return (hashed(n * n) > 0.45).astype(np.float64).reshape(n, n)


def kernel2d(k):
    return (1.0 + (np.arange(k * k) % 5) * 0.25).reshape(k, k)


PRIMES = np.array([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0])


def rpoints(n, d):
    alpha = np.sqrt(PRIMES[:d]) % 1.0
    return ((np.arange(n) + 1.0)[:, None] * alpha[None, :]) % 1.0


def base(i, j):
    return ((i * 31 + j * 17) % 23) / 23.0 - 0.5


def mat(n):
    i, j = np.indices((n, n))
    return np.where(i == j, float(n), base(i, j))


def spd(n):
    i, j = np.indices((n, n))
    return np.where(i == j, float(n), (base(i, j) + base(j, i)) / 2.0)


def tall(m, n):
    i, j = np.indices((m, n))
    return np.where(i == j, float(n), base(i, j))


def rvec(n):
    return 1.0 + (np.arange(n) % 7)


def dom(n, d):
    x = lin(n)
    return {"X": x, "U": x / 11.0, "Z": x + 1.0, "C": x - 5.0}[d]


# special
sp_table = [
    ("gamma", spec.gamma, "X", [E3, E5]),
    ("gammaln", spec.gammaln, "X", [E3, E6]),
    ("loggamma", spec.loggamma, "X", [E5]),
    ("psi", spec.psi, "X", [E5]),
    ("erf", spec.erf, "X", [E3, E6]),
    ("erfc", spec.erfc, "X", [E5]),
    ("erfcx", spec.erfcx, "X", [E5]),
    ("erfi", spec.erfi, "X", [E5]),
    ("erfinv", spec.erfinv, "U", [E5]),
    ("erfcinv", spec.erfcinv, "U", [E5]),
    ("ndtr", spec.ndtr, "X", [E5]),
    ("ndtri", spec.ndtri, "U", [E5]),
    ("log_ndtr", spec.log_ndtr, "X", [E5]),
    ("dawsn", spec.dawsn, "X", [E5]),
    ("expit", spec.expit, "X", [E5]),
    ("logit", spec.logit, "U", [E5]),
    ("exp1", spec.exp1, "X", [E5]),
    ("expi", spec.expi, "X", [E5]),
    ("spence", spec.spence, "X", [E5]),
    ("j0", spec.j0, "X", [E5]),
    ("j1", spec.j1, "X", [E5]),
    ("y0", spec.y0, "X", [E5]),
    ("y1", spec.y1, "X", [E5]),
    ("i0", spec.i0, "X", [E5]),
    ("i0e", spec.i0e, "X", [E5]),
    ("i1", spec.i1, "X", [E5]),
    ("k0", spec.k0, "X", [E5]),
    ("k1", spec.k1, "X", [E5]),
    ("ellipk", spec.ellipk, "U", [E5]),
    ("ellipe", spec.ellipe, "U", [E5]),
    ("zeta", spec.zeta, "Z", [E5]),
    ("zetac", spec.zetac, "Z", [E5]),
    ("airy", lambda x: spec.airy(x)[0], "X", [E5]),
    ("fresnel", lambda x: spec.fresnel(x)[0], "X", [E5]),
    ("sici", lambda x: spec.sici(x)[0], "X", [E5]),
    ("jv(2.5)", lambda x: spec.jv(2.5, x), "X", [E3]),
    ("yv(1.5)", lambda x: spec.yv(1.5, x), "X", [E5]),
    ("iv(2.5)", lambda x: spec.iv(2.5, x), "X", [E5]),
    ("kv(2.5)", lambda x: spec.kv(2.5, x), "X", [E5]),
    ("struve(1.5)", lambda x: spec.struve(1.5, x), "X", [E5]),
    ("gammainc(2.5)", lambda x: spec.gammainc(2.5, x), "X", [E5, E6]),
    ("gammaincc(2.5)", lambda x: spec.gammaincc(2.5, x), "X", [E5]),
    ("gammaincinv(2.5)", lambda x: spec.gammaincinv(2.5, x), "U", [E5]),
    ("betainc(2,3)", lambda x: spec.betainc(2.0, 3.0, x), "U", [E3, E6]),
    ("betaincinv(2,3)", lambda x: spec.betaincinv(2.0, 3.0, x), "U", [E5]),
    ("polygamma(2)", lambda x: spec.polygamma(2, x), "X", [E5]),
    ("hyp1f1(1.5,2.5)", lambda x: spec.hyp1f1(1.5, 2.5, x), "X", [E5]),
    ("hyp2f1(1.5,2.5,3.5)", lambda x: spec.hyp2f1(1.5, 2.5, 3.5, x), "U", [E5]),
    ("voigt_profile(1,0.5)", lambda x: spec.voigt_profile(x, 1.0, 0.5), "X", [E5]),
    ("stdtr(5)", lambda x: spec.stdtr(5.0, x), "X", [E5]),
    ("expn(2)", lambda x: spec.expn(2, x), "X", [E5]),
    ("beta(2.5)", lambda x: spec.beta(2.5, x), "X", [E5]),
]
for name, fn, d, sizes in sp_table:
    for n in sizes:
        add(f"special.{name} {tag(n)}", lambda fn=fn, x=dom(n, d): fn(x).sum())
for n in (100, 1000):
    add(f"special.roots_legendre {n}", lambda n=n: spec.roots_legendre(n))
for n in (100, 500):
    add(f"special.roots_hermite {n}", lambda n=n: spec.roots_hermite(n))
    add(f"special.roots_laguerre {n}", lambda n=n: spec.roots_laguerre(n))
add("special.roots_jacobi 200", lambda: spec.roots_jacobi(200, 0.5, -0.5))
add("special.jn_zeros 200", lambda: spec.jn_zeros(0, 200))
for n in (E5, E6):
    add(f"special.logsumexp {tag(n)}", lambda x=samp(n, 0.0): spec.logsumexp(x))
    add(f"special.softmax {tag(n)}", lambda x=samp(n, 0.0): spec.softmax(x))
add("special.log_softmax 1e5", lambda x=samp(E5, 0.0): spec.log_softmax(x))

# stats: frozen distributions
fz = [
    ("norm.cdf", E3, "C", lambda x: st.norm.cdf(x)),
    ("norm.cdf", E6, "C", lambda x: st.norm.cdf(x)),
    ("norm.pdf", E5, "C", lambda x: st.norm.pdf(x)),
    ("norm.logpdf", E5, "C", lambda x: st.norm.logpdf(x)),
    ("norm.ppf", E5, "U", lambda x: st.norm.ppf(x)),
    ("norm.sf", E5, "C", lambda x: st.norm.sf(x)),
    ("t.pdf(5)", E5, "C", lambda x: st.t.pdf(x, 5.0)),
    ("t.cdf(5)", E5, "C", lambda x: st.t.cdf(x, 5.0)),
    ("t.ppf(5)", E5, "U", lambda x: st.t.ppf(x, 5.0)),
    ("gamma.pdf(2.5)", E5, "X", lambda x: st.gamma.pdf(x, 2.5)),
    ("gamma.cdf(2.5)", E5, "X", lambda x: st.gamma.cdf(x, 2.5)),
    ("gamma.ppf(2.5)", E5, "U", lambda x: st.gamma.ppf(x, 2.5)),
    ("beta.cdf(2,3)", E5, "U", lambda x: st.beta.cdf(x, 2.0, 3.0)),
    ("beta.ppf(2,3)", E5, "U", lambda x: st.beta.ppf(x, 2.0, 3.0)),
    ("chi2.cdf(4)", E5, "X", lambda x: st.chi2.cdf(x, 4.0)),
    ("chi2.ppf(4)", E5, "U", lambda x: st.chi2.ppf(x, 4.0)),
    ("f.cdf(4,6)", E5, "X", lambda x: st.f.cdf(x, 4.0, 6.0)),
    ("lognorm.cdf(0.5)", E5, "X", lambda x: st.lognorm.cdf(x, 0.5)),
    ("weibull_min.cdf(1.5)", E5, "X", lambda x: st.weibull_min.cdf(x, 1.5)),
    ("expon.ppf", E5, "U", lambda x: st.expon.ppf(x)),
    ("logistic.cdf", E5, "C", lambda x: st.logistic.cdf(x)),
    ("laplace.pdf", E5, "C", lambda x: st.laplace.pdf(x)),
]
for name, n, d, fn in fz:
    add(f"stats.{name} {tag(n)}", lambda fn=fn, x=dom(n, d): fn(x).sum())

# stats: descriptive statistics and tests
desc = [
    ("skew", E5, samp, lambda a: st.skew(a)),
    ("skew", E6, samp, lambda a: st.skew(a)),
    ("kurtosis", E5, samp, lambda a: st.kurtosis(a)),
    ("zscore", E5, samp, lambda a: st.zscore(a)),
    ("zscore", E6, samp, lambda a: st.zscore(a)),
    ("rankdata", E5, samp, lambda a: st.rankdata(a)),
    ("iqr", E5, samp, lambda a: st.iqr(a)),
    ("median_abs_deviation", E5, samp, lambda a: st.median_abs_deviation(a)),
    ("gmean", E5, pos, lambda a: st.gmean(a)),
    ("hmean", E5, pos, lambda a: st.hmean(a)),
    ("trim_mean", E5, samp, lambda a: st.trim_mean(a, 0.1)),
    ("sem", E5, samp, lambda a: st.sem(a, ddof=1)),
    ("variation", E5, pos, lambda a: st.variation(a, ddof=0)),
    ("describe", E5, samp, lambda a: st.describe(a, ddof=1, bias=True)),
    ("shapiro", E3, samp, lambda a: st.shapiro(a)),
    ("shapiro", 4000, samp, lambda a: st.shapiro(a)),
    ("normaltest", E5, samp, lambda a: st.normaltest(a)),
    ("jarque_bera", E5, samp, lambda a: st.jarque_bera(a)),
    ("boxcox", E4, pos, lambda a: st.boxcox(a)),
    ("yeojohnson", E4, samp, lambda a: st.yeojohnson(a)),
    ("sigmaclip", E5, samp, lambda a: st.sigmaclip(a, 4.0, 4.0)),
    ("ecdf", E5, samp, lambda a: st.ecdf(a)),
    ("ttest_1samp", E5, samp, lambda a: st.ttest_1samp(a, 0.1)),
    ("ks_1samp", E5, samp, lambda a: st.ks_1samp(a, st.norm.cdf)),
    ("theilslopes", E3, samp, lambda a: st.theilslopes(a, alpha=0.95)),
    ("siegelslopes", E3, samp, lambda a: st.siegelslopes(a)),
]
for name, n, gen, fn in desc:
    add(f"stats.{name} {tag(n)}", lambda fn=fn, a=gen(n, 0.0): fn(a))
test2 = [
    ("ttest_ind", E5, lambda a, b: st.ttest_ind(a, b, equal_var=True)),
    ("ttest_ind welch", E5, lambda a, b: st.ttest_ind(a, b, equal_var=False)),
    ("ttest_rel", E5, lambda a, b: st.ttest_rel(a, b)),
    ("mannwhitneyu", E5, lambda a, b: st.mannwhitneyu(a, b, use_continuity=True)),
    ("wilcoxon", E3, lambda a, b: st.wilcoxon(a, b)),
    ("ks_2samp", E5, lambda a, b: st.ks_2samp(a, b)),
    ("pearsonr", E5, lambda a, b: st.pearsonr(a, b)),
    ("spearmanr", E5, lambda a, b: st.spearmanr(a, b)),
    ("kendalltau", 2000, lambda a, b: st.kendalltau(a, b)),
    ("linregress", E5, lambda a, b: st.linregress(a, b)),
    ("mood", E4, lambda a, b: st.mood(a, b)),
    ("ranksums", E5, lambda a, b: st.ranksums(a, b)),
    ("wasserstein_distance", E5, lambda a, b: st.wasserstein_distance(a, b)),
    ("energy_distance", E5, lambda a, b: st.energy_distance(a, b)),
]
for name, n, fn in test2:
    add(f"stats.{name} {tag(n)}", lambda fn=fn, a=samp(n, 0.0), b=samp(n, 1.3): fn(a, b))
g3 = (samp(E4, 0.0), samp(E4, 1.3), samp(E4, 2.6))
add("stats.kruskal 1e4", lambda: st.kruskal(*g3))
add("stats.f_oneway 1e4", lambda: st.f_oneway(*g3))
add("stats.bartlett 1e4", lambda: st.bartlett(*g3))
add("stats.levene 1e4", lambda: st.levene(*g3, center="median"))
g3s = (samp(E3, 0.0), samp(E3, 1.3), samp(E3, 2.6))
add("stats.tukey_hsd 1e3", lambda: st.tukey_hsd(*g3s))
add("stats.binned_statistic 1e5", lambda x=samp(E5, 0.0), v=samp(E5, 1.3): st.binned_statistic(x, v, "mean", bins=20))
add("stats.gaussian_kde 1000", lambda d=samp(E3, 0.0), q=lin(E3) / 5.0 - 1.0: st.gaussian_kde(d)(q))
add(
    "stats.gaussian_kde 500x2",
    lambda d=np.vstack([samp(500, 0.0), samp(500, 1.3)]), q=np.vstack([lin(500) / 5.0 - 1.0, lin(500) / 8.0 - 0.5]): st.gaussian_kde(d)(q),
)

# linalg
for n in (50, 200, 500):
    add(f"linalg.solve {n}", lambda a=mat(n), b=rvec(n): sl.solve(a, b))
    add(f"linalg.inv {n}", lambda a=mat(n): sl.inv(a))
for n in (200, 500):
    add(f"linalg.solve pos {n}", lambda a=spd(n), b=rvec(n): sl.solve(a, b, assume_a="pos"))
    add(f"linalg.det {n}", lambda a=mat(n): sl.det(a))
    add(f"linalg.lu_factor {n}", lambda a=mat(n): sl.lu_factor(a))
    add(f"linalg.cholesky {n}", lambda a=spd(n): sl.cholesky(a))
    add(f"linalg.qr {n}", lambda a=mat(n): sl.qr(a, mode="economic"))
    add(f"linalg.svdvals {n}", lambda a=mat(n): sl.svdvals(a))
    add(f"linalg.eigh {n}", lambda a=spd(n): sl.eigh(a))
    add(f"linalg.eigvalsh {n}", lambda a=spd(n): sl.eigvalsh(a))
    add(f"linalg.norm {n}", lambda a=mat(n): sl.norm(a))
for n in (50, 200, 500):
    add(f"linalg.svd {n}", lambda a=mat(n): sl.svd(a))
for n in (50, 200):
    add(f"linalg.eig {n}", lambda a=mat(n): sl.eig(a))
add("linalg.eigvals 200", lambda a=mat(200): sl.eigvals(a))
add("linalg.pinv 200", lambda a=mat(200): sl.pinv(a))
add("linalg.null_space 200", lambda a=mat(200): sl.null_space(a))
add("linalg.schur 200", lambda a=mat(200): sl.schur(a))
add("linalg.hessenberg 200", lambda a=mat(200): sl.hessenberg(a, calc_q=True))
add("linalg.polar 200", lambda a=mat(200): sl.polar(a))
add("linalg.lstsq 400x200", lambda a=tall(400, 200), b=rvec(400): sl.lstsq(a, b))
add("linalg.solve_triangular 500", lambda a=mat(500), b=rvec(500): sl.solve_triangular(a, b, lower=True))
for n in (100, 200):
    add(f"linalg.sqrtm {n}", lambda a=mat(n): sl.sqrtm(a))
add("linalg.logm 100", lambda a=mat(100): sl.logm(a))
add("linalg.expm 50", lambda a=mat(50): sl.expm(a))
add("linalg.expm 500", lambda a=mat(500): sl.expm(a))
add("linalg.sinm 100", lambda a=mat(100): sl.sinm(a))
add("linalg.solve_sylvester 100", lambda a=mat(100), b=mat(100), q=spd(100): sl.solve_sylvester(a, b, q))
add("linalg.solve_continuous_lyapunov 100", lambda a=mat(100), q=spd(100): sl.solve_continuous_lyapunov(a, q))
_i, _j = np.indices((100, 100))
_ad = np.where(_i == _j, 0.5, base(_i, _j) / 200.0)
add("linalg.solve_discrete_lyapunov 100", lambda a=_ad, q=spd(100): sl.solve_discrete_lyapunov(a, q))
for n in (E3, 5000):
    _k = np.arange(n)
    _c = np.where(_k == 0, 4.0, 1.0 / ((1 + _k) * (1 + _k)))
    add(f"linalg.solve_toeplitz {n}", lambda c=_c, b=rvec(n): sl.solve_toeplitz(c, b))
for n in (E3, E5):
    _ab = np.full((3, n), -1.0)
    _ab[1] = 4.0
    add(f"linalg.solve_banded {tag(n)}", lambda ab=_ab, b=rvec(n): sl.solve_banded((1, 1), ab, b))

# fft
for n in (E3, 10007, E5, E6):
    add(f"fft.fft {tag(n)}", lambda y=signal(n): sfft.fft(y))
for n in (E3, E5, E6):
    add(f"fft.rfft {tag(n)}", lambda y=signal(n): sfft.rfft(y))
_y = signal(E5)
add("fft.ifft 1e5", lambda s=sfft.fft(_y): sfft.ifft(s))
add("fft.irfft 1e5", lambda s=sfft.rfft(_y): sfft.irfft(s))
for n in (256, 512, 1024):
    add(f"fft.fft2 {n}x{n}", lambda v=signal(n * n).reshape(n, n): sfft.fft2(v))
    add(f"fft.rfft2 {n}x{n}", lambda v=signal(n * n).reshape(n, n): sfft.rfft2(v))
add("fft.fftn 64x64x64", lambda v=signal(64**3).reshape(64, 64, 64): sfft.fftn(v))
for ty, n in ((2, E3), (2, E6), (1, E5), (3, E5), (4, E5)):
    add(f"fft.dct type{ty} {tag(n)}", lambda y=signal(n), ty=ty: sfft.dct(y, ty))
add("fft.dst type2 1e5", lambda y=signal(E5): sfft.dst(y, 2))
add("fft.idct type2 1e5", lambda y=signal(E5): sfft.idct(y, 2))
add("fft.dctn 512x512", lambda v=signal(512 * 512).reshape(512, 512): sfft.dctn(v, type=2))
add("fft.fht 1e4", lambda y=signal(E4): sfft.fht(y, 0.01, 0.5, offset=0.0, bias=0.0))

# fftpack
_tau = 2 * np.pi
for n in (E5, E6):
    add(f"fftpack.rfft {tag(n)}", lambda y=signal(n): fpk.rfft(y))
add("fftpack.irfft 1e5", lambda s=fpk.rfft(signal(E5)): fpk.irfft(s))
add("fftpack.fft 1e5", lambda y=signal(E5): fpk.fft(y))
add("fftpack.dct 1e5", lambda y=signal(E5): fpk.dct(y, 2))
add("fftpack.dst 1e5", lambda y=signal(E5): fpk.dst(y, 2))
add("fftpack.diff 1e5", lambda y=signal(E5): fpk.diff(y, 1, _tau))
add("fftpack.hilbert 1e5", lambda y=signal(E5): fpk.hilbert(y))
add("fftpack.tilbert 1e5", lambda y=signal(E5): fpk.tilbert(y, 1.0, _tau))
add("fftpack.cs_diff 1e5", lambda y=signal(E5): fpk.cs_diff(y, 1.0, 2.0, _tau))
add("fftpack.shift 1e5", lambda y=signal(E5): fpk.shift(y, 0.5, _tau))

# differentiate
add("differentiate.derivative sin 1", lambda: dif.derivative(lambda x: np.sin(x * x) * np.exp(x), 0.7))
add("differentiate.derivative sin 1e3", lambda xs=lin(E3): dif.derivative(lambda t: np.sin(t * t) * np.exp(t), xs))


def _jf(x):
    s = x.sum(axis=0)
    return np.sin(x * s) + x * x


def _hf(x):
    return sum(np.sin(x[i] * (i + 1)) * np.exp(x[(i + 1) % 4]) for i in range(4))


add("differentiate.jacobian 5", lambda x0=np.array([0.3, 0.5, 0.7, 0.9, 1.1]): dif.jacobian(_jf, x0))
add("differentiate.hessian 4", lambda x0=np.array([0.3, 0.5, 0.7, 0.9]): dif.hessian(_hf, x0))

# integrate
add("integrate.quad oscillatory", lambda: si.quad(lambda x: np.cos(50.0 * x) * np.exp(-x), 0.0, 10.0))
add("integrate.dblquad exp", lambda: si.dblquad(lambda y, x: np.exp(-x * y) * np.sin(x + y), 0.0, 1.0, lambda x: 0.0, lambda x: x))
add("integrate.fixed_quad 100", lambda: si.fixed_quad(lambda x: np.sin(3.0 * x) * np.exp(x), 0.0, 2.0, n=100))
add(
    "integrate.quad_vec 3",
    lambda: si.quad_vec(lambda x: np.array([np.sin(x), np.cos(2.0 * x), np.exp(x) * np.exp(-x * x)]), 0.0, 5.0, epsabs=1e-200, epsrel=1e-8, limit=10000),
)
add("integrate.tanhsinh exp", lambda: si.tanhsinh(lambda x: np.exp(-x * x) * np.cos(x), 0.0, 6.0, rtol=1e-12, maxlevel=10))
for n in (E5, E6):
    add(f"integrate.trapezoid {tag(n)}", lambda y=signal(n): si.trapezoid(y, dx=1e-3))
    add(f"integrate.simpson {tag(n)}", lambda y=signal(n): si.simpson(y, dx=1e-3))
    add(f"integrate.cumulative_trapezoid {tag(n)}", lambda y=signal(n): si.cumulative_trapezoid(y, dx=1e-3, initial=0))
add("integrate.romb 65537", lambda y=signal(65537): si.romb(y, dx=1e-3))
_lv = lambda t, y: [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]]
add("integrate.solve_ivp RK23", lambda: si.solve_ivp(_lv, (0.0, 40.0), [10.0, 5.0], method="RK23", rtol=1e-6, atol=1e-8))
add("integrate.solve_ivp DOP853", lambda: si.solve_ivp(_lv, (0.0, 40.0), [10.0, 5.0], method="DOP853", rtol=1e-10, atol=1e-12))
for _m in ("Radau", "BDF"):
    add(
        f"integrate.solve_ivp {_m} vdp",
        lambda _m=_m: si.solve_ivp(lambda t, y: [y[1], 20.0 * (1.0 - y[0] * y[0]) * y[1] - y[0]], (0.0, 40.0), [2.0, 0.0], method=_m, rtol=1e-6, atol=1e-8),
    )
add(
    "integrate.odeint 200",
    lambda t=np.arange(200) * 0.2: si.odeint(lambda y, t: [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]], [10.0, 5.0], t, rtol=1e-8, atol=1e-10),
)

# signal
_b = [0.2, 0.4, 0.3, 0.1]
_den = [1.0, -0.5, 0.2]
_sos = ss.butter(8, 0.3, output="sos")
for n in (E3, E5):
    add(f"signal.lfilter {tag(n)}", lambda a=signal(n): ss.lfilter(_b, _den, a))
add("signal.filtfilt 1e5", lambda a=signal(E5): ss.filtfilt(_b, _den, a))
add("signal.sosfilt 1e5", lambda a=signal(E5): ss.sosfilt(_sos, a))
add("signal.sosfiltfilt 1e5", lambda a=signal(E5): ss.sosfiltfilt(_sos, a))
add("signal.convolve 1e4x1e2", lambda a=signal(E4), k=signal(100): ss.convolve(a, k))
add("signal.correlate 1e4x1e2", lambda a=signal(E4), k=signal(100): ss.correlate(a, k))
add("signal.fftconvolve 1e3x1e2", lambda a=signal(E3), k=signal(100): ss.fftconvolve(a, k))
add("signal.oaconvolve 1e6x1e3", lambda a=signal(E6), k=signal(E3): ss.oaconvolve(a, k))
for n in (128, 512):
    add(
        f"signal.convolve2d {n}x{n}",
        lambda img=rimage(n), k=np.broadcast_to(1.0 + np.arange(5) * 0.25, (5, 5)).copy(): ss.convolve2d(img, k, "full", "fill", 0.0),
    )
add("signal.medfilt2d 256x256", lambda img=rimage(256): ss.medfilt2d(img, 5))
add("signal.medfilt 1e5", lambda a=signal(E5): ss.medfilt(a, 11))
add("signal.savgol_filter 1e5", lambda a=signal(E5): ss.savgol_filter(a, 21, 3))
add("signal.wiener 1e4", lambda a=signal(E4): ss.wiener(a, 11))
add("signal.detrend 1e5", lambda a=signal(E5): ss.detrend(a))
add("signal.hilbert 1e5", lambda a=signal(E5): ss.hilbert(a))
add("signal.resample 1e5", lambda a=signal(E5): ss.resample(a, 50000))
add("signal.resample_poly 1e4", lambda a=signal(E4): ss.resample_poly(a, 3, 2))
add("signal.decimate 1e5", lambda a=signal(E5): ss.decimate(a, 4))
add("signal.upfirdn 1e4", lambda a=signal(E4), h=signal(31): ss.upfirdn(h, a, 3, 2))
for n in (101, 1001):
    add(f"signal.firwin {n}", lambda n=n: ss.firwin(n, 0.3))
add("signal.remez 101", lambda: ss.remez(101, [0.0, 0.2, 0.3, 0.5], [1.0, 0.0]))
add("signal.cheby1 sos order 8", lambda: ss.cheby1(8, 1.0, 0.3, output="sos"))
add("signal.cheby2 sos order 8", lambda: ss.cheby2(8, 40.0, 0.3, output="sos"))
add("signal.ellip sos order 8", lambda: ss.ellip(8, 1.0, 40.0, 0.3, output="sos"))
add("signal.bessel sos order 8", lambda: ss.bessel(8, 0.3, output="sos", norm="phase"))
add("signal.butter ba order 8", lambda: ss.butter(8, 0.3))
add("signal.butter bandpass sos order 4", lambda: ss.butter(4, [0.2, 0.4], btype="bandpass", output="sos"))
add("signal.freqz 8192", lambda: ss.freqz(_b, _den, worN=8192))
add("signal.sosfreqz 8192", lambda: ss.sosfreqz(_sos, worN=8192))
add("signal.welch 1e6", lambda a=signal(E6): ss.welch(a, 1.0, "hann", 1024))
add("signal.periodogram 1e5", lambda a=signal(E5): ss.periodogram(a, 1.0))
add("signal.spectrogram 1e5", lambda a=signal(E5): ss.spectrogram(a, 1.0, "hann", 256, 128))
add("signal.csd 1e5", lambda x=signal(E5), y=samp(E5, 1.3): ss.csd(x, y, 1.0, "hann", 256))
add("signal.coherence 1e5", lambda x=signal(E5), y=samp(E5, 1.3): ss.coherence(x, y, 1.0, "hann", 256))
add("signal.find_peaks 1e5", lambda a=samp(E5, 0.0): ss.find_peaks(a, height=0.5, distance=5))

# ndimage
for sz in (128, 1024):
    add(f"ndimage.gaussian_filter {sz}x{sz}", lambda img=rimage(sz): ndi.gaussian_filter(img, 2.0))
add("ndimage.uniform_filter 1024x1024", lambda img=rimage(1024): ndi.uniform_filter(img, 5))
add("ndimage.gaussian_filter1d 512x512", lambda img=rimage(512): ndi.gaussian_filter1d(img, 3.0, axis=-1))
add(
    "ndimage.correlate1d 512x512",
    lambda img=rimage(512), w=np.array([0.1, 0.2, 0.4, 0.2, 0.1, 0.05, 0.05, 0.1, 0.1]): ndi.correlate1d(img, w, axis=-1),
)
add("ndimage.sobel 512x512", lambda img=rimage(512): ndi.sobel(img, axis=0))
add("ndimage.laplace 512x512", lambda img=rimage(512): ndi.laplace(img))
add("ndimage.prewitt 512x512", lambda img=rimage(512): ndi.prewitt(img, axis=1))
add("ndimage.maximum_filter 512x512", lambda img=rimage(512): ndi.maximum_filter(img, size=5))
add("ndimage.minimum_filter 512x512", lambda img=rimage(512): ndi.minimum_filter(img, size=5))
for sz, k in ((128, 3), (512, 3), (256, 5)):
    add(f"ndimage.median_filter {sz}x{sz} k{k}", lambda img=rimage(sz), k=k: ndi.median_filter(img, size=k))
add("ndimage.rank_filter 256x256", lambda img=rimage(256): ndi.rank_filter(img, 12, size=5))
add("ndimage.percentile_filter 256x256", lambda img=rimage(256): ndi.percentile_filter(img, 30.0, size=5))
add("ndimage.gaussian_laplace 256x256", lambda img=rimage(256): ndi.gaussian_laplace(img, 2.0))
add("ndimage.gaussian_gradient_magnitude 256x256", lambda img=rimage(256): ndi.gaussian_gradient_magnitude(img, 2.0))
add("ndimage.convolve 256x256", lambda img=rimage(256), w=kernel2d(5): ndi.convolve(img, w))
add("ndimage.correlate 256x256", lambda img=rimage(256), w=kernel2d(5): ndi.correlate(img, w))
add("ndimage.grey_erosion 256x256", lambda img=rimage(256): ndi.grey_erosion(img, size=(5, 5)))
add("ndimage.grey_opening 256x256", lambda img=rimage(256): ndi.grey_opening(img, size=(5, 5)))
add("ndimage.morphological_gradient 256x256", lambda img=rimage(256): ndi.morphological_gradient(img, size=(3, 3)))
add("ndimage.white_tophat 256x256", lambda img=rimage(256): ndi.white_tophat(img, size=(5, 5)))
add("ndimage.zoom 128x128 x2", lambda img=rimage(128): ndi.zoom(img, 2))
add("ndimage.zoom order1 256x256 x2", lambda img=rimage(256): ndi.zoom(img, 2, order=1))
add("ndimage.rotate 128x128", lambda img=rimage(128): ndi.rotate(img, 15.0))
add("ndimage.shift 256x256", lambda img=rimage(256): ndi.shift(img, (2.5, -1.5)))
add(
    "ndimage.affine_transform 256x256",
    lambda img=rimage(256): ndi.affine_transform(img, np.array([[0.9, 0.1], [-0.1, 0.9]]), offset=[1.0, 2.0]),
)
add("ndimage.spline_filter 256x256", lambda img=rimage(256): ndi.spline_filter(img, order=3, mode="mirror"))
_m = 20000
_k = np.arange(_m)
_coords = np.stack([((_k * 37) % 997) / 997.0 * 127.0, ((_k * 91) % 991) / 991.0 * 127.0])
add("ndimage.map_coordinates 128x128 2e4", lambda img=rimage(128), c=_coords: ndi.map_coordinates(img, c))
add("ndimage.label 512x512", lambda b=binary_image(512): ndi.label(b))
add("ndimage.binary_erosion 512x512", lambda b=binary_image(512).astype(bool): ndi.binary_erosion(b))
add("ndimage.binary_dilation 512x512", lambda b=binary_image(512).astype(bool): ndi.binary_dilation(b))
add("ndimage.binary_opening 512x512", lambda b=binary_image(512).astype(bool): ndi.binary_opening(b))
add("ndimage.binary_fill_holes 256x256", lambda b=binary_image(256).astype(bool): ndi.binary_fill_holes(b))
add("ndimage.distance_transform_edt 128x128", lambda b=binary_image(128).astype(bool): ndi.distance_transform_edt(b))
_lab, _cnt = ndi.label(binary_image(256))
add(
    "ndimage.sum_labels 256x256",
    lambda img=rimage(256), lab=_lab, idx=np.arange(1, min(_cnt, 500) + 1): ndi.sum_labels(img, lab, idx),
)

# spatial
for _n, _m in (
    ("sqeuclidean", "sqeuclidean"),
    ("cityblock", "cityblock"),
    ("chebyshev", "chebyshev"),
    ("cosine", "cosine"),
    ("correlation", "correlation"),
):
    add(f"spatial.pdist {_n} 1000x10", lambda p=rpoints(1000, 10), _m=_m: sp.distance.pdist(p, _m))
add("spatial.pdist minkowski3 1000x10", lambda p=rpoints(1000, 10): sp.distance.pdist(p, "minkowski", p=3.0))
add("spatial.pdist euclidean 2000x3", lambda p=rpoints(2000, 3): sp.distance.pdist(p))
add("spatial.cdist euclidean 500x400", lambda a=rpoints(500, 3), b=rpoints(400, 3): sp.distance.cdist(a, b))
add("spatial.cdist cityblock 1000x800", lambda a=rpoints(1000, 10), b=rpoints(800, 10): sp.distance.cdist(a, b, "cityblock"))
add("spatial.distance_matrix 500x400", lambda a=rpoints(500, 3), b=rpoints(400, 3): sp.distance_matrix(a, b, p=2.0))
add("spatial.squareform 1000", lambda y=sp.distance.pdist(rpoints(E3, 3)): sp.distance.squareform(y))
add("spatial.procrustes 1000x3", lambda a=rpoints(E3, 3), b=rpoints(E3, 3)[::-1].copy(): sp.procrustes(a, b))
add("spatial.KDTree build 1e4", lambda p=rpoints(E4, 3): sp.KDTree(p))
add("spatial.KDTree query 1e4 of 1e4", lambda t=sp.KDTree(rpoints(E4, 3)), q=rpoints(E4, 3)[::-1].copy(): t.query(q, k=5))
add("spatial.KDTree query_ball_point 1e3 of 1e4", lambda t=sp.KDTree(rpoints(E4, 3)), q=rpoints(E3, 3): t.query_ball_point(q, r=0.05))
add("spatial.KDTree query_pairs 2000", lambda t=sp.KDTree(rpoints(2000, 3)): t.query_pairs(0.05))
add(
    "spatial.KDTree count_neighbors 2000",
    lambda t1=sp.KDTree(rpoints(2000, 3)), t2=sp.KDTree(rpoints(1500, 3)[::-1].copy()): t1.count_neighbors(t2, 0.05),
)
for _n in (200, 2000):
    add(f"spatial.Delaunay {_n}", lambda p=rpoints(_n, 2): sp.Delaunay(p))
add("spatial.Voronoi 1000", lambda p=rpoints(1000, 2): sp.Voronoi(p))
for _n in (E4, E5):
    add(f"spatial.ConvexHull {tag(_n)}", lambda p=rpoints(_n, 2): sp.ConvexHull(p))

# cluster
for _n in ("single", "complete", "average", "ward", "centroid"):
    add(f"cluster.linkage {_n} 1000", lambda y=sp.distance.pdist(rpoints(1000, 3)), _n=_n: sch.linkage(y, _n))
_z = sch.linkage(sp.distance.pdist(rpoints(500, 3)), "average")
add("cluster.fcluster maxclust 500", lambda z=_z: sch.fcluster(z, 8, "maxclust"))
add("cluster.cophenet 500", lambda z=_z: sch.cophenet(z))
add("cluster.leaves_list 500", lambda z=_z: sch.leaves_list(z))
_y200 = sp.distance.pdist(rpoints(200, 3))
add("cluster.optimal_leaf_ordering 200", lambda z=sch.linkage(_y200, "average"), y=_y200: sch.optimal_leaf_ordering(z, y))
_d = rpoints(E4, 3)
add("cluster.kmeans2 1e4", lambda d=_d, g=_d[:8].copy(): scv.kmeans2(d, g, iter=10, minit="matrix"))
add("cluster.kmeans 1e4", lambda d=_d, g=_d[:8].copy(): scv.kmeans(d, g, thresh=1e-5))
add("cluster.vq 1e5", lambda o=rpoints(E5, 3), b=rpoints(16, 3): scv.vq(o, b))
add("cluster.whiten 1e5", lambda o=rpoints(E5, 3): scv.whiten(o))

# interpolate
_ramp = lambda n: np.arange(n) * 1.0
_q = lambda n, hi: np.arange(n) * (hi / n)
add("interpolate.CubicSpline construct 1e5", lambda x=_ramp(E5), y=signal(E5): sip.CubicSpline(x, y))
add("interpolate.CubicSpline eval 1e6", lambda cs=sip.CubicSpline(_ramp(E4), signal(E4)), q=_q(E6, 9999.0): cs(q))
add("interpolate.pchip construct 1e5", lambda x=_ramp(E5), y=signal(E5): sip.PchipInterpolator(x, y))
add("interpolate.akima construct 1e5", lambda x=_ramp(E5), y=signal(E5): sip.Akima1DInterpolator(x, y))
add("interpolate.make_interp_spline 1000", lambda x=_ramp(1000), y=signal(1000): sip.make_interp_spline(x, y, k=3))
add("interpolate.BSpline eval 1e5", lambda bs=sip.make_interp_spline(_ramp(1000), signal(1000), k=3), q=_q(E5, 999.0): bs(q))
add("interpolate.splrep 1000", lambda x=_ramp(1000), y=signal(1000): sip.splrep(x, y, k=3, s=0.0))
add("interpolate.splev 1e5", lambda tck=sip.splrep(_ramp(1000), signal(1000), k=3, s=0.0), q=_q(E5, 999.0): sip.splev(q, tck))
add("interpolate.UnivariateSpline 500", lambda x=_ramp(500), y=signal(500): sip.UnivariateSpline(x, y, k=3, s=0.2))
add("interpolate.make_smoothing_spline 300", lambda x=_ramp(300), y=signal(300): sip.make_smoothing_spline(x, y, lam=1.0))
add("interpolate.interp1d linear eval 1e6", lambda f=sip.interp1d(_ramp(E5), signal(E5), kind="linear"), q=_q(E6, 99999.0): f(q))
add("interpolate.interp1d cubic 1000 eval 1e5", lambda x=_ramp(1000), y=signal(1000), q=_q(E5, 999.0): sip.interp1d(x, y, kind="cubic")(q))
_xi = np.cos(np.pi * np.arange(200) / 199)
add(
    "interpolate.BarycentricInterpolator 200",
    lambda xi=_xi, yi=np.exp(_xi) * np.sin(3.0 * _xi), q=_q(E4, 1.0): sip.BarycentricInterpolator(xi, yi)(q),
)
_g = np.arange(50) / 49.0
_X, _Y, _Z = np.meshgrid(_g, _g, _g, indexing="ij")
_vals = np.sin(_X) + np.cos(_Y * _Z)
_kk = np.arange(E5)
_pts = np.stack([((_kk * 37) % 997) / 997.0, ((_kk * 91) % 991) / 991.0, ((_kk * 53) % 983) / 983.0], axis=1)
for _name in ("linear", "nearest"):
    add(
        f"interpolate.RegularGridInterpolator {_name} 50^3 eval 1e5",
        lambda f=sip.RegularGridInterpolator((_g, _g, _g), _vals, method=_name), p=_pts: f(p),
    )
_sp2 = rpoints(2000, 2)
_sv2 = np.sin(3.0 * _sp2[:, 0]) + np.cos(2.0 * _sp2[:, 1])
_sq = 0.1 + 0.8 * rpoints(E4, 2)
add("interpolate.griddata linear 2000 eval 1e4", lambda p=_sp2, v=_sv2, q=_sq: sip.griddata(p, v, q, method="linear"))
add("interpolate.griddata nearest 2000 eval 1e4", lambda p=_sp2, v=_sv2, q=_sq: sip.griddata(p, v, q, method="nearest"))
add("interpolate.LinearNDInterpolator 2000 eval 1e4", lambda p=_sp2, v=_sv2, q=_sq: sip.LinearNDInterpolator(p, v)(q))
for _n in (500, 2000):
    _p = rpoints(_n, 2)
    _v = np.sin(3.0 * _p[:, 0]) + np.cos(2.0 * _p[:, 1])
    add(f"interpolate.RBFInterpolator {_n} eval 1e4", lambda p=_p, v=_v, q=_sq: sip.RBFInterpolator(p, v)(q))
add(
    "interpolate.RectBivariateSpline 60x60 grid 120x120",
    lambda x=_ramp(60), z=np.sin(np.arange(60) * 0.05)[:, None] * np.cos(np.arange(60) * 0.03)[None, :], xs=_q(120, 59.0): sip.RectBivariateSpline(x, x, z, kx=3, ky=3)(xs, xs),
)

# optimize
_x10 = [1.3, 0.7, 0.8, 1.9, 1.2, 0.5, 1.1, 0.9, 1.4, 0.6]
add("optimize.BFGS rosen_der 10", lambda: so.minimize(so.rosen, _x10, jac=so.rosen_der, method="BFGS"))
add("optimize.CG rosen 10", lambda: so.minimize(so.rosen, _x10, method="CG"))
add("optimize.L-BFGS-B rosen 10", lambda: so.minimize(so.rosen, _x10, method="L-BFGS-B"))
add("optimize.Nelder-Mead rosen 5", lambda: so.minimize(so.rosen, _x10[:5], method="Nelder-Mead"))
add("optimize.Powell rosen 5", lambda: so.minimize(so.rosen, _x10[:5], method="Powell"))
_f = lambda x: np.cos(x) - x
add("optimize.brenth", lambda: so.brenth(_f, 0.0, 1.0))
add("optimize.bisect", lambda: so.bisect(_f, 0.0, 1.0))
add("optimize.ridder", lambda: so.ridder(_f, 0.0, 1.0))
add("optimize.newton", lambda: so.newton(lambda x: np.cos(x) - x, 0.5, fprime=lambda x: -np.sin(x) - 1.0))
add("optimize.fminbound", lambda: so.fminbound(lambda x: (x - 1.5) ** 2 * np.cos(x + 2.0) + np.sin(x), 0.0, 4.0))
add("optimize.minimize_scalar brent", lambda: so.minimize_scalar(lambda x: (x - 1.5) ** 2 + np.sin(x), method="brent"))
for _n in (10, 50):
    add(
        f"optimize.root hybr {_n}",
        lambda x0=np.full(_n, 0.5): so.root(lambda x: x**3 + 2.0 * x - 1.0 + 0.1 * (np.roll(x, 1) + np.roll(x, -1)), x0),
    )
_t = np.arange(E3) * 0.005
_yy = 2.5 * np.exp(-1.3 * _t) + 0.5 + 0.05 * np.sin(40.0 * _t)
add(
    "optimize.least_squares exp 1000",
    lambda: so.least_squares(lambda p: p[0] * np.exp(-p[1] * _t) + p[2] - _yy, [2.0, 1.0, 1.0], ftol=1e-8, xtol=1e-8, gtol=1e-8),
)
add("optimize.curve_fit exp 1000", lambda: so.curve_fit(lambda x, a, b, c: a * np.exp(-b * x) + c, _t, _yy, p0=[2.0, 1.0, 1.0]))
for _m, _n in ((30, 50), (100, 200)):
    _i, _j = np.indices((_m, _n))
    add(
        f"optimize.linprog {_m}x{_n}",
        lambda c=-(1.0 + ((np.arange(_n) * 7) % 5)), A=((_i * 3 + _j * 5) % 7) / 7.0 + 0.1, b=10.0 + np.arange(_m): so.linprog(c, A_ub=A, b_ub=b, bounds=(0, None)),
    )
for _n in (100, 500):
    _i, _j = np.indices((_n, _n))
    add(f"optimize.linear_sum_assignment {_n}", lambda c=(((_i * 7 + _j * 13) % 31) * ((_i + _j) % 11 + 1)).astype(float): so.linear_sum_assignment(c))
_i, _j = np.indices((200, 100))
_na = base(_i, _j) + np.where(_i % 100 == _j, 1.0, 0.0)
_nb = 1.0 + (np.arange(200) % 7)
add("optimize.nnls 200x100", lambda: so.nnls(_na, _nb))
add("optimize.lsq_linear 200x100", lambda: so.lsq_linear(_na, _nb))
add("optimize.isotonic_regression 1e5", lambda y=samp(E5, 0.0): so.isotonic_regression(y))
add("optimize.direct rosen 2", lambda: so.direct(so.rosen, [(-2.0, 2.0), (-1.0, 3.0)]))

# sparse
def _lap1(m):
    return sps.diags([[-1.0] * (m - 1), [2.0] * m, [-1.0] * (m - 1)], [-1, 0, 1], format="csr")


def _lap2(m):
    t = _lap1(m)
    i = sps.identity(m, format="csr")
    return (sps.kron(i, t, format="csr") + sps.kron(t, i, format="csr")).tocsr()


_OFFS = np.array([1, 7, 31, 101])


def _graph_coo(n):
    i = np.repeat(np.arange(n), 4)
    k = np.tile(np.arange(4), n)
    col = (i + _OFFS[k]) % n
    data = ((i * 13 + (k + 1) * 7) % 17 + 1).astype(float)
    return sps.coo_matrix((data, (i, col)), shape=(n, n))


def _graph(n):
    return _graph_coo(n).tocsr()


_A100 = _lap2(100)
_A30 = _lap2(30)
_one = np.ones(10000)
add("sparse.csr matvec 1e4", lambda a=_A100, x=signal(10000): a @ x)
add("sparse.csr matmul 1e4", lambda a=_A100: a @ a)
add("sparse.csr transpose 1e4", lambda a=_A100: a.transpose().tocsr())
add("sparse.csr tocsc 1e4", lambda a=_A100: a.tocsc())
add("sparse.kron 100", lambda: sps.kron(sps.identity(100, format="csr"), _lap1(100), format="csr"))
add("sparse.diags 1e5", lambda: sps.diags([-np.ones(E5 - 1), 4.0 * np.ones(E5), -np.ones(E5 - 1)], [-1, 0, 1], format="csr"))
add("sparse.coo tocsr 8e4", lambda c=_graph_coo(20000): c.tocsr())
for _m in (30, 60):
    add(f"sparse.spsolve 2d {_m}x{_m}", lambda a=_lap2(_m).tocsc(), b=np.ones(_m * _m): spl.spsolve(a, b))
add("sparse.splu 2d 30x30", lambda a=_A30.tocsc(), b=np.ones(900): spl.splu(a).solve(b))
add("sparse.cg 2d 100x100", lambda: spl.cg(_A100, _one, rtol=1e-8, atol=0.0))
add("sparse.bicgstab 2d 100x100", lambda: spl.bicgstab(_A100, _one, rtol=1e-8, atol=0.0))
add("sparse.gmres 2d 100x100", lambda: spl.gmres(_A100, _one, rtol=1e-8, atol=0.0, restart=30, maxiter=20))
add("sparse.minres 2d 100x100", lambda: spl.minres(_A100, _one, rtol=1e-8))
add("sparse.eigsh 2d 30x30", lambda: spl.eigsh(_A30, k=6, which="LA", tol=1e-8))
add("sparse.svds 2d 30x30", lambda: spl.svds(_A30, k=5, tol=1e-6))
add("sparse.reverse_cuthill_mckee 1e4", lambda a=_A100: csg.reverse_cuthill_mckee(a, symmetric_mode=True))
add("sparse.csgraph.dijkstra all 1000", lambda g=_graph(1000): csg.dijkstra(g, directed=True))
add("sparse.csgraph.floyd_warshall 300", lambda g=_graph(300): csg.floyd_warshall(g, directed=True))
add("sparse.csgraph.johnson 300", lambda g=_graph(300): csg.johnson(g, directed=True))
add("sparse.csgraph.connected_components 1e4", lambda g=_graph(E4): csg.connected_components(g, directed=True, connection="strong"))
add("sparse.csgraph.minimum_spanning_tree 1e4", lambda g=_graph(E4): csg.minimum_spanning_tree(g))
add("sparse.csgraph.breadth_first_order 1e4", lambda g=_graph(E4): csg.breadth_first_order(g, 0, directed=True))

flt = [a for a in sys.argv[1:] if not a.startswith("-")]
for name, f in cases:
    if flt and not any(p in name for p in flt):
        continue
    print(f"{name}\t{best(f):.9f}")
