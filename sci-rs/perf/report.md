23 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **2.68**; sci-rs is faster in 13 cases, slower in 10.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| special.betainc 1e5 | 1.87 ms | 9.76 ms | 0.19 |
| special.gammaln 1e5 | 687 us | 2.45 ms | 0.28 |
| fft.dct 1e5 | 462 us | 1.29 ms | 0.36 |
| cluster.linkage ward 300 | 371 us | 637 us | 0.58 |
| spatial.pdist 500x3 | 186 us | 298 us | 0.62 |
| interpolate.CubicSpline 2000 eval 1e5 | 514 us | 819 us | 0.63 |
| signal.lfilter 1e6 | 3.69 ms | 4.89 ms | 0.76 |
| signal.fftconvolve 1e5x1e3 | 1.5 ms | 1.87 ms | 0.80 |
| special.erf 1e5 | 738 us | 845 us | 0.87 |
| ndimage.gaussian_filter 512x512 | 3.35 ms | 3.44 ms | 0.97 |
| spatial.KDTree query 300 of 3000 | 295 us | 223 us | 1.32 |
| stats.norm.cdf 1e5 | 1.11 ms | 823 us | 1.34 |
| ndimage.uniform_filter 512x512 | 2.42 ms | 1.05 ms | 2.30 |
| special.jv 1e5 | 32.2 ms | 12.8 ms | 2.53 |
| sparse.cg tridiagonal 2000 | 231 us | 91.4 us | 2.53 |
| linalg.expm 200 | 27.8 ms | 10.5 ms | 2.64 |
| sparse.spsolve tridiagonal 2000 | 249 us | 92.9 us | 2.68 |
| signal.welch 2e4 | 1.24 ms | 190 us | 6.56 |
| integrate.quad sin | 249 us | 11.2 us | 22.23 |
| optimize.brentq | 5.66 us | 83 ns | 68.23 |
| integrate.solve_ivp RK45 | 23.8 ms | 274 us | 86.54 |
| optimize.BFGS rosen 10 | 5.57 ms | 60.6 us | 91.95 |
| signal.butter sos order 8 | 233 us | 1.05 us | 221.88 |
