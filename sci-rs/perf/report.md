447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.87**; sci-rs is faster in 281 cases, slower in 166.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 27.1 us | 111 us | 0.24 |
| fft.dctn 512x512 | 732 us | 2.82 ms | 0.26 |
| interpolate.interp1d linear eval 1e6 | 1.79 ms | 6.66 ms | 0.27 |
| optimize.isotonic_regression 1e5 | 167 us | 578 us | 0.29 |
| fft.dct type1 1e5 | 2.24 ms | 7.7 ms | 0.29 |
| ndimage.sum_labels 256x256 | 195 us | 630 us | 0.31 |
| sparse.eigsh 2d 30x30 | 5.11 ms | 16.4 ms | 0.31 |
| linalg.solve_triangular 500 | 72.4 us | 226 us | 0.32 |
| signal.remez 101 | 154 us | 466 us | 0.33 |
| interpolate.splrep 1000 | 66.8 us | 202 us | 0.33 |
| interpolate.make_interp_spline 1000 | 67.1 us | 198 us | 0.34 |
| spatial.Delaunay 2000 | 2.53 ms | 7.22 ms | 0.35 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 439 us | 0.36 |
| ndimage.rank_filter 256x256 | 1.88 ms | 5.21 ms | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.89 ms | 5.22 ms | 0.36 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 4.88 ms | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 3.28 ms | 0.37 |
| signal.freqz 8192 | 151 us | 393 us | 0.38 |
| ndimage.label 512x512 | 617 us | 1.58 ms | 0.39 |
| spatial.pdist cityblock 1000x10 | 772 us | 1.91 ms | 0.41 |
| stats.trim_mean 1e5 | 615 us | 1.51 ms | 0.41 |
| signal.medfilt 1e5 | 712 us | 1.73 ms | 0.41 |
| special.softmax 1e6 | 972 us | 2.34 ms | 0.41 |
| signal.oaconvolve 1e6x1e3 | 9.37 ms | 22.5 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 779 us | 1.85 ms | 0.42 |
| spatial.Voronoi 1000 | 2.37 ms | 5.58 ms | 0.42 |
| sparse.svds 2d 30x30 | 7.48 ms | 17.2 ms | 0.43 |
| stats.t.ppf(5) 1e5 | 16.8 ms | 38.5 ms | 0.44 |
| fft.fft2 1024x1024 | 3.25 ms | 7.45 ms | 0.44 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.79 ms | 0.44 |
| special.betainc(2,3) 1e6 | 18.2 ms | 41.2 ms | 0.44 |
| fft.fft2 512x512 | 644 us | 1.45 ms | 0.44 |
| signal.sosfreqz 8192 | 600 us | 1.35 ms | 0.45 |
| special.betainc 1e5 | 1.88 ms | 4.09 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.52 ms | 9.71 ms | 0.47 |
| fft.fft 1e6 | 5.66 ms | 12.1 ms | 0.47 |
| fft.rfft2 256x256 | 130 us | 275 us | 0.47 |
| special.betainc(2,3) 1e3 | 19 us | 39.8 us | 0.48 |
| optimize.curve_fit exp 1000 | 173 us | 361 us | 0.48 |
| fft.fftn 64x64x64 | 793 us | 1.65 ms | 0.48 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 2.74 ms | 0.49 |
| fft.fft2 256x256 | 154 us | 310 us | 0.50 |
| cluster.linkage complete 1000 | 3.05 ms | 6.09 ms | 0.50 |
| spatial.cdist euclidean 500x400 | 288 us | 575 us | 0.50 |
| signal.medfilt2d 256x256 | 2.73 ms | 5.25 ms | 0.52 |
| fft.rfft2 512x512 | 565 us | 1.08 ms | 0.52 |
| cluster.linkage average 1000 | 3.12 ms | 5.96 ms | 0.52 |
| cluster.linkage ward 1000 | 3.54 ms | 6.77 ms | 0.52 |
| interpolate.CubicSpline eval 1e6 | 4.06 ms | 7.76 ms | 0.52 |
| signal.spectrogram 1e5 | 507 us | 960 us | 0.53 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 4.18 ms | 0.53 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.43 ms | 9.99 ms | 0.54 |
| fft.fft 10007 | 293 us | 529 us | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 836 us | 1.51 ms | 0.55 |
| fftpack.dst 1e5 | 466 us | 837 us | 0.56 |
| sparse.csgraph.floyd_warshall 300 | 7.97 ms | 14.2 ms | 0.56 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 4.05 ms | 0.56 |
| fft.dst type2 1e5 | 471 us | 829 us | 0.57 |
| cluster.linkage ward 300 | 372 us | 652 us | 0.57 |
| fft.rfft2 1024x1024 | 2.58 ms | 4.47 ms | 0.58 |
| integrate.cumulative_trapezoid 1e6 | 2.89 ms | 5.01 ms | 0.58 |
| cluster.cophenet 500 | 166 us | 282 us | 0.59 |
| spatial.pdist euclidean 2000x3 | 2.83 ms | 4.78 ms | 0.59 |
| special.erfcx 1e5 | 226 us | 383 us | 0.59 |
| interpolate.CubicSpline construct 1e5 | 1.52 ms | 2.55 ms | 0.59 |
| linalg.solve_banded 1e5 | 968 us | 1.6 ms | 0.60 |
| ndimage.grey_erosion 256x256 | 467 us | 772 us | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.65 ms | 4.37 ms | 0.61 |
| fft.dct type2 1e6 | 6.19 ms | 10.2 ms | 0.61 |
| special.roots_legendre 1000 | 13.7 ms | 22.1 ms | 0.62 |
| spatial.pdist 500x3 | 187 us | 300 us | 0.62 |
| special.roots_laguerre 500 | 3.35 ms | 5.38 ms | 0.62 |
| sparse.csr tocsc 1e4 | 57.8 us | 92 us | 0.63 |
| fft.dct 1e5 | 456 us | 721 us | 0.63 |
| signal.find_peaks 1e5 | 157 us | 249 us | 0.63 |
| spatial.squareform 1000 | 257 us | 405 us | 0.63 |
| fftpack.shift 1e5 | 837 us | 1.32 ms | 0.63 |
| fftpack.dct 1e5 | 456 us | 714 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.86 ms | 9.16 ms | 0.64 |
| special.dawsn 1e5 | 256 us | 386 us | 0.66 |
| special.betaincinv(2,3) 1e5 | 35.2 ms | 53.1 ms | 0.66 |
| ndimage.grey_opening 256x256 | 910 us | 1.37 ms | 0.66 |
| ndimage.white_tophat 256x256 | 927 us | 1.38 ms | 0.67 |
| spatial.pdist cosine 1000x10 | 809 us | 1.2 ms | 0.67 |
| stats.beta.ppf(2,3) 1e5 | 36.2 ms | 53.2 ms | 0.68 |
| cluster.linkage centroid 1000 | 4.24 ms | 6.21 ms | 0.68 |
| fft.dct type3 1e5 | 454 us | 659 us | 0.69 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.54 ms | 0.69 |
| special.softmax 1e5 | 98.7 us | 143 us | 0.69 |
| fftpack.fft 1e5 | 453 us | 655 us | 0.69 |
| ndimage.spline_filter 256x256 | 696 us | 1.01 ms | 0.69 |
| interpolate.CubicSpline 2000 eval 1e5 | 522 us | 755 us | 0.69 |
| sparse.csr transpose 1e4 | 63.5 us | 91.5 us | 0.69 |
| special.log_softmax 1e5 | 93.5 us | 134 us | 0.70 |
| fft.fft 1e5 | 451 us | 647 us | 0.70 |
| cluster.vq 1e5 | 1.98 ms | 2.81 ms | 0.70 |
| signal.upfirdn 1e4 | 51.4 us | 72.8 us | 0.71 |
| special.erfinv 1e5 | 591 us | 836 us | 0.71 |
| ndimage.minimum_filter 512x512 | 2.24 ms | 3.16 ms | 0.71 |
| optimize.nnls 200x100 | 13.8 us | 19.5 us | 0.71 |
| fft.idct type2 1e5 | 475 us | 666 us | 0.71 |
| fft.dct type2 1e3 | 4.81 us | 6.61 us | 0.73 |
| spatial.pdist correlation 1000x10 | 818 us | 1.11 ms | 0.74 |
| ndimage.zoom order1 256x256 x2 | 2.32 ms | 3.1 ms | 0.75 |
| signal.lfilter 1e5 | 372 us | 491 us | 0.76 |
| signal.lfilter 1e6 | 3.72 ms | 4.92 ms | 0.76 |
| ndimage.maximum_filter 512x512 | 2.17 ms | 2.87 ms | 0.76 |
| signal.filtfilt 1e5 | 791 us | 1.04 ms | 0.76 |
| stats.gmean 1e5 | 145 us | 191 us | 0.76 |
| ndimage.affine_transform 256x256 | 3.04 ms | 3.96 ms | 0.77 |
| fftpack.cs_diff 1e5 | 827 us | 1.08 ms | 0.77 |
| integrate.trapezoid 1e6 | 549 us | 714 us | 0.77 |
| special.roots_laguerre 100 | 162 us | 209 us | 0.77 |
| special.stdtr(5) 1e5 | 7.24 ms | 9.31 ms | 0.78 |
| integrate.simpson 1e6 | 437 us | 557 us | 0.78 |
| ndimage.morphological_gradient 256x256 | 862 us | 1.1 ms | 0.79 |
| ndimage.rotate 128x128 | 850 us | 1.08 ms | 0.79 |
| fftpack.rfft 1e6 | 4.87 ms | 6.13 ms | 0.79 |
| special.roots_legendre 100 | 173 us | 217 us | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.53 ms | 0.80 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.82 ms | 0.80 |
| fftpack.diff 1e5 | 823 us | 1 ms | 0.82 |
| ndimage.binary_fill_holes 256x256 | 527 us | 641 us | 0.82 |
| special.expit 1e5 | 320 us | 388 us | 0.83 |
| fftpack.tilbert 1e5 | 822 us | 993 us | 0.83 |
| signal.hilbert 1e5 | 1.26 ms | 1.51 ms | 0.83 |
| sparse.csr matmul 1e4 | 410 us | 491 us | 0.84 |
| fftpack.irfft 1e5 | 421 us | 503 us | 0.84 |
| ndimage.map_coordinates 128x128 2e4 | 872 us | 1.04 ms | 0.84 |
| fftpack.rfft 1e5 | 406 us | 483 us | 0.84 |
| signal.resample_poly 1e4 | 128 us | 152 us | 0.84 |
| linalg.sqrtm 100 | 2.07 ms | 2.45 ms | 0.84 |
| special.logit 1e5 | 350 us | 415 us | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.8 ms | 41.1 ms | 0.85 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 233 us | 0.85 |
| stats.t.cdf(5) 1e5 | 9.7 ms | 11.4 ms | 0.85 |
| linalg.norm 500 | 119 us | 139 us | 0.86 |
| special.airy 1e5 | 16.8 ms | 19.6 ms | 0.86 |
| sparse.csr matvec 1e4 | 16.9 us | 19.7 us | 0.86 |
| special.kv(2.5) 1e5 | 6.95 ms | 7.99 ms | 0.87 |
| fftpack.hilbert 1e5 | 824 us | 935 us | 0.88 |
| special.roots_jacobi 200 | 857 us | 967 us | 0.89 |
| spatial.procrustes 1000x3 | 58.6 us | 66 us | 0.89 |
| special.yv(1.5) 1e5 | 10.1 ms | 11.3 ms | 0.89 |
| special.ndtri 1e5 | 574 us | 643 us | 0.89 |
| cluster.kmeans 1e4 | 2.41 ms | 2.7 ms | 0.89 |
| sparse.diags 1e5 | 405 us | 450 us | 0.90 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.47 ms | 0.90 |
| fft.dct type4 1e5 | 453 us | 503 us | 0.90 |
| sparse.csgraph.breadth_first_order 1e4 | 30.9 us | 33 us | 0.94 |
| fft.fft 1e3 | 4.31 us | 4.53 us | 0.95 |
| stats.ecdf 1e5 | 1.5 ms | 1.56 ms | 0.96 |
| special.erf 1e5 | 742 us | 769 us | 0.96 |
| integrate.trapezoid 1e5 | 61.2 us | 63.4 us | 0.97 |
| special.iv(2.5) 1e5 | 7.8 ms | 8.05 ms | 0.97 |
| fft.fht 1e4 | 539 us | 555 us | 0.97 |
| stats.kendalltau 2000 | 155 us | 160 us | 0.97 |
| special.erfcinv 1e5 | 795 us | 817 us | 0.97 |
| linalg.pinv 200 | 10.5 ms | 10.7 ms | 0.98 |
| special.erf 1e6 | 7.47 ms | 7.63 ms | 0.98 |
| special.ndtr 1e5 | 767 us | 776 us | 0.99 |
| fft.irfft 1e5 | 442 us | 446 us | 0.99 |
| special.expn(2) 1e5 | 11.4 ms | 11.4 ms | 1.00 |
| special.erfc 1e5 | 674 us | 676 us | 1.00 |
| sparse.gmres 2d 100x100 | 106 ms | 106 ms | 1.00 |
| special.erfi 1e5 | 589 us | 589 us | 1.00 |
| signal.fftconvolve 1e5x1e3 | 1.5 ms | 1.49 ms | 1.01 |
| special.k1 1e5 | 2.16 ms | 2.13 ms | 1.01 |
| special.k0 1e5 | 2.15 ms | 2.11 ms | 1.02 |
| ndimage.median_filter 128x128 k3 | 217 us | 213 us | 1.02 |
| special.i0e 1e5 | 1.96 ms | 1.92 ms | 1.02 |
| optimize.linear_sum_assignment 500 | 696 us | 680 us | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.56 ms | 5.41 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.68 ms | 5.52 ms | 1.03 |
| fft.rfft 1e6 | 5.21 ms | 5.04 ms | 1.03 |
| signal.sosfilt 1e5 | 431 us | 417 us | 1.03 |
| special.gammainc(2.5) 1e6 | 57.1 ms | 55.1 ms | 1.04 |
| special.i1 1e5 | 2.25 ms | 2.16 ms | 1.04 |
| signal.detrend 1e5 | 1.14 ms | 1.09 ms | 1.05 |
| integrate.cumulative_trapezoid 1e5 | 279 us | 267 us | 1.05 |
| fft.rfft 1e5 | 434 us | 414 us | 1.05 |
| cluster.linkage single 1000 | 1.09 ms | 1.04 ms | 1.05 |
| linalg.svd 50 | 256 us | 244 us | 1.05 |
| signal.resample 1e5 | 697 us | 663 us | 1.05 |
| special.erf 1e3 | 8.11 us | 7.64 us | 1.06 |
| ndimage.median_filter 512x512 k3 | 3.56 ms | 3.35 ms | 1.06 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.8 ms | 11.9 ms | 1.08 |
| special.roots_hermite 100 | 137 us | 126 us | 1.09 |
| stats.gamma.cdf(2.5) 1e5 | 6.08 ms | 5.58 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.4 ms | 1.09 |
| special.i0 1e5 | 2.34 ms | 2.14 ms | 1.10 |
| special.gammaincinv(2.5) 1e5 | 26.6 ms | 24.2 ms | 1.10 |
| ndimage.shift 256x256 | 2.63 ms | 2.4 ms | 1.10 |
| linalg.solve_sylvester 100 | 4.55 ms | 4.14 ms | 1.10 |
| fft.ifft 1e5 | 769 us | 699 us | 1.10 |
| spatial.KDTree query_pairs 2000 | 401 us | 361 us | 1.11 |
| stats.gamma.ppf(2.5) 1e5 | 27 ms | 24.2 ms | 1.12 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 451 us | 403 us | 1.12 |
| stats.chi2.cdf(4) 1e5 | 3.15 ms | 2.81 ms | 1.12 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 9.69 ms | 1.12 |
| special.ellipe 1e5 | 663 us | 589 us | 1.13 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.8 ms | 29.1 ms | 1.13 |
| special.spence 1e5 | 1 ms | 886 us | 1.13 |
| linalg.solve_banded 1e3 | 18.3 us | 16 us | 1.15 |
| stats.chi2.ppf(4) 1e5 | 20.9 ms | 18.2 ms | 1.15 |
| linalg.polar 200 | 11.8 ms | 10.3 ms | 1.15 |
| sparse.minres 2d 100x100 | 7.07 ms | 6.14 ms | 1.15 |
| interpolate.pchip construct 1e5 | 896 us | 776 us | 1.15 |
| special.j1 1e5 | 897 us | 775 us | 1.16 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 884 us | 1.16 |
| special.sici 1e5 | 1.2 ms | 1.03 ms | 1.17 |
| linalg.sqrtm 200 | 17.3 ms | 14.7 ms | 1.17 |
| linalg.eigh 200 | 9.21 ms | 7.87 ms | 1.17 |
| special.loggamma 1e5 | 707 us | 603 us | 1.17 |
| interpolate.akima construct 1e5 | 1.03 ms | 873 us | 1.18 |
| special.gammaln 1e5 | 687 us | 580 us | 1.18 |
| optimize.linear_sum_assignment 100 | 34.5 us | 29.1 us | 1.19 |
| special.gammaln 1e6 | 6.92 ms | 5.79 ms | 1.19 |
| special.j0 1e5 | 922 us | 771 us | 1.20 |
| linalg.solve_continuous_lyapunov 100 | 3.03 ms | 2.53 ms | 1.20 |
| signal.lfilter 1e3 | 5.94 us | 4.96 us | 1.20 |
| special.log_ndtr 1e5 | 1.25 ms | 1.04 ms | 1.20 |
| sparse.cg 2d 100x100 | 7.45 ms | 6.16 ms | 1.21 |
| special.y1 1e5 | 1.17 ms | 954 us | 1.23 |
| special.gamma 1e5 | 493 us | 401 us | 1.23 |
| linalg.cholesky 200 | 336 us | 273 us | 1.23 |
| sparse.coo tocsr 8e4 | 280 us | 226 us | 1.24 |
| spatial.KDTree query 300 of 3000 | 286 us | 231 us | 1.24 |
| stats.t.pdf(5) 1e5 | 2.48 ms | 2 ms | 1.24 |
| linalg.norm 200 | 20.1 us | 16.2 us | 1.24 |
| linalg.eig 50 | 246 us | 198 us | 1.24 |
| linalg.eigvalsh 200 | 1.51 ms | 1.22 ms | 1.24 |
| special.y0 1e5 | 1.19 ms | 915 us | 1.30 |
| special.gammaln 1e3 | 7.6 us | 5.87 us | 1.30 |
| fft.rfft 1e3 | 4.32 us | 3.31 us | 1.31 |
| stats.yeojohnson 1e4 | 2.34 ms | 1.79 ms | 1.31 |
| linalg.eigvals 200 | 7.12 ms | 5.42 ms | 1.31 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 422 ms | 317 ms | 1.33 |
| linalg.inv 50 | 41 us | 30.7 us | 1.34 |
| linalg.eigh 500 | 88 ms | 64.3 ms | 1.37 |
| linalg.solve_toeplitz 5000 | 22.2 ms | 16.2 ms | 1.37 |
| spatial.KDTree query 1e4 of 1e4 | 8.24 ms | 5.99 ms | 1.38 |
| ndimage.zoom 128x128 x2 | 2.21 ms | 1.6 ms | 1.38 |
| special.psi 1e5 | 683 us | 495 us | 1.38 |
| special.gamma 1e3 | 5.66 us | 4.08 us | 1.39 |
| linalg.eigvalsh 500 | 18.7 ms | 13.4 ms | 1.40 |
| cluster.whiten 1e5 | 2.25 ms | 1.61 ms | 1.40 |
| linalg.solve_toeplitz 1000 | 902 us | 640 us | 1.41 |
| special.jn_zeros 200 | 1.63 ms | 1.14 ms | 1.42 |
| sparse.kron 100 | 214 us | 149 us | 1.43 |
| linalg.cholesky 500 | 4.65 ms | 3.24 ms | 1.43 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.3 ms | 1.45 |
| stats.energy_distance 1e5 | 17.9 ms | 12.3 ms | 1.46 |
| stats.norm.sf 1e5 | 1.12 ms | 764 us | 1.46 |
| stats.norm.ppf 1e5 | 1.08 ms | 737 us | 1.47 |
| linalg.solve_discrete_lyapunov 100 | 4.56 ms | 3.1 ms | 1.47 |
| sparse.spsolve 2d 60x60 | 3.38 ms | 2.3 ms | 1.47 |
| signal.fftconvolve 1e3x1e2 | 26.3 us | 17.9 us | 1.47 |
| cluster.fcluster maxclust 500 | 57.8 us | 39.3 us | 1.47 |
| signal.wiener 1e4 | 66.6 us | 45 us | 1.48 |
| special.ellipk 1e5 | 688 us | 464 us | 1.48 |
| optimize.lsq_linear 200x100 | 975 us | 655 us | 1.49 |
| signal.decimate 1e5 | 1.33 ms | 882 us | 1.50 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 1.12 ms | 1.52 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.4 ms | 8.16 ms | 1.52 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.97 ms | 3.92 ms | 1.52 |
| stats.kruskal 1e4 | 1.62 ms | 1.06 ms | 1.53 |
| stats.sigmaclip 1e5 | 118 us | 77 us | 1.53 |
| ndimage.distance_transform_edt 128x128 | 293 us | 191 us | 1.54 |
| interpolate.griddata linear 2000 eval 1e4 | 12.5 ms | 8.09 ms | 1.54 |
| stats.norm.cdf 1e5 | 1.12 ms | 726 us | 1.55 |
| special.fresnel 1e5 | 2.54 ms | 1.64 ms | 1.55 |
| linalg.svdvals 200 | 3.73 ms | 2.4 ms | 1.56 |
| special.exp1 1e5 | 16.8 ms | 10.7 ms | 1.57 |
| stats.tukey_hsd 1e3 | 25.6 ms | 16 ms | 1.60 |
| linalg.eig 200 | 15.6 ms | 9.75 ms | 1.60 |
| signal.savgol_filter 1e5 | 484 us | 300 us | 1.61 |
| linalg.logm 100 | 10.5 ms | 6.35 ms | 1.65 |
| stats.mannwhitneyu 1e5 | 12.6 ms | 7.62 ms | 1.65 |
| special.expi 1e5 | 8.34 ms | 4.96 ms | 1.68 |
| stats.norm.pdf 1e5 | 527 us | 312 us | 1.69 |
| cluster.optimal_leaf_ordering 200 | 5.62 ms | 3.29 ms | 1.71 |
| special.logsumexp 1e5 | 210 us | 123 us | 1.71 |
| linalg.solve pos 200 | 453 us | 264 us | 1.72 |
| linalg.schur 200 | 13.1 ms | 7.64 ms | 1.72 |
| signal.convolve2d 512x512 | 7.35 ms | 4.27 ms | 1.72 |
| stats.iqr 1e5 | 447 us | 259 us | 1.72 |
| optimize.root hybr 50 | 576 us | 329 us | 1.75 |
| signal.convolve2d 128x128 | 475 us | 271 us | 1.75 |
| integrate.romb 65537 | 65.8 us | 37.5 us | 1.76 |
| linalg.null_space 200 | 8.26 ms | 4.64 ms | 1.78 |
| sparse.csgraph.dijkstra all 1000 | 81.6 ms | 45.9 ms | 1.78 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 598 us | 1.78 |
| ndimage.gaussian_filter 128x128 | 153 us | 85.6 us | 1.78 |
| stats.siegelslopes 1e3 | 5.98 ms | 3.33 ms | 1.80 |
| integrate.simpson 1e5 | 81.9 us | 45.3 us | 1.81 |
| stats.laplace.pdf 1e5 | 497 us | 273 us | 1.82 |
| stats.norm.cdf 1e6 | 14 ms | 7.69 ms | 1.82 |
| spatial.KDTree build 1e4 | 1.35 ms | 736 us | 1.83 |
| linalg.svd 200 | 8.56 ms | 4.62 ms | 1.85 |
| stats.expon.ppf 1e5 | 773 us | 413 us | 1.87 |
| optimize.least_squares exp 1000 | 487 us | 260 us | 1.87 |
| linalg.lstsq 400x200 | 8.03 ms | 4.28 ms | 1.87 |
| stats.pearsonr 1e5 | 361 us | 192 us | 1.88 |
| special.logsumexp 1e6 | 4.52 ms | 2.36 ms | 1.92 |
| special.beta(2.5) 1e5 | 2.47 ms | 1.27 ms | 1.94 |
| linalg.hessenberg 200 | 4.53 ms | 2.32 ms | 1.95 |
| linalg.qr 200 | 2.75 ms | 1.41 ms | 1.95 |
| sparse.csgraph.johnson 300 | 7.43 ms | 3.81 ms | 1.95 |
| linalg.solve 50 | 30.6 us | 15.6 us | 1.96 |
| linalg.solve pos 500 | 6.52 ms | 3.19 ms | 2.04 |
| special.zeta 1e5 | 1.24 ms | 600 us | 2.07 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.73 ms | 1.31 ms | 2.08 |
| linalg.expm 50 | 404 us | 192 us | 2.10 |
| linalg.svdvals 500 | 46.6 ms | 22.2 ms | 2.10 |
| linalg.svd 500 | 112 ms | 53 ms | 2.10 |
| special.zetac 1e5 | 1.22 ms | 574 us | 2.12 |
| stats.logistic.cdf 1e5 | 732 us | 336 us | 2.18 |
| linalg.sinm 100 | 11.2 ms | 5.03 ms | 2.24 |
| stats.linregress 1e5 | 343 us | 152 us | 2.26 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.04 ms | 1.31 ms | 2.32 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.35 ms | 571 us | 2.36 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 546 us | 2.36 |
| linalg.expm 500 | 422 ms | 178 ms | 2.37 |
| stats.binned_statistic 1e5 | 970 us | 404 us | 2.40 |
| stats.rankdata 1e5 | 5.32 ms | 2.21 ms | 2.40 |
| stats.ranksums 1e5 | 11.9 ms | 4.92 ms | 2.41 |
| stats.ks_2samp 1e5 | 21 ms | 8.62 ms | 2.44 |
| linalg.det 200 | 683 us | 279 us | 2.44 |
| linalg.lu_factor 200 | 675 us | 275 us | 2.45 |
| linalg.qr 500 | 45.6 ms | 18.3 ms | 2.49 |
| stats.zscore 1e6 | 1.51 ms | 601 us | 2.50 |
| spatial.ConvexHull 1e5 | 7.15 ms | 2.85 ms | 2.51 |
| spatial.KDTree count_neighbors 2000 | 753 us | 297 us | 2.53 |
| signal.firwin 1001 | 60.7 us | 23.3 us | 2.61 |
| sparse.cg tridiagonal 2000 | 237 us | 90.7 us | 2.61 |
| ndimage.correlate1d 512x512 | 592 us | 224 us | 2.64 |
| special.jv 1e5 | 32.4 ms | 12.2 ms | 2.64 |
| stats.spearmanr 1e5 | 12.3 ms | 4.59 ms | 2.68 |
| spatial.Delaunay 200 | 238 us | 88.8 us | 2.69 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 416 us | 2.69 |
| special.jv(2.5) 1e3 | 324 us | 120 us | 2.70 |
| stats.shapiro 4000 | 144 us | 52.1 us | 2.76 |
| linalg.expm 200 | 27.7 ms | 10 ms | 2.76 |
| interpolate.BarycentricInterpolator 200 | 6.47 ms | 2.33 ms | 2.78 |
| stats.median_abs_deviation 1e5 | 884 us | 315 us | 2.81 |
| interpolate.splev 1e5 | 2.59 ms | 914 us | 2.83 |
| interpolate.BSpline eval 1e5 | 2.62 ms | 917 us | 2.85 |
| ndimage.correlate 256x256 | 446 us | 155 us | 2.87 |
| linalg.solve 200 | 801 us | 279 us | 2.87 |
| ndimage.convolve 256x256 | 447 us | 153 us | 2.92 |
| stats.mood 1e4 | 1.02 ms | 345 us | 2.96 |
| stats.hmean 1e5 | 160 us | 52.4 us | 3.05 |
| linalg.det 500 | 9.02 ms | 2.94 ms | 3.07 |
| linalg.lu_factor 500 | 9.1 ms | 2.92 ms | 3.12 |
| sparse.spsolve 2d 30x30 | 723 us | 231 us | 3.14 |
| sparse.splu 2d 30x30 | 729 us | 230 us | 3.16 |
| linalg.inv 200 | 2.04 ms | 643 us | 3.17 |
| signal.convolve 1e4x1e2 | 261 us | 81.1 us | 3.22 |
| stats.norm.cdf 1e3 | 25.1 us | 7.69 us | 3.26 |
| signal.welch 1e6 | 23.4 ms | 7.14 ms | 3.27 |
| linalg.solve 500 | 9.77 ms | 2.98 ms | 3.28 |
| linalg.inv 500 | 27.8 ms | 8.3 ms | 3.35 |
| stats.ks_1samp 1e5 | 5.32 ms | 1.58 ms | 3.37 |
| stats.zscore 1e5 | 201 us | 59.4 us | 3.39 |
| signal.correlate 1e4x1e2 | 262 us | 71.3 us | 3.68 |
| stats.theilslopes 1e3 | 32.2 ms | 8.75 ms | 3.68 |
| ndimage.gaussian_filter 1024x1024 | 14.6 ms | 3.85 ms | 3.79 |
| spatial.ConvexHull 1e4 | 744 us | 181 us | 4.12 |
| ndimage.gaussian_filter 512x512 | 3.59 ms | 854 us | 4.20 |
| stats.boxcox 1e4 | 5.76 ms | 1.32 ms | 4.36 |
| signal.coherence 1e5 | 24.5 ms | 5.55 ms | 4.42 |
| stats.sem 1e5 | 140 us | 31.2 us | 4.48 |
| special.roots_hermite 500 | 1.12 ms | 247 us | 4.51 |
| differentiate.hessian 4 | 7.55 ms | 1.65 ms | 4.58 |
| stats.variation 1e5 | 189 us | 41.1 us | 4.60 |
| stats.ttest_rel 1e5 | 270 us | 58.1 us | 4.65 |
| spatial.distance_matrix 500x400 | 3.03 ms | 633 us | 4.79 |
| stats.levene 1e4 | 323 us | 64.1 us | 5.04 |
| stats.ttest_ind 1e5 | 433 us | 83.4 us | 5.19 |
| stats.ttest_ind welch 1e5 | 434 us | 83 us | 5.23 |
| stats.f_oneway 1e4 | 196 us | 32.6 us | 6.01 |
| interpolate.make_smoothing_spline 300 | 1.49 ms | 237 us | 6.31 |
| stats.ttest_1samp 1e5 | 265 us | 41.1 us | 6.45 |
| signal.csd 1e5 | 12.1 ms | 1.85 ms | 6.56 |
| sparse.spsolve tridiagonal 2000 | 250 us | 38.1 us | 6.56 |
| stats.norm.logpdf 1e5 | 522 us | 77.4 us | 6.75 |
| ndimage.uniform_filter 1024x1024 | 10.8 ms | 1.56 ms | 6.92 |
| signal.welch 2e4 | 1.25 ms | 180 us | 6.96 |
| ndimage.laplace 512x512 | 2.65 ms | 375 us | 7.05 |
| ndimage.binary_dilation 512x512 | 649 us | 91.3 us | 7.11 |
| ndimage.binary_erosion 512x512 | 690 us | 91.7 us | 7.52 |
| stats.shapiro 1e3 | 90.9 us | 12 us | 7.57 |
| optimize.direct rosen 2 | 3.91 ms | 508 us | 7.69 |
| ndimage.sobel 512x512 | 1.91 ms | 243 us | 7.87 |
| ndimage.prewitt 512x512 | 1.9 ms | 233 us | 8.13 |
| ndimage.uniform_filter 512x512 | 2.67 ms | 312 us | 8.58 |
| signal.periodogram 1e5 | 5.04 ms | 546 us | 9.24 |
| ndimage.binary_opening 512x512 | 1.69 ms | 182 us | 9.31 |
| stats.wilcoxon 1e3 | 208 us | 19.2 us | 10.85 |
| differentiate.jacobian 5 | 488 us | 43.2 us | 11.29 |
| integrate.fixed_quad 100 | 8.95 us | 782 ns | 11.45 |
| integrate.odeint 200 | 2.64 ms | 226 us | 11.67 |
| signal.firwin 101 | 30.8 us | 2.36 us | 13.01 |
| stats.skew 1e6 | 36.5 ms | 2.79 ms | 13.07 |
| optimize.root hybr 10 | 157 us | 9.08 us | 17.28 |
| integrate.quad oscillatory | 342 us | 15.7 us | 21.72 |
| integrate.quad sin | 252 us | 11.6 us | 21.79 |
| stats.describe 1e5 | 7.53 ms | 283 us | 26.66 |
| stats.bartlett 1e4 | 220 us | 8.13 us | 27.08 |
| optimize.BFGS rosen_der 10 | 1.51 ms | 53.6 us | 28.15 |
| integrate.dblquad exp | 143 us | 4.88 us | 29.31 |
| stats.normaltest 1e5 | 7.4 ms | 225 us | 32.96 |
| stats.skew 1e5 | 3.67 ms | 108 us | 34.05 |
| stats.kurtosis 1e5 | 3.67 ms | 106 us | 34.64 |
| integrate.tanhsinh exp | 506 us | 13.6 us | 37.20 |
| cluster.leaves_list 500 | 61.5 us | 1.55 us | 39.71 |
| stats.jarque_bera 1e5 | 7.28 ms | 128 us | 56.71 |
| optimize.linprog 100x200 | 5.74 ms | 93.9 us | 61.18 |
| integrate.solve_ivp Radau vdp | 44.8 ms | 653 us | 68.65 |
| optimize.brenth | 5.71 us | 83 ns | 68.84 |
| optimize.brentq | 5.89 us | 83 ns | 70.93 |
| optimize.bisect | 26.8 us | 376 ns | 71.18 |
| integrate.solve_ivp DOP853 | 23.5 ms | 284 us | 82.78 |
| optimize.ridder | 8.09 us | 97 ns | 83.43 |
| integrate.solve_ivp RK45 | 24.4 ms | 285 us | 85.55 |
| integrate.solve_ivp RK23 | 53.2 ms | 621 us | 85.69 |
| signal.bessel sos order 8 | 723 us | 8.43 us | 85.83 |
| optimize.BFGS rosen 10 | 5.78 ms | 61 us | 94.85 |
| special.struve(1.5) 1e5 | 396 ms | 3.77 ms | 105.01 |
| optimize.Nelder-Mead rosen 5 | 2.42 ms | 20 us | 121.15 |
| integrate.solve_ivp BDF vdp | 33.4 ms | 275 us | 121.46 |
| optimize.linprog 30x50 | 1.06 ms | 8.23 us | 129.22 |
| optimize.fminbound | 32 us | 245 ns | 130.41 |
| optimize.minimize_scalar brent | 22.9 us | 153 ns | 149.48 |
| signal.ellip sos order 8 | 284 us | 1.89 us | 150.36 |
| integrate.quad_vec 3 | 222 us | 1.44 us | 154.39 |
| signal.butter bandpass sos order 4 | 252 us | 1.56 us | 161.32 |
| signal.cheby1 sos order 8 | 240 us | 1.23 us | 194.96 |
| optimize.L-BFGS-B rosen 10 | 3.74 ms | 18.8 us | 199.15 |
| signal.cheby2 sos order 8 | 260 us | 1.23 us | 211.15 |
| signal.butter sos order 8 | 235 us | 1.06 us | 222.67 |
| differentiate.derivative sin 1 | 295 us | 1.31 us | 225.24 |
| signal.butter ba order 8 | 72.7 us | 308 ns | 236.14 |
| optimize.CG rosen 10 | 39 ms | 87.4 us | 445.66 |
| optimize.Powell rosen 5 | 7.99 ms | 17.9 us | 447.20 |
| optimize.newton | 26.8 us | 55 ns | 487.56 |
