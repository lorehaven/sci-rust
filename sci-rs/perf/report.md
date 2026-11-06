447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **0.92**; sci-rs is faster in 195 cases, slower in 252.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| interpolate.make_interp_spline 1000 | 67 us | 78.9 ms | 0.00 |
| interpolate.splrep 1000 | 66.5 us | 77.6 ms | 0.00 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 127 ms | 0.00 |
| ndimage.distance_transform_edt 128x128 | 295 us | 91.8 ms | 0.00 |
| interpolate.make_smoothing_spline 300 | 1.48 ms | 176 ms | 0.01 |
| cluster.optimal_leaf_ordering 200 | 5.63 ms | 419 ms | 0.01 |
| special.erfcx 1e5 | 226 us | 15.5 ms | 0.01 |
| ndimage.grey_erosion 256x256 | 460 us | 19.2 ms | 0.02 |
| ndimage.white_tophat 256x256 | 920 us | 38.2 ms | 0.02 |
| ndimage.grey_opening 256x256 | 925 us | 38.1 ms | 0.02 |
| integrate.fixed_quad 100 | 8.84 us | 339 us | 0.03 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 46.2 ms | 0.03 |
| special.dawsn 1e5 | 255 us | 8.04 ms | 0.03 |
| cluster.fcluster maxclust 500 | 58.4 us | 1.81 ms | 0.03 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.74 ms | 80.7 ms | 0.03 |
| stats.t.ppf(5) 1e5 | 16.7 ms | 470 ms | 0.04 |
| ndimage.maximum_filter 512x512 | 2.85 ms | 76.5 ms | 0.04 |
| ndimage.minimum_filter 512x512 | 2.96 ms | 76.5 ms | 0.04 |
| special.j1 1e5 | 875 us | 22 ms | 0.04 |
| special.j0 1e5 | 920 us | 22.4 ms | 0.04 |
| special.sici 1e5 | 1.19 ms | 24 ms | 0.05 |
| special.y0 1e5 | 1.16 ms | 22.4 ms | 0.05 |
| special.y1 1e5 | 1.15 ms | 22 ms | 0.05 |
| ndimage.convolve 256x256 | 445 us | 8.38 ms | 0.05 |
| ndimage.correlate 256x256 | 450 us | 8.25 ms | 0.05 |
| special.ndtri 1e5 | 596 us | 10.8 ms | 0.06 |
| special.erfcinv 1e5 | 778 us | 13.8 ms | 0.06 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 18.2 ms | 0.06 |
| ndimage.sum_labels 256x256 | 193 us | 3.03 ms | 0.06 |
| special.psi 1e5 | 672 us | 10.4 ms | 0.06 |
| special.erfinv 1e5 | 592 us | 9.14 ms | 0.06 |
| sparse.csr tocsc 1e4 | 57.5 us | 869 us | 0.07 |
| special.erfi 1e5 | 589 us | 8.13 ms | 0.07 |
| sparse.csr transpose 1e4 | 63.5 us | 870 us | 0.07 |
| spatial.pdist correlation 1000x10 | 826 us | 10.7 ms | 0.08 |
| stats.kendalltau 2000 | 155 us | 1.99 ms | 0.08 |
| sparse.csgraph.connected_components 1e4 | 27.4 us | 347 us | 0.08 |
| ndimage.morphological_gradient 256x256 | 877 us | 10.9 ms | 0.08 |
| interpolate.interp1d linear eval 1e6 | 1.85 ms | 20.4 ms | 0.09 |
| ndimage.percentile_filter 256x256 | 1.78 ms | 19.1 ms | 0.09 |
| special.ellipe 1e5 | 670 us | 7.18 ms | 0.09 |
| ndimage.rank_filter 256x256 | 1.87 ms | 19.2 ms | 0.10 |
| ndimage.median_filter 256x256 k5 | 1.88 ms | 19.2 ms | 0.10 |
| stats.norm.ppf 1e5 | 1.07 ms | 10.8 ms | 0.10 |
| special.ellipk 1e5 | 687 us | 6.85 ms | 0.10 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 116 ms | 0.11 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 117 ms | 0.11 |
| fft.dctn 512x512 | 717 us | 6.62 ms | 0.11 |
| special.roots_hermite 500 | 1.11 ms | 10.1 ms | 0.11 |
| special.i0e 1e5 | 1.98 ms | 17.9 ms | 0.11 |
| sparse.csgraph.breadth_first_order 1e4 | 30.9 us | 261 us | 0.12 |
| special.k0 1e5 | 2.13 ms | 18 ms | 0.12 |
| special.zetac 1e5 | 1.22 ms | 10.2 ms | 0.12 |
| special.k1 1e5 | 2.16 ms | 17.8 ms | 0.12 |
| spatial.KDTree query_pairs 2000 | 404 us | 3.23 ms | 0.12 |
| special.i1 1e5 | 2.26 ms | 17.9 ms | 0.13 |
| special.zeta 1e5 | 1.24 ms | 9.78 ms | 0.13 |
| special.i0 1e5 | 2.35 ms | 18.1 ms | 0.13 |
| sparse.diags 1e5 | 405 us | 2.88 ms | 0.14 |
| special.gamma 1e5 | 486 us | 3.39 ms | 0.14 |
| stats.iqr 1e5 | 446 us | 3 ms | 0.15 |
| fft.dct type1 1e5 | 2.26 ms | 14.7 ms | 0.15 |
| fft.dct type4 1e5 | 447 us | 2.84 ms | 0.16 |
| ndimage.median_filter 128x128 k3 | 219 us | 1.35 ms | 0.16 |
| fft.fftn 64x64x64 | 800 us | 4.95 ms | 0.16 |
| ndimage.median_filter 512x512 k3 | 3.53 ms | 21.5 ms | 0.16 |
| special.gamma 1e3 | 5.55 us | 33.6 us | 0.17 |
| spatial.KDTree count_neighbors 2000 | 758 us | 4.51 ms | 0.17 |
| sparse.csr matmul 1e4 | 412 us | 2.4 ms | 0.17 |
| special.roots_legendre 1000 | 13.6 ms | 75.9 ms | 0.18 |
| optimize.lsq_linear 200x100 | 989 us | 5.33 ms | 0.19 |
| special.betainc(2,3) 1e6 | 18.2 ms | 97.8 ms | 0.19 |
| special.betainc 1e5 | 1.87 ms | 9.79 ms | 0.19 |
| signal.wiener 1e4 | 65.2 us | 342 us | 0.19 |
| optimize.linear_sum_assignment 500 | 705 us | 3.65 ms | 0.19 |
| ndimage.zoom order1 256x256 x2 | 2.32 ms | 12 ms | 0.19 |
| ndimage.label 512x512 | 633 us | 3.27 ms | 0.19 |
| special.betainc(2,3) 1e3 | 18.9 us | 97.3 us | 0.19 |
| signal.savgol_filter 1e5 | 482 us | 2.42 ms | 0.20 |
| ndimage.binary_opening 512x512 | 1.79 ms | 8.85 ms | 0.20 |
| spatial.pdist cosine 1000x10 | 808 us | 3.93 ms | 0.21 |
| fft.dct type3 1e5 | 450 us | 2.14 ms | 0.21 |
| fft.fht 1e4 | 534 us | 2.53 ms | 0.21 |
| cluster.linkage single 1000 | 1.12 ms | 5.27 ms | 0.21 |
| fft.idct type2 1e5 | 472 us | 2.15 ms | 0.22 |
| stats.beta.cdf(2,3) 1e5 | 2.22 ms | 9.91 ms | 0.22 |
| linalg.solve_banded 1e5 | 967 us | 4.28 ms | 0.23 |
| special.beta(2.5) 1e5 | 2.46 ms | 10.3 ms | 0.24 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 9.5 ms | 0.24 |
| signal.medfilt2d 256x256 | 2.78 ms | 11.3 ms | 0.24 |
| ndimage.zoom 128x128 x2 | 2.21 ms | 8.93 ms | 0.25 |
| fft.fft2 1024x1024 | 3.17 ms | 12.7 ms | 0.25 |
| fft.rfft2 1024x1024 | 2.59 ms | 10.1 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 730 us | 2.82 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 647 us | 2.48 ms | 0.26 |
| ndimage.shift 256x256 | 2.66 ms | 9.76 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.05 ms | 11.2 ms | 0.27 |
| special.gammaln 1e5 | 680 us | 2.46 ms | 0.28 |
| special.gammaln 1e6 | 6.88 ms | 24.6 ms | 0.28 |
| interpolate.CubicSpline construct 1e5 | 1.52 ms | 5.4 ms | 0.28 |
| fft.fft2 256x256 | 157 us | 555 us | 0.28 |
| special.roots_laguerre 500 | 3.32 ms | 11.4 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 169 us | 579 us | 0.29 |
| signal.oaconvolve 1e6x1e3 | 8.63 ms | 29.4 ms | 0.29 |
| fft.fft2 512x512 | 644 us | 2.19 ms | 0.29 |
| stats.t.pdf(5) 1e5 | 2.45 ms | 8.25 ms | 0.30 |
| signal.medfilt 1e5 | 715 us | 2.4 ms | 0.30 |
| sparse.eigsh 2d 30x30 | 4.93 ms | 16.5 ms | 0.30 |
| special.betaincinv(2,3) 1e5 | 35.7 ms | 119 ms | 0.30 |
| stats.beta.ppf(2,3) 1e5 | 35.8 ms | 119 ms | 0.30 |
| special.airy 1e5 | 16.9 ms | 56.3 ms | 0.30 |
| signal.sosfilt 1e5 | 430 us | 1.43 ms | 0.30 |
| special.fresnel 1e5 | 2.55 ms | 8.45 ms | 0.30 |
| fft.rfft2 256x256 | 129 us | 427 us | 0.30 |
| stats.median_abs_deviation 1e5 | 913 us | 3.02 ms | 0.30 |
| special.gammaln 1e3 | 7.57 us | 24.7 us | 0.31 |
| special.loggamma 1e5 | 759 us | 2.46 ms | 0.31 |
| linalg.solve_triangular 500 | 72.2 us | 229 us | 0.31 |
| ndimage.map_coordinates 128x128 2e4 | 918 us | 2.85 ms | 0.32 |
| special.softmax 1e6 | 921 us | 2.82 ms | 0.33 |
| signal.remez 101 | 153 us | 469 us | 0.33 |
| ndimage.affine_transform 256x256 | 3.18 ms | 9.63 ms | 0.33 |
| ndimage.rotate 128x128 | 884 us | 2.62 ms | 0.34 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 5.02 ms | 0.34 |
| special.stdtr(5) 1e5 | 7.27 ms | 20.9 ms | 0.35 |
| spatial.Delaunay 2000 | 2.54 ms | 7.24 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.9 ms | 0.35 |
| fft.dct type2 1e6 | 6.11 ms | 17.4 ms | 0.35 |
| fft.rfft2 512x512 | 561 us | 1.6 ms | 0.35 |
| special.softmax 1e5 | 98.9 us | 280 us | 0.35 |
| fftpack.dct 1e5 | 453 us | 1.25 ms | 0.36 |
| fft.dct 1e5 | 454 us | 1.25 ms | 0.36 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 2.94 ms | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.33 ms | 0.36 |
| fft.dst type2 1e5 | 464 us | 1.27 ms | 0.36 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 432 us | 0.37 |
| fftpack.dst 1e5 | 468 us | 1.26 ms | 0.37 |
| stats.chi2.ppf(4) 1e5 | 20.7 ms | 56 ms | 0.37 |
| signal.freqz 8192 | 147 us | 394 us | 0.37 |
| special.gammaincinv(2.5) 1e5 | 26.5 ms | 70.8 ms | 0.38 |
| spatial.Voronoi 1000 | 2.36 ms | 6.27 ms | 0.38 |
| stats.gamma.ppf(2.5) 1e5 | 27 ms | 70.6 ms | 0.38 |
| special.spence 1e5 | 1 ms | 2.55 ms | 0.39 |
| special.log_softmax 1e5 | 95.4 us | 241 us | 0.40 |
| fft.dct type2 1e3 | 4.74 us | 12 us | 0.40 |
| stats.trim_mean 1e5 | 607 us | 1.51 ms | 0.40 |
| spatial.pdist cityblock 1000x10 | 769 us | 1.89 ms | 0.41 |
| spatial.pdist sqeuclidean 1000x10 | 776 us | 1.86 ms | 0.42 |
| stats.t.cdf(5) 1e5 | 9.58 ms | 22.8 ms | 0.42 |
| signal.decimate 1e5 | 1.3 ms | 2.99 ms | 0.44 |
| special.roots_laguerre 100 | 160 us | 365 us | 0.44 |
| stats.gaussian_kde 500x2 | 1.22 ms | 2.78 ms | 0.44 |
| stats.siegelslopes 1e3 | 5.9 ms | 13.4 ms | 0.44 |
| linalg.solve_banded 1e3 | 18.3 us | 41.8 us | 0.44 |
| stats.shapiro 4000 | 147 us | 334 us | 0.44 |
| sparse.svds 2d 30x30 | 7.79 ms | 17.6 ms | 0.44 |
| signal.sosfreqz 8192 | 598 us | 1.35 ms | 0.44 |
| special.roots_hermite 100 | 135 us | 304 us | 0.44 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 28.4 ms | 0.46 |
| spatial.cdist euclidean 500x400 | 285 us | 608 us | 0.47 |
| stats.gaussian_kde 1000 | 4.5 ms | 9.53 ms | 0.47 |
| optimize.curve_fit exp 1000 | 170 us | 357 us | 0.48 |
| cluster.linkage complete 1000 | 3.05 ms | 6.28 ms | 0.49 |
| fft.fft 1e6 | 5.59 ms | 11 ms | 0.51 |
| interpolate.CubicSpline eval 1e6 | 4.16 ms | 8.17 ms | 0.51 |
| special.roots_legendre 100 | 172 us | 336 us | 0.51 |
| cluster.linkage average 1000 | 3.08 ms | 5.97 ms | 0.52 |
| fftpack.shift 1e5 | 832 us | 1.6 ms | 0.52 |
| optimize.linear_sum_assignment 100 | 34.8 us | 66.5 us | 0.52 |
| cluster.linkage ward 1000 | 3.53 ms | 6.72 ms | 0.53 |
| signal.spectrogram 1e5 | 508 us | 962 us | 0.53 |
| fftpack.irfft 1e5 | 421 us | 791 us | 0.53 |
| fft.fft 10007 | 291 us | 533 us | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 836 us | 1.5 ms | 0.56 |
| ndimage.binary_fill_holes 256x256 | 556 us | 993 us | 0.56 |
| special.gammaincc(2.5) 1e5 | 5.57 ms | 9.91 ms | 0.56 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.45 ms | 9.68 ms | 0.56 |
| fft.irfft 1e5 | 442 us | 786 us | 0.56 |
| sparse.csgraph.floyd_warshall 300 | 8.24 ms | 14.6 ms | 0.56 |
| cluster.cophenet 500 | 167 us | 293 us | 0.57 |
| cluster.linkage ward 300 | 378 us | 655 us | 0.58 |
| special.gammainc(2.5) 1e5 | 5.7 ms | 9.87 ms | 0.58 |
| special.gammainc(2.5) 1e6 | 57.2 ms | 98.6 ms | 0.58 |
| spatial.pdist euclidean 2000x3 | 2.8 ms | 4.8 ms | 0.58 |
| stats.gamma.cdf(2.5) 1e5 | 6.08 ms | 10.1 ms | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 4.35 ms | 0.61 |
| spatial.squareform 1000 | 255 us | 412 us | 0.62 |
| fftpack.cs_diff 1e5 | 818 us | 1.32 ms | 0.62 |
| interpolate.CubicSpline 2000 eval 1e5 | 532 us | 854 us | 0.62 |
| spatial.pdist 500x3 | 187 us | 297 us | 0.63 |
| special.voigt_profile(1,0.5) 1e5 | 5.85 ms | 9.06 ms | 0.65 |
| stats.chi2.cdf(4) 1e5 | 3.14 ms | 4.86 ms | 0.65 |
| signal.find_peaks 1e5 | 158 us | 241 us | 0.66 |
| fftpack.diff 1e5 | 817 us | 1.23 ms | 0.66 |
| fftpack.tilbert 1e5 | 818 us | 1.23 ms | 0.66 |
| fft.fft 1e5 | 448 us | 665 us | 0.67 |
| ndimage.spline_filter 256x256 | 689 us | 1.01 ms | 0.68 |
| cluster.vq 1e5 | 1.95 ms | 2.84 ms | 0.69 |
| cluster.linkage centroid 1000 | 4.19 ms | 6.06 ms | 0.69 |
| spatial.KDTree build 1e4 | 1.37 ms | 1.97 ms | 0.70 |
| fftpack.fft 1e5 | 449 us | 643 us | 0.70 |
| signal.upfirdn 1e4 | 51.2 us | 73.1 us | 0.70 |
| fftpack.hilbert 1e5 | 821 us | 1.17 ms | 0.70 |
| interpolate.splev 1e5 | 2.59 ms | 3.64 ms | 0.71 |
| interpolate.BSpline eval 1e5 | 2.63 ms | 3.67 ms | 0.72 |
| differentiate.derivative sin 1e3 | 1.08 ms | 1.48 ms | 0.73 |
| stats.lognorm.cdf(0.5) 1e5 | 1.22 ms | 1.66 ms | 0.74 |
| integrate.trapezoid 1e6 | 517 us | 699 us | 0.74 |
| optimize.nnls 200x100 | 13.9 us | 18.8 us | 0.74 |
| stats.gmean 1e5 | 140 us | 187 us | 0.75 |
| integrate.simpson 1e6 | 420 us | 556 us | 0.76 |
| signal.lfilter 1e6 | 3.7 ms | 4.89 ms | 0.76 |
| signal.lfilter 1e5 | 371 us | 490 us | 0.76 |
| signal.filtfilt 1e5 | 789 us | 1.04 ms | 0.76 |
| ndimage.correlate1d 512x512 | 588 us | 767 us | 0.77 |
| spatial.pdist chebyshev 1000x10 | 1.46 ms | 1.87 ms | 0.78 |
| special.erfc 1e5 | 673 us | 850 us | 0.79 |
| signal.fftconvolve 1e5x1e3 | 1.51 ms | 1.89 ms | 0.80 |
| fftpack.rfft 1e6 | 4.77 ms | 5.92 ms | 0.81 |
| sparse.csr matvec 1e4 | 16.8 us | 20.4 us | 0.83 |
| signal.resample_poly 1e4 | 126 us | 153 us | 0.83 |
| special.kv(2.5) 1e5 | 6.99 ms | 8.46 ms | 0.83 |
| linalg.sqrtm 100 | 2.01 ms | 2.42 ms | 0.83 |
| signal.hilbert 1e5 | 1.26 ms | 1.51 ms | 0.83 |
| special.expit 1e5 | 320 us | 384 us | 0.83 |
| spatial.pdist minkowski3 1000x10 | 34.7 ms | 41.4 ms | 0.84 |
| special.logit 1e5 | 348 us | 412 us | 0.85 |
| stats.levene 1e4 | 327 us | 386 us | 0.85 |
| integrate.cumulative_trapezoid 1e6 | 2.85 ms | 3.33 ms | 0.86 |
| ndimage.gaussian_filter 128x128 | 150 us | 175 us | 0.86 |
| special.yv(1.5) 1e5 | 9.73 ms | 11.2 ms | 0.87 |
| signal.resample 1e5 | 699 us | 805 us | 0.87 |
| special.roots_jacobi 200 | 844 us | 963 us | 0.88 |
| special.erf 1e6 | 7.38 ms | 8.42 ms | 0.88 |
| special.erf 1e5 | 740 us | 843 us | 0.88 |
| cluster.kmeans 1e4 | 2.39 ms | 2.72 ms | 0.88 |
| fftpack.rfft 1e5 | 407 us | 462 us | 0.88 |
| special.ndtr 1e5 | 769 us | 870 us | 0.88 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.48 ms | 0.89 |
| spatial.procrustes 1000x3 | 59 us | 65.8 us | 0.90 |
| special.iv(2.5) 1e5 | 7.84 ms | 8.49 ms | 0.92 |
| special.logsumexp 1e5 | 213 us | 231 us | 0.92 |
| linalg.norm 500 | 120 us | 129 us | 0.93 |
| special.erf 1e3 | 8.03 us | 8.63 us | 0.93 |
| integrate.trapezoid 1e5 | 60.8 us | 65.1 us | 0.93 |
| fft.fft 1e3 | 4.36 us | 4.66 us | 0.94 |
| stats.ecdf 1e5 | 1.47 ms | 1.54 ms | 0.95 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 1.33 ms | 0.97 |
| linalg.pinv 200 | 10.5 ms | 10.7 ms | 0.98 |
| ndimage.gaussian_filter 1024x1024 | 14.4 ms | 14.7 ms | 0.98 |
| sparse.gmres 2d 100x100 | 105 ms | 106 ms | 0.99 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.34 ms | 1.35 ms | 0.99 |
| ndimage.gaussian_filter 512x512 | 3.52 ms | 3.5 ms | 1.00 |
| signal.detrend 1e5 | 1.1 ms | 1.08 ms | 1.01 |
| fft.rfft 1e5 | 429 us | 419 us | 1.02 |
| special.expn(2) 1e5 | 11.6 ms | 11.3 ms | 1.03 |
| fft.rfft 1e6 | 5.18 ms | 5.01 ms | 1.03 |
| linalg.svd 50 | 252 us | 242 us | 1.04 |
| integrate.cumulative_trapezoid 1e5 | 279 us | 266 us | 1.05 |
| fft.ifft 1e5 | 767 us | 722 us | 1.06 |
| stats.shapiro 1e3 | 89.6 us | 83.4 us | 1.07 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 10.1 ms | 1.08 |
| linalg.solve_sylvester 100 | 4.44 ms | 4.12 ms | 1.08 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.4 ms | 1.09 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.6 ms | 29 ms | 1.13 |
| interpolate.pchip construct 1e5 | 884 us | 781 us | 1.13 |
| linalg.polar 200 | 11.7 ms | 10.3 ms | 1.14 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 457 us | 401 us | 1.14 |
| sparse.minres 2d 100x100 | 7.11 ms | 6.23 ms | 1.14 |
| special.log_ndtr 1e5 | 1.24 ms | 1.09 ms | 1.14 |
| linalg.eigh 200 | 9.11 ms | 7.84 ms | 1.16 |
| linalg.solve_continuous_lyapunov 100 | 2.91 ms | 2.49 ms | 1.17 |
| linalg.sqrtm 200 | 17 ms | 14.4 ms | 1.18 |
| signal.lfilter 1e3 | 5.87 us | 4.95 us | 1.19 |
| interpolate.akima construct 1e5 | 1.02 ms | 857 us | 1.19 |
| sparse.cg 2d 100x100 | 7.53 ms | 6.27 ms | 1.20 |
| linalg.eig 50 | 237 us | 196 us | 1.21 |
| linalg.cholesky 200 | 336 us | 273 us | 1.23 |
| linalg.norm 200 | 20 us | 16 us | 1.25 |
| stats.norm.sf 1e5 | 1.11 ms | 878 us | 1.26 |
| sparse.coo tocsr 8e4 | 280 us | 220 us | 1.28 |
| linalg.eigvalsh 200 | 1.53 ms | 1.2 ms | 1.28 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 412 ms | 315 ms | 1.31 |
| spatial.KDTree query 300 of 3000 | 295 us | 224 us | 1.32 |
| fft.rfft 1e3 | 4.33 us | 3.27 us | 1.32 |
| stats.yeojohnson 1e4 | 2.35 ms | 1.77 ms | 1.33 |
| linalg.eigvals 200 | 7.18 ms | 5.39 ms | 1.33 |
| spatial.KDTree query 1e4 of 1e4 | 8.17 ms | 6.08 ms | 1.34 |
| linalg.inv 50 | 41.5 us | 30.7 us | 1.35 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 16.3 ms | 1.37 |
| stats.norm.cdf 1e5 | 1.11 ms | 815 us | 1.37 |
| linalg.eigh 500 | 87.2 ms | 63.3 ms | 1.38 |
| linalg.solve_toeplitz 1000 | 900 us | 648 us | 1.39 |
| linalg.eigvalsh 500 | 18.5 ms | 13.1 ms | 1.41 |
| linalg.cholesky 500 | 4.58 ms | 3.23 ms | 1.42 |
| sparse.kron 100 | 211 us | 148 us | 1.43 |
| linalg.solve_discrete_lyapunov 100 | 4.51 ms | 3.14 ms | 1.44 |
| cluster.whiten 1e5 | 2.25 ms | 1.56 ms | 1.44 |
| signal.fftconvolve 1e3x1e2 | 26.4 us | 18.2 us | 1.45 |
| special.jn_zeros 200 | 1.64 ms | 1.13 ms | 1.45 |
| stats.energy_distance 1e5 | 17.8 ms | 12.2 ms | 1.46 |
| stats.wasserstein_distance 1e5 | 17.9 ms | 12.2 ms | 1.47 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.95 ms | 3.95 ms | 1.50 |
| sparse.spsolve 2d 60x60 | 3.35 ms | 2.18 ms | 1.54 |
| stats.norm.cdf 1e6 | 13.7 ms | 8.82 ms | 1.55 |
| stats.kruskal 1e4 | 1.63 ms | 1.05 ms | 1.55 |
| linalg.svdvals 200 | 3.72 ms | 2.39 ms | 1.56 |
| special.exp1 1e5 | 16.6 ms | 10.6 ms | 1.56 |
| stats.tukey_hsd 1e3 | 25.2 ms | 16 ms | 1.57 |
| stats.sigmaclip 1e5 | 120 us | 75.6 us | 1.58 |
| linalg.eig 200 | 15.5 ms | 9.73 ms | 1.59 |
| linalg.logm 100 | 10.5 ms | 6.46 ms | 1.63 |
| stats.mannwhitneyu 1e5 | 12.5 ms | 7.57 ms | 1.65 |
| special.expi 1e5 | 8.28 ms | 4.93 ms | 1.68 |
| stats.norm.pdf 1e5 | 527 us | 310 us | 1.70 |
| linalg.solve pos 200 | 452 us | 261 us | 1.73 |
| sparse.csgraph.dijkstra all 1000 | 81 ms | 46.1 ms | 1.76 |
| linalg.null_space 200 | 8.25 ms | 4.67 ms | 1.77 |
| linalg.schur 200 | 13.4 ms | 7.6 ms | 1.77 |
| integrate.romb 65537 | 66.1 us | 37.4 us | 1.77 |
| optimize.root hybr 50 | 579 us | 327 us | 1.77 |
| integrate.simpson 1e5 | 82.4 us | 46.4 us | 1.78 |
| linalg.svd 200 | 8.21 ms | 4.57 ms | 1.80 |
| stats.laplace.pdf 1e5 | 491 us | 271 us | 1.81 |
| linalg.lstsq 400x200 | 7.87 ms | 4.29 ms | 1.84 |
| stats.expon.ppf 1e5 | 764 us | 409 us | 1.87 |
| linalg.expm 50 | 366 us | 194 us | 1.89 |
| optimize.least_squares exp 1000 | 491 us | 260 us | 1.89 |
| signal.convolve2d 512x512 | 7.28 ms | 3.83 ms | 1.90 |
| sparse.csgraph.johnson 300 | 7.42 ms | 3.9 ms | 1.90 |
| stats.pearsonr 1e5 | 361 us | 190 us | 1.90 |
| signal.convolve2d 128x128 | 470 us | 243 us | 1.93 |
| linalg.hessenberg 200 | 4.59 ms | 2.36 ms | 1.94 |
| linalg.solve 50 | 30.3 us | 15.3 us | 1.98 |
| special.logsumexp 1e6 | 4.61 ms | 2.32 ms | 1.99 |
| stats.theilslopes 1e3 | 32.3 ms | 16.1 ms | 2.01 |
| linalg.svdvals 500 | 46.4 ms | 22.7 ms | 2.05 |
| ndimage.sobel 512x512 | 1.89 ms | 921 us | 2.06 |
| linalg.solve pos 500 | 6.58 ms | 3.19 ms | 2.06 |
| ndimage.prewitt 512x512 | 1.9 ms | 913 us | 2.08 |
| linalg.svd 500 | 109 ms | 52.2 ms | 2.10 |
| linalg.qr 200 | 2.92 ms | 1.39 ms | 2.10 |
| linalg.sinm 100 | 11.2 ms | 5.19 ms | 2.16 |
| stats.logistic.cdf 1e5 | 725 us | 333 us | 2.18 |
| stats.linregress 1e5 | 341 us | 152 us | 2.25 |
| ndimage.uniform_filter 512x512 | 2.56 ms | 1.13 ms | 2.27 |
| linalg.det 200 | 668 us | 283 us | 2.36 |
| linalg.expm 500 | 421 ms | 177 ms | 2.37 |
| ndimage.uniform_filter 1024x1024 | 11.4 ms | 4.77 ms | 2.38 |
| stats.rankdata 1e5 | 5.29 ms | 2.21 ms | 2.40 |
| stats.ranksums 1e5 | 11.8 ms | 4.88 ms | 2.41 |
| stats.binned_statistic 1e5 | 968 us | 401 us | 2.41 |
| stats.ks_2samp 1e5 | 20.7 ms | 8.53 ms | 2.42 |
| linalg.qr 500 | 45.3 ms | 18.7 ms | 2.43 |
| spatial.ConvexHull 1e5 | 7.06 ms | 2.88 ms | 2.45 |
| ndimage.laplace 512x512 | 2.62 ms | 1.06 ms | 2.47 |
| linalg.lu_factor 200 | 698 us | 281 us | 2.49 |
| special.jv 1e5 | 32.1 ms | 12.8 ms | 2.51 |
| stats.zscore 1e6 | 1.49 ms | 585 us | 2.55 |
| signal.firwin 1001 | 60 us | 23.5 us | 2.55 |
| special.jv(2.5) 1e3 | 324 us | 126 us | 2.56 |
| sparse.cg tridiagonal 2000 | 235 us | 90.8 us | 2.59 |
| spatial.Delaunay 200 | 237 us | 88.4 us | 2.68 |
| sparse.spsolve tridiagonal 2000 | 247 us | 91.9 us | 2.69 |
| stats.spearmanr 1e5 | 12.3 ms | 4.53 ms | 2.70 |
| linalg.expm 200 | 28 ms | 10.3 ms | 2.71 |
| linalg.lu_factor 500 | 8.99 ms | 3.3 ms | 2.72 |
| linalg.det 500 | 9.12 ms | 3.33 ms | 2.74 |
| stats.norm.cdf 1e3 | 24.7 us | 8.81 us | 2.80 |
| stats.ks_1samp 1e5 | 5.31 ms | 1.85 ms | 2.87 |
| interpolate.BarycentricInterpolator 200 | 5.95 ms | 2.07 ms | 2.88 |
| linalg.inv 200 | 2.08 ms | 705 us | 2.95 |
| linalg.inv 500 | 28.1 ms | 9.47 ms | 2.97 |
| linalg.solve 200 | 828 us | 278 us | 2.98 |
| stats.mood 1e4 | 1.02 ms | 339 us | 3.00 |
| linalg.solve 500 | 9.87 ms | 3.2 ms | 3.09 |
| sparse.splu 2d 30x30 | 710 us | 228 us | 3.12 |
| stats.hmean 1e5 | 161 us | 51.5 us | 3.12 |
| signal.correlate 1e4x1e2 | 261 us | 82.9 us | 3.15 |
| signal.convolve 1e4x1e2 | 260 us | 82.4 us | 3.15 |
| sparse.spsolve 2d 30x30 | 718 us | 226 us | 3.17 |
| signal.welch 1e6 | 23.3 ms | 7.24 ms | 3.21 |
| stats.zscore 1e5 | 204 us | 59.9 us | 3.40 |
| spatial.ConvexHull 1e4 | 735 us | 184 us | 3.99 |
| signal.coherence 1e5 | 23.8 ms | 5.45 ms | 4.37 |
| stats.boxcox 1e4 | 5.75 ms | 1.31 ms | 4.40 |
| stats.sem 1e5 | 140 us | 30.5 us | 4.59 |
| stats.variation 1e5 | 187 us | 40.4 us | 4.63 |
| stats.ttest_rel 1e5 | 268 us | 57.5 us | 4.67 |
| spatial.distance_matrix 500x400 | 3.01 ms | 641 us | 4.69 |
| differentiate.hessian 4 | 7.45 ms | 1.58 ms | 4.71 |
| stats.ttest_ind welch 1e5 | 438 us | 81.7 us | 5.36 |
| stats.ttest_ind 1e5 | 443 us | 82.3 us | 5.38 |
| stats.ttest_1samp 1e5 | 265 us | 40.8 us | 6.50 |
| signal.csd 1e5 | 11.9 ms | 1.83 ms | 6.50 |
| stats.norm.logpdf 1e5 | 522 us | 76.4 us | 6.83 |
| signal.welch 2e4 | 1.26 ms | 175 us | 7.20 |
| stats.f_oneway 1e4 | 196 us | 26.8 us | 7.32 |
| optimize.direct rosen 2 | 3.92 ms | 472 us | 8.31 |
| signal.periodogram 1e5 | 5.15 ms | 558 us | 9.22 |
| stats.wilcoxon 1e3 | 208 us | 19.8 us | 10.50 |
| integrate.odeint 200 | 2.52 ms | 226 us | 11.13 |
| differentiate.jacobian 5 | 493 us | 39.8 us | 12.39 |
| signal.firwin 101 | 30.4 us | 2.36 us | 12.86 |
| stats.skew 1e6 | 36 ms | 2.34 ms | 15.41 |
| optimize.root hybr 10 | 160 us | 9.62 us | 16.59 |
| integrate.quad sin | 250 us | 11.2 us | 22.28 |
| integrate.quad oscillatory | 353 us | 15.2 us | 23.21 |
| stats.describe 1e5 | 7.52 ms | 280 us | 26.83 |
| stats.bartlett 1e4 | 222 us | 8.27 us | 26.85 |
| optimize.BFGS rosen_der 10 | 1.51 ms | 54.8 us | 27.60 |
| integrate.dblquad exp | 139 us | 4.75 us | 29.20 |
| stats.skew 1e5 | 3.68 ms | 117 us | 31.45 |
| stats.kurtosis 1e5 | 3.66 ms | 106 us | 34.44 |
| stats.normaltest 1e5 | 7.33 ms | 205 us | 35.74 |
| integrate.tanhsinh exp | 500 us | 13.5 us | 37.05 |
| cluster.leaves_list 500 | 62.1 us | 1.57 us | 39.67 |
| stats.jarque_bera 1e5 | 7.23 ms | 127 us | 56.69 |
| optimize.linprog 100x200 | 5.73 ms | 89.3 us | 64.15 |
| integrate.solve_ivp Radau vdp | 44.1 ms | 670 us | 65.88 |
| optimize.brentq | 5.64 us | 83 ns | 67.96 |
| special.struve(1.5) 1e5 | 394 ms | 5.7 ms | 69.00 |
| optimize.brenth | 5.79 us | 83 ns | 69.80 |
| optimize.bisect | 27.2 us | 380 ns | 71.51 |
| integrate.solve_ivp DOP853 | 23.2 ms | 290 us | 80.08 |
| signal.bessel sos order 8 | 718 us | 8.37 us | 85.79 |
| optimize.ridder | 8.34 us | 97 ns | 85.96 |
| integrate.solve_ivp RK45 | 24.2 ms | 274 us | 88.18 |
| integrate.solve_ivp RK23 | 52.2 ms | 587 us | 88.97 |
| optimize.BFGS rosen 10 | 5.64 ms | 61.5 us | 91.70 |
| optimize.Nelder-Mead rosen 5 | 2.39 ms | 22.8 us | 104.96 |
| integrate.solve_ivp BDF vdp | 32.8 ms | 291 us | 113.01 |
| optimize.fminbound | 31.5 us | 245 ns | 128.58 |
| optimize.linprog 30x50 | 1.06 ms | 8.09 us | 131.46 |
| optimize.minimize_scalar brent | 22.8 us | 153 ns | 149.26 |
| signal.ellip sos order 8 | 280 us | 1.88 us | 149.28 |
| integrate.quad_vec 3 | 226 us | 1.42 us | 158.83 |
| signal.butter bandpass sos order 4 | 249 us | 1.49 us | 167.58 |
| optimize.L-BFGS-B rosen 10 | 3.73 ms | 19.3 us | 193.22 |
| signal.cheby1 sos order 8 | 235 us | 1.16 us | 203.22 |
| signal.cheby2 sos order 8 | 255 us | 1.18 us | 217.21 |
| signal.butter sos order 8 | 232 us | 1.06 us | 218.10 |
| differentiate.derivative sin 1 | 296 us | 1.3 us | 227.47 |
| signal.butter ba order 8 | 71.6 us | 293 ns | 244.40 |
| optimize.Powell rosen 5 | 7.86 ms | 19.7 us | 398.20 |
| optimize.CG rosen 10 | 38.6 ms | 87.6 us | 441.30 |
| optimize.newton | 26.3 us | 56 ns | 469.75 |
