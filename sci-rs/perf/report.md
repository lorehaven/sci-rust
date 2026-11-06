447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.09**; sci-rs is faster in 205 cases, slower in 242.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| special.erfcx 1e5 | 208 us | 16 ms | 0.01 |
| integrate.fixed_quad 100 | 9.01 us | 345 us | 0.03 |
| special.dawsn 1e5 | 257 us | 8.16 ms | 0.03 |
| cluster.fcluster maxclust 500 | 58.3 us | 1.79 ms | 0.03 |
| stats.t.ppf(5) 1e5 | 16.8 ms | 476 ms | 0.04 |
| special.j1 1e5 | 886 us | 22.4 ms | 0.04 |
| special.j0 1e5 | 903 us | 22.7 ms | 0.04 |
| special.sici 1e5 | 1.18 ms | 24.5 ms | 0.05 |
| special.y0 1e5 | 1.18 ms | 22.8 ms | 0.05 |
| special.y1 1e5 | 1.16 ms | 22.3 ms | 0.05 |
| special.erfcinv 1e5 | 763 us | 14 ms | 0.05 |
| special.ndtri 1e5 | 610 us | 10.9 ms | 0.06 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.15 ms | 20.5 ms | 0.06 |
| special.erfinv 1e5 | 598 us | 9.27 ms | 0.06 |
| special.psi 1e5 | 687 us | 10.5 ms | 0.07 |
| sparse.csr tocsc 1e4 | 57.7 us | 810 us | 0.07 |
| special.erfi 1e5 | 596 us | 8.17 ms | 0.07 |
| stats.kendalltau 2000 | 154 us | 2.02 ms | 0.08 |
| sparse.csr transpose 1e4 | 63.2 us | 812 us | 0.08 |
| sparse.csgraph.connected_components 1e4 | 27 us | 347 us | 0.08 |
| spatial.pdist correlation 1000x10 | 826 us | 10.5 ms | 0.08 |
| special.ellipe 1e5 | 673 us | 7.34 ms | 0.09 |
| stats.norm.ppf 1e5 | 1.05 ms | 11.1 ms | 0.09 |
| special.ellipk 1e5 | 699 us | 6.96 ms | 0.10 |
| fft.dctn 512x512 | 725 us | 6.82 ms | 0.11 |
| special.roots_hermite 500 | 1.1 ms | 10.1 ms | 0.11 |
| special.i0e 1e5 | 2 ms | 18.1 ms | 0.11 |
| special.k0 1e5 | 2.18 ms | 18.3 ms | 0.12 |
| special.zetac 1e5 | 1.23 ms | 10.3 ms | 0.12 |
| sparse.csgraph.breadth_first_order 1e4 | 30.8 us | 254 us | 0.12 |
| special.k1 1e5 | 2.2 ms | 18 ms | 0.12 |
| special.i1 1e5 | 2.28 ms | 18.2 ms | 0.13 |
| spatial.KDTree query_pairs 2000 | 407 us | 3.24 ms | 0.13 |
| special.zeta 1e5 | 1.25 ms | 9.88 ms | 0.13 |
| ndimage.convolve 256x256 | 444 us | 3.48 ms | 0.13 |
| special.i0 1e5 | 2.37 ms | 18.4 ms | 0.13 |
| ndimage.correlate 256x256 | 461 us | 3.47 ms | 0.13 |
| sparse.diags 1e5 | 421 us | 2.95 ms | 0.14 |
| special.gamma 1e5 | 498 us | 3.42 ms | 0.15 |
| stats.iqr 1e5 | 448 us | 3.03 ms | 0.15 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 1.33 ms | 0.15 |
| fft.dct type1 1e5 | 2.28 ms | 15.1 ms | 0.15 |
| fft.dct type4 1e5 | 453 us | 2.91 ms | 0.16 |
| special.gamma 1e3 | 5.64 us | 34 us | 0.17 |
| spatial.KDTree count_neighbors 2000 | 755 us | 4.5 ms | 0.17 |
| optimize.lsq_linear 200x100 | 974 us | 5.63 ms | 0.17 |
| special.roots_legendre 1000 | 13.7 ms | 78 ms | 0.18 |
| fft.fftn 64x64x64 | 789 us | 4.42 ms | 0.18 |
| special.betainc(2,3) 1e6 | 18.2 ms | 99.5 ms | 0.18 |
| optimize.linear_sum_assignment 500 | 701 us | 3.79 ms | 0.18 |
| special.betainc 1e5 | 1.87 ms | 9.97 ms | 0.19 |
| ndimage.binary_opening 512x512 | 1.67 ms | 8.81 ms | 0.19 |
| ndimage.zoom order1 256x256 x2 | 2.33 ms | 12 ms | 0.19 |
| ndimage.label 512x512 | 624 us | 3.22 ms | 0.19 |
| special.betainc(2,3) 1e3 | 19 us | 98.1 us | 0.19 |
| signal.wiener 1e4 | 65.4 us | 330 us | 0.20 |
| signal.savgol_filter 1e5 | 488 us | 2.38 ms | 0.21 |
| spatial.pdist cosine 1000x10 | 808 us | 3.92 ms | 0.21 |
| fft.dct type3 1e5 | 456 us | 2.2 ms | 0.21 |
| sparse.csr matmul 1e4 | 409 us | 1.95 ms | 0.21 |
| fft.fht 1e4 | 541 us | 2.57 ms | 0.21 |
| fft.idct type2 1e5 | 475 us | 2.2 ms | 0.22 |
| cluster.linkage single 1000 | 1.12 ms | 5.1 ms | 0.22 |
| linalg.solve_banded 1e5 | 976 us | 4.4 ms | 0.22 |
| stats.beta.cdf(2,3) 1e5 | 2.24 ms | 10.1 ms | 0.22 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 9.63 ms | 0.24 |
| special.beta(2.5) 1e5 | 2.48 ms | 10.5 ms | 0.24 |
| fft.fft2 1024x1024 | 3.25 ms | 13.7 ms | 0.24 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 8.95 ms | 0.25 |
| signal.medfilt2d 256x256 | 2.81 ms | 11.4 ms | 0.25 |
| ndimage.percentile_filter 256x256 | 1.8 ms | 7.14 ms | 0.25 |
| ndimage.rank_filter 256x256 | 1.92 ms | 7.5 ms | 0.26 |
| ndimage.median_filter 256x256 k5 | 1.93 ms | 7.52 ms | 0.26 |
| special.softmax 1e6 | 910 us | 3.55 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 637 us | 2.45 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 736 us | 2.78 ms | 0.26 |
| interpolate.interp1d linear eval 1e6 | 1.86 ms | 6.94 ms | 0.27 |
| ndimage.shift 256x256 | 2.68 ms | 9.96 ms | 0.27 |
| fft.rfft2 1024x1024 | 2.57 ms | 9.49 ms | 0.27 |
| fft.fft2 256x256 | 155 us | 570 us | 0.27 |
| special.gammaln 1e5 | 686 us | 2.5 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.11 ms | 11.3 ms | 0.28 |
| signal.medfilt 1e5 | 723 us | 2.62 ms | 0.28 |
| special.gammaln 1e6 | 6.96 ms | 24.7 ms | 0.28 |
| special.roots_laguerre 500 | 3.33 ms | 11.7 ms | 0.28 |
| special.loggamma 1e5 | 712 us | 2.5 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 170 us | 585 us | 0.29 |
| interpolate.CubicSpline construct 1e5 | 1.56 ms | 5.35 ms | 0.29 |
| stats.median_abs_deviation 1e5 | 887 us | 3.05 ms | 0.29 |
| fft.fft2 512x512 | 649 us | 2.23 ms | 0.29 |
| fft.rfft2 256x256 | 129 us | 440 us | 0.29 |
| special.airy 1e5 | 16.9 ms | 57.3 ms | 0.30 |
| stats.beta.ppf(2,3) 1e5 | 36.1 ms | 121 ms | 0.30 |
| stats.t.pdf(5) 1e5 | 2.51 ms | 8.39 ms | 0.30 |
| special.fresnel 1e5 | 2.57 ms | 8.56 ms | 0.30 |
| special.betaincinv(2,3) 1e5 | 36.4 ms | 121 ms | 0.30 |
| signal.sosfilt 1e5 | 435 us | 1.44 ms | 0.30 |
| signal.oaconvolve 1e6x1e3 | 8.97 ms | 29.5 ms | 0.30 |
| special.gammaln 1e3 | 7.57 us | 24.8 us | 0.30 |
| ndimage.map_coordinates 128x128 2e4 | 879 us | 2.86 ms | 0.31 |
| sparse.eigsh 2d 30x30 | 5.16 ms | 16.6 ms | 0.31 |
| ndimage.sum_labels 256x256 | 197 us | 626 us | 0.32 |
| ndimage.affine_transform 256x256 | 3.06 ms | 9.61 ms | 0.32 |
| ndimage.rotate 128x128 | 852 us | 2.64 ms | 0.32 |
| linalg.solve_triangular 500 | 73.3 us | 227 us | 0.32 |
| signal.remez 101 | 153 us | 470 us | 0.33 |
| interpolate.make_interp_spline 1000 | 66.9 us | 203 us | 0.33 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 5.08 ms | 0.33 |
| interpolate.splrep 1000 | 67.1 us | 200 us | 0.34 |
| special.stdtr(5) 1e5 | 7.3 ms | 21.2 ms | 0.34 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.94 ms | 0.35 |
| special.softmax 1e5 | 99.5 us | 282 us | 0.35 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 446 us | 0.35 |
| spatial.Delaunay 2000 | 2.56 ms | 7.22 ms | 0.35 |
| fft.rfft2 512x512 | 572 us | 1.62 ms | 0.35 |
| fft.dct type2 1e6 | 6.31 ms | 17.6 ms | 0.36 |
| fftpack.dct 1e5 | 458 us | 1.27 ms | 0.36 |
| fft.dct 1e5 | 462 us | 1.26 ms | 0.37 |
| ndimage.gaussian_filter1d 512x512 | 1.08 ms | 2.95 ms | 0.37 |
| fftpack.dst 1e5 | 471 us | 1.28 ms | 0.37 |
| stats.chi2.ppf(4) 1e5 | 20.9 ms | 56.8 ms | 0.37 |
| fft.dst type2 1e5 | 473 us | 1.29 ms | 0.37 |
| spatial.cdist cityblock 1000x800 | 1.23 ms | 3.3 ms | 0.37 |
| special.gammaincinv(2.5) 1e5 | 26.7 ms | 71.5 ms | 0.37 |
| stats.gamma.ppf(2.5) 1e5 | 27.2 ms | 71.8 ms | 0.38 |
| sparse.svds 2d 30x30 | 6.74 ms | 17.5 ms | 0.39 |
| signal.freqz 8192 | 153 us | 395 us | 0.39 |
| special.log_softmax 1e5 | 95.1 us | 244 us | 0.39 |
| special.spence 1e5 | 1.01 ms | 2.57 ms | 0.39 |
| fft.dct type2 1e3 | 4.75 us | 12 us | 0.39 |
| stats.trim_mean 1e5 | 624 us | 1.52 ms | 0.41 |
| spatial.Voronoi 1000 | 2.38 ms | 5.8 ms | 0.41 |
| spatial.pdist cityblock 1000x10 | 779 us | 1.89 ms | 0.41 |
| stats.t.cdf(5) 1e5 | 9.64 ms | 23.1 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 783 us | 1.83 ms | 0.43 |
| linalg.solve_banded 1e3 | 18.3 us | 42.6 us | 0.43 |
| special.roots_laguerre 100 | 160 us | 372 us | 0.43 |
| stats.siegelslopes 1e3 | 5.88 ms | 13.6 ms | 0.43 |
| stats.shapiro 4000 | 147 us | 338 us | 0.43 |
| special.roots_hermite 100 | 136 us | 312 us | 0.44 |
| stats.gaussian_kde 500x2 | 1.24 ms | 2.81 ms | 0.44 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 28.9 ms | 0.45 |
| signal.sosfreqz 8192 | 614 us | 1.35 ms | 0.45 |
| signal.decimate 1e5 | 1.35 ms | 2.96 ms | 0.45 |
| interpolate.UnivariateSpline 500 | 1.35 ms | 2.9 ms | 0.47 |
| stats.gaussian_kde 1000 | 4.57 ms | 9.78 ms | 0.47 |
| spatial.cdist euclidean 500x400 | 289 us | 602 us | 0.48 |
| optimize.curve_fit exp 1000 | 173 us | 357 us | 0.48 |
| fft.fft 1e6 | 5.66 ms | 11.7 ms | 0.48 |
| special.roots_legendre 100 | 173 us | 345 us | 0.50 |
| fftpack.irfft 1e5 | 424 us | 834 us | 0.51 |
| ndimage.median_filter 128x128 k3 | 223 us | 434 us | 0.51 |
| optimize.linear_sum_assignment 100 | 34.9 us | 67.8 us | 0.51 |
| cluster.linkage complete 1000 | 3.17 ms | 6.04 ms | 0.52 |
| signal.spectrogram 1e5 | 513 us | 969 us | 0.53 |
| ndimage.median_filter 512x512 k3 | 3.62 ms | 6.78 ms | 0.53 |
| fftpack.shift 1e5 | 846 us | 1.57 ms | 0.54 |
| interpolate.CubicSpline eval 1e6 | 4.27 ms | 7.86 ms | 0.54 |
| fft.fft 10007 | 295 us | 539 us | 0.55 |
| cluster.linkage average 1000 | 3.22 ms | 5.85 ms | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 843 us | 1.52 ms | 0.55 |
| fft.irfft 1e5 | 446 us | 804 us | 0.55 |
| special.gammaincc(2.5) 1e5 | 5.57 ms | 10 ms | 0.55 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.47 ms | 9.84 ms | 0.56 |
| cluster.linkage ward 1000 | 3.65 ms | 6.54 ms | 0.56 |
| special.gammainc(2.5) 1e5 | 5.69 ms | 10 ms | 0.57 |
| ndimage.binary_fill_holes 256x256 | 547 us | 963 us | 0.57 |
| cluster.linkage ward 300 | 371 us | 650 us | 0.57 |
| special.gammainc(2.5) 1e6 | 57 ms | 99.8 ms | 0.57 |
| sparse.csgraph.floyd_warshall 300 | 8.23 ms | 14.1 ms | 0.58 |
| spatial.pdist euclidean 2000x3 | 2.86 ms | 4.91 ms | 0.58 |
| stats.gamma.cdf(2.5) 1e5 | 6.09 ms | 10.4 ms | 0.58 |
| cluster.cophenet 500 | 169 us | 289 us | 0.58 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.69 ms | 4.52 ms | 0.59 |
| spatial.squareform 1000 | 260 us | 436 us | 0.60 |
| spatial.pdist 500x3 | 187 us | 312 us | 0.60 |
| fftpack.cs_diff 1e5 | 826 us | 1.33 ms | 0.62 |
| interpolate.CubicSpline 2000 eval 1e5 | 520 us | 820 us | 0.63 |
| special.voigt_profile(1,0.5) 1e5 | 5.88 ms | 9.24 ms | 0.64 |
| stats.chi2.cdf(4) 1e5 | 3.14 ms | 4.9 ms | 0.64 |
| ndimage.morphological_gradient 256x256 | 895 us | 1.39 ms | 0.65 |
| fftpack.diff 1e5 | 825 us | 1.26 ms | 0.65 |
| fftpack.fft 1e5 | 452 us | 690 us | 0.65 |
| ndimage.maximum_filter 512x512 | 2.2 ms | 3.31 ms | 0.66 |
| fftpack.tilbert 1e5 | 833 us | 1.25 ms | 0.67 |
| signal.find_peaks 1e5 | 167 us | 249 us | 0.67 |
| ndimage.grey_erosion 256x256 | 461 us | 686 us | 0.67 |
| fft.fft 1e5 | 452 us | 661 us | 0.68 |
| ndimage.white_tophat 256x256 | 925 us | 1.34 ms | 0.69 |
| ndimage.grey_opening 256x256 | 919 us | 1.33 ms | 0.69 |
| fftpack.hilbert 1e5 | 827 us | 1.19 ms | 0.70 |
| spatial.KDTree build 1e4 | 1.38 ms | 1.98 ms | 0.70 |
| cluster.vq 1e5 | 1.99 ms | 2.84 ms | 0.70 |
| ndimage.spline_filter 256x256 | 706 us | 1 ms | 0.71 |
| cluster.linkage centroid 1000 | 4.26 ms | 6.04 ms | 0.71 |
| integrate.trapezoid 1e6 | 557 us | 785 us | 0.71 |
| signal.upfirdn 1e4 | 51.8 us | 73 us | 0.71 |
| differentiate.derivative sin 1e3 | 1.09 ms | 1.53 ms | 0.71 |
| optimize.nnls 200x100 | 14.1 us | 19.5 us | 0.72 |
| stats.gmean 1e5 | 142 us | 190 us | 0.74 |
| stats.lognorm.cdf(0.5) 1e5 | 1.25 ms | 1.68 ms | 0.75 |
| integrate.simpson 1e6 | 422 us | 563 us | 0.75 |
| signal.lfilter 1e5 | 375 us | 493 us | 0.76 |
| signal.lfilter 1e6 | 3.74 ms | 4.92 ms | 0.76 |
| ndimage.correlate1d 512x512 | 597 us | 775 us | 0.77 |
| signal.filtfilt 1e5 | 805 us | 1.03 ms | 0.78 |
| signal.fftconvolve 1e5x1e3 | 1.51 ms | 1.92 ms | 0.79 |
| special.erfc 1e5 | 678 us | 860 us | 0.79 |
| special.kv(2.5) 1e5 | 6.99 ms | 8.57 ms | 0.82 |
| special.expit 1e5 | 322 us | 390 us | 0.83 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 1.78 ms | 0.83 |
| fftpack.rfft 1e6 | 4.91 ms | 5.86 ms | 0.84 |
| special.roots_jacobi 200 | 844 us | 1.01 ms | 0.84 |
| linalg.sqrtm 100 | 2.05 ms | 2.44 ms | 0.84 |
| stats.levene 1e4 | 328 us | 387 us | 0.85 |
| special.logit 1e5 | 354 us | 417 us | 0.85 |
| signal.resample_poly 1e4 | 130 us | 152 us | 0.85 |
| ndimage.minimum_filter 512x512 | 2.34 ms | 2.75 ms | 0.85 |
| integrate.cumulative_trapezoid 1e6 | 2.99 ms | 3.51 ms | 0.85 |
| sparse.csr matvec 1e4 | 17 us | 19.8 us | 0.86 |
| spatial.pdist minkowski3 1000x10 | 35.4 ms | 41 ms | 0.86 |
| special.yv(1.5) 1e5 | 9.85 ms | 11.4 ms | 0.86 |
| fftpack.rfft 1e5 | 409 us | 471 us | 0.87 |
| special.erf 1e5 | 744 us | 855 us | 0.87 |
| special.erf 1e6 | 7.46 ms | 8.52 ms | 0.87 |
| special.ndtr 1e5 | 773 us | 877 us | 0.88 |
| cluster.kmeans 1e4 | 2.43 ms | 2.73 ms | 0.89 |
| ndimage.gaussian_filter 128x128 | 149 us | 166 us | 0.89 |
| signal.resample 1e5 | 722 us | 807 us | 0.90 |
| cluster.kmeans2 1e4 | 1.33 ms | 1.48 ms | 0.90 |
| special.iv(2.5) 1e5 | 7.84 ms | 8.66 ms | 0.90 |
| signal.hilbert 1e5 | 1.37 ms | 1.51 ms | 0.91 |
| spatial.procrustes 1000x3 | 59.5 us | 65.3 us | 0.91 |
| linalg.norm 500 | 120 us | 129 us | 0.93 |
| integrate.trapezoid 1e5 | 61 us | 65.6 us | 0.93 |
| special.logsumexp 1e5 | 216 us | 233 us | 0.93 |
| fft.fft 1e3 | 4.34 us | 4.65 us | 0.93 |
| special.erf 1e3 | 8.16 us | 8.73 us | 0.93 |
| stats.ecdf 1e5 | 1.51 ms | 1.57 ms | 0.96 |
| sparse.gmres 2d 100x100 | 105 ms | 110 ms | 0.96 |
| special.expn(2) 1e5 | 11.4 ms | 11.5 ms | 0.99 |
| linalg.pinv 200 | 10.7 ms | 10.7 ms | 0.99 |
| fft.rfft 1e6 | 5.21 ms | 5.12 ms | 1.02 |
| fft.rfft 1e5 | 433 us | 420 us | 1.03 |
| linalg.svd 50 | 254 us | 246 us | 1.03 |
| ndimage.gaussian_laplace 256x256 | 1.31 ms | 1.26 ms | 1.04 |
| signal.detrend 1e5 | 1.15 ms | 1.1 ms | 1.05 |
| ndimage.gaussian_filter 512x512 | 3.66 ms | 3.47 ms | 1.06 |
| integrate.cumulative_trapezoid 1e5 | 286 us | 270 us | 1.06 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.36 ms | 1.28 ms | 1.06 |
| stats.shapiro 1e3 | 89.9 us | 84.5 us | 1.06 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.5 ms | 1.08 |
| linalg.solve_sylvester 100 | 4.52 ms | 4.13 ms | 1.09 |
| ndimage.gaussian_filter 1024x1024 | 14.8 ms | 13.5 ms | 1.10 |
| linalg.polar 200 | 11.7 ms | 10.6 ms | 1.10 |
| linalg.solve_toeplitz 5000 | 22.7 ms | 20.6 ms | 1.10 |
| sparse.bicgstab 2d 100x100 | 10.8 ms | 9.77 ms | 1.11 |
| linalg.solve_toeplitz 1000 | 905 us | 817 us | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 455 us | 409 us | 1.11 |
| fft.ifft 1e5 | 768 us | 687 us | 1.12 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.2 ms | 29.6 ms | 1.12 |
| special.log_ndtr 1e5 | 1.25 ms | 1.11 ms | 1.13 |
| sparse.minres 2d 100x100 | 7.11 ms | 6.28 ms | 1.13 |
| linalg.eigh 200 | 9.16 ms | 8 ms | 1.14 |
| interpolate.pchip construct 1e5 | 906 us | 781 us | 1.16 |
| linalg.solve_continuous_lyapunov 100 | 2.97 ms | 2.54 ms | 1.17 |
| linalg.sqrtm 200 | 17.4 ms | 14.8 ms | 1.17 |
| signal.lfilter 1e3 | 5.89 us | 4.98 us | 1.18 |
| sparse.cg 2d 100x100 | 7.53 ms | 6.23 ms | 1.21 |
| linalg.eigvalsh 200 | 1.51 ms | 1.23 ms | 1.22 |
| linalg.eig 50 | 242 us | 197 us | 1.23 |
| interpolate.akima construct 1e5 | 1.04 ms | 841 us | 1.23 |
| linalg.norm 200 | 20.3 us | 16.4 us | 1.24 |
| linalg.cholesky 200 | 340 us | 274 us | 1.24 |
| stats.norm.sf 1e5 | 1.14 ms | 887 us | 1.28 |
| sparse.coo tocsr 8e4 | 283 us | 221 us | 1.28 |
| stats.yeojohnson 1e4 | 2.35 ms | 1.8 ms | 1.31 |
| spatial.KDTree query 300 of 3000 | 298 us | 227 us | 1.31 |
| linalg.inv 50 | 41.6 us | 31.5 us | 1.32 |
| linalg.eigvals 200 | 7.19 ms | 5.43 ms | 1.32 |
| fft.rfft 1e3 | 4.33 us | 3.26 us | 1.33 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 420 ms | 316 ms | 1.33 |
| linalg.eigh 500 | 88.7 ms | 64.9 ms | 1.37 |
| linalg.eigvalsh 500 | 18.6 ms | 13.5 ms | 1.39 |
| stats.norm.cdf 1e5 | 1.14 ms | 824 us | 1.39 |
| linalg.cholesky 500 | 4.67 ms | 3.31 ms | 1.41 |
| spatial.KDTree query 1e4 of 1e4 | 8.31 ms | 5.86 ms | 1.42 |
| cluster.whiten 1e5 | 2.27 ms | 1.58 ms | 1.44 |
| linalg.solve_discrete_lyapunov 100 | 4.57 ms | 3.18 ms | 1.44 |
| stats.wasserstein_distance 1e5 | 17.9 ms | 12.5 ms | 1.44 |
| stats.energy_distance 1e5 | 18 ms | 12.5 ms | 1.44 |
| special.jn_zeros 200 | 1.66 ms | 1.15 ms | 1.45 |
| sparse.kron 100 | 211 us | 144 us | 1.46 |
| signal.fftconvolve 1e3x1e2 | 27.1 us | 18.3 us | 1.48 |
| ndimage.distance_transform_edt 128x128 | 288 us | 193 us | 1.49 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.3 ms | 8.2 ms | 1.50 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 8.12 ms | 1.51 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.91 ms | 3.9 ms | 1.51 |
| linalg.svdvals 200 | 3.74 ms | 2.46 ms | 1.52 |
| stats.kruskal 1e4 | 1.63 ms | 1.06 ms | 1.53 |
| stats.sigmaclip 1e5 | 119 us | 77.2 us | 1.54 |
| special.exp1 1e5 | 16.8 ms | 10.8 ms | 1.55 |
| stats.tukey_hsd 1e3 | 25.5 ms | 16.3 ms | 1.57 |
| sparse.spsolve 2d 60x60 | 3.38 ms | 2.15 ms | 1.57 |
| stats.norm.cdf 1e6 | 14.1 ms | 8.93 ms | 1.58 |
| linalg.eig 200 | 15.5 ms | 9.77 ms | 1.59 |
| stats.mannwhitneyu 1e5 | 12.4 ms | 7.7 ms | 1.62 |
| linalg.logm 100 | 10.5 ms | 6.49 ms | 1.63 |
| special.expi 1e5 | 8.43 ms | 5.01 ms | 1.68 |
| linalg.solve pos 200 | 454 us | 266 us | 1.71 |
| stats.norm.pdf 1e5 | 536 us | 313 us | 1.71 |
| integrate.romb 65537 | 66 us | 38.2 us | 1.73 |
| integrate.simpson 1e5 | 81 us | 46.7 us | 1.73 |
| linalg.null_space 200 | 8.15 ms | 4.7 ms | 1.74 |
| cluster.optimal_leaf_ordering 200 | 5.75 ms | 3.3 ms | 1.74 |
| linalg.svd 200 | 8.17 ms | 4.69 ms | 1.74 |
| linalg.schur 200 | 13.4 ms | 7.68 ms | 1.74 |
| optimize.root hybr 50 | 579 us | 328 us | 1.76 |
| sparse.csgraph.dijkstra all 1000 | 82 ms | 46.1 ms | 1.78 |
| stats.laplace.pdf 1e5 | 494 us | 273 us | 1.81 |
| linalg.lstsq 400x200 | 7.89 ms | 4.33 ms | 1.82 |
| stats.expon.ppf 1e5 | 768 us | 417 us | 1.84 |
| stats.pearsonr 1e5 | 360 us | 195 us | 1.85 |
| linalg.hessenberg 200 | 4.55 ms | 2.43 ms | 1.87 |
| optimize.least_squares exp 1000 | 495 us | 263 us | 1.88 |
| sparse.csgraph.johnson 300 | 7.41 ms | 3.89 ms | 1.90 |
| signal.convolve2d 128x128 | 471 us | 245 us | 1.92 |
| linalg.qr 200 | 2.74 ms | 1.41 ms | 1.94 |
| signal.convolve2d 512x512 | 7.14 ms | 3.65 ms | 1.95 |
| stats.theilslopes 1e3 | 32 ms | 16.4 ms | 1.95 |
| special.logsumexp 1e6 | 4.57 ms | 2.34 ms | 1.96 |
| linalg.solve 50 | 30.3 us | 15.4 us | 1.97 |
| linalg.expm 50 | 379 us | 192 us | 1.97 |
| linalg.solve pos 500 | 6.52 ms | 3.24 ms | 2.01 |
| linalg.svd 500 | 110 ms | 53.3 ms | 2.07 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.77 ms | 1.32 ms | 2.09 |
| linalg.svdvals 500 | 48.1 ms | 22.9 ms | 2.10 |
| stats.logistic.cdf 1e5 | 729 us | 338 us | 2.16 |
| linalg.sinm 100 | 11.3 ms | 5.18 ms | 2.18 |
| stats.linregress 1e5 | 342 us | 155 us | 2.21 |
| linalg.det 200 | 676 us | 297 us | 2.27 |
| linalg.lu_factor 200 | 674 us | 292 us | 2.31 |
| stats.ks_2samp 1e5 | 20.7 ms | 8.78 ms | 2.35 |
| stats.rankdata 1e5 | 5.35 ms | 2.25 ms | 2.38 |
| stats.binned_statistic 1e5 | 985 us | 407 us | 2.42 |
| linalg.expm 500 | 423 ms | 174 ms | 2.43 |
| stats.ranksums 1e5 | 12 ms | 4.96 ms | 2.43 |
| linalg.qr 500 | 45.9 ms | 18.7 ms | 2.45 |
| special.jv 1e5 | 32.4 ms | 13 ms | 2.49 |
| ndimage.prewitt 512x512 | 1.96 ms | 786 us | 2.50 |
| ndimage.sobel 512x512 | 2 ms | 791 us | 2.53 |
| special.jv(2.5) 1e3 | 326 us | 128 us | 2.54 |
| spatial.ConvexHull 1e5 | 7.3 ms | 2.85 ms | 2.56 |
| stats.zscore 1e6 | 1.54 ms | 597 us | 2.57 |
| sparse.cg tridiagonal 2000 | 235 us | 91.4 us | 2.58 |
| ndimage.uniform_filter 1024x1024 | 11.4 ms | 4.36 ms | 2.61 |
| signal.firwin 1001 | 61.1 us | 23.4 us | 2.62 |
| stats.spearmanr 1e5 | 12.3 ms | 4.63 ms | 2.66 |
| sparse.spsolve tridiagonal 2000 | 248 us | 92.3 us | 2.68 |
| linalg.expm 200 | 27.6 ms | 10.2 ms | 2.71 |
| ndimage.laplace 512x512 | 2.5 ms | 916 us | 2.73 |
| ndimage.uniform_filter 512x512 | 2.71 ms | 993 us | 2.73 |
| spatial.Delaunay 200 | 241 us | 87.6 us | 2.75 |
| linalg.solve 200 | 829 us | 297 us | 2.79 |
| stats.norm.cdf 1e3 | 24.9 us | 8.9 us | 2.80 |
| interpolate.splev 1e5 | 2.62 ms | 924 us | 2.83 |
| stats.ks_1samp 1e5 | 5.4 ms | 1.9 ms | 2.84 |
| interpolate.BSpline eval 1e5 | 2.65 ms | 918 us | 2.89 |
| stats.mood 1e4 | 1.02 ms | 345 us | 2.95 |
| signal.convolve 1e4x1e2 | 262 us | 87.3 us | 3.00 |
| linalg.inv 200 | 2.03 ms | 674 us | 3.02 |
| stats.hmean 1e5 | 162 us | 53 us | 3.06 |
| linalg.det 500 | 9.29 ms | 3.03 ms | 3.07 |
| linalg.lu_factor 500 | 9.24 ms | 3 ms | 3.08 |
| interpolate.BarycentricInterpolator 200 | 6.53 ms | 2.08 ms | 3.14 |
| linalg.solve 500 | 9.88 ms | 3.05 ms | 3.23 |
| sparse.spsolve 2d 30x30 | 723 us | 222 us | 3.25 |
| sparse.splu 2d 30x30 | 726 us | 223 us | 3.25 |
| linalg.inv 500 | 27.7 ms | 8.46 ms | 3.28 |
| stats.zscore 1e5 | 203 us | 59.9 us | 3.40 |
| signal.welch 1e6 | 24.4 ms | 7.14 ms | 3.42 |
| signal.correlate 1e4x1e2 | 266 us | 72.1 us | 3.69 |
| spatial.ConvexHull 1e4 | 762 us | 183 us | 4.17 |
| signal.coherence 1e5 | 24.2 ms | 5.61 ms | 4.32 |
| stats.boxcox 1e4 | 5.79 ms | 1.33 ms | 4.36 |
| stats.sem 1e5 | 138 us | 30.9 us | 4.47 |
| stats.variation 1e5 | 187 us | 40.9 us | 4.57 |
| stats.ttest_rel 1e5 | 268 us | 58.7 us | 4.58 |
| differentiate.hessian 4 | 7.65 ms | 1.61 ms | 4.75 |
| spatial.distance_matrix 500x400 | 3.06 ms | 642 us | 4.76 |
| stats.ttest_ind welch 1e5 | 434 us | 83.3 us | 5.21 |
| stats.ttest_ind 1e5 | 435 us | 83.2 us | 5.23 |
| interpolate.make_smoothing_spline 300 | 1.48 ms | 236 us | 6.29 |
| stats.ttest_1samp 1e5 | 264 us | 41.3 us | 6.39 |
| signal.csd 1e5 | 12.4 ms | 1.86 ms | 6.66 |
| stats.f_oneway 1e4 | 196 us | 29.1 us | 6.73 |
| stats.norm.logpdf 1e5 | 526 us | 77.5 us | 6.79 |
| signal.welch 2e4 | 1.25 ms | 182 us | 6.84 |
| optimize.direct rosen 2 | 3.9 ms | 469 us | 8.31 |
| signal.periodogram 1e5 | 5.3 ms | 566 us | 9.37 |
| stats.wilcoxon 1e3 | 206 us | 19.2 us | 10.75 |
| integrate.odeint 200 | 2.58 ms | 226 us | 11.40 |
| differentiate.jacobian 5 | 499 us | 41.9 us | 11.91 |
| stats.skew 1e6 | 36.6 ms | 3.05 ms | 11.98 |
| signal.firwin 101 | 31 us | 2.38 us | 13.04 |
| optimize.root hybr 10 | 158 us | 9.47 us | 16.70 |
| integrate.quad sin | 246 us | 11.4 us | 21.58 |
| integrate.quad oscillatory | 337 us | 15.5 us | 21.71 |
| stats.bartlett 1e4 | 220 us | 8.56 us | 25.67 |
| stats.describe 1e5 | 7.56 ms | 283 us | 26.74 |
| optimize.BFGS rosen_der 10 | 1.49 ms | 54.6 us | 27.26 |
| integrate.dblquad exp | 140 us | 4.79 us | 29.14 |
| stats.skew 1e5 | 3.71 ms | 118 us | 31.45 |
| stats.normaltest 1e5 | 7.4 ms | 223 us | 33.21 |
| stats.kurtosis 1e5 | 3.68 ms | 109 us | 33.79 |
| integrate.tanhsinh exp | 493 us | 13.7 us | 35.92 |
| cluster.leaves_list 500 | 62.1 us | 1.57 us | 39.64 |
| stats.jarque_bera 1e5 | 7.35 ms | 130 us | 56.49 |
| integrate.solve_ivp Radau vdp | 43.9 ms | 729 us | 60.22 |
| optimize.linprog 100x200 | 5.77 ms | 84.9 us | 67.98 |
| special.struve(1.5) 1e5 | 394 ms | 5.8 ms | 68.02 |
| optimize.brentq | 5.78 us | 84 ns | 68.80 |
| optimize.brenth | 5.79 us | 83 ns | 69.75 |
| optimize.bisect | 26.5 us | 379 ns | 70.03 |
| integrate.solve_ivp DOP853 | 23 ms | 299 us | 76.95 |
| optimize.ridder | 8.05 us | 98 ns | 82.10 |
| integrate.solve_ivp RK23 | 52.7 ms | 615 us | 85.62 |
| integrate.solve_ivp RK45 | 24.3 ms | 282 us | 86.45 |
| signal.bessel sos order 8 | 728 us | 8.35 us | 87.24 |
| optimize.BFGS rosen 10 | 5.69 ms | 63.4 us | 89.75 |
| optimize.Nelder-Mead rosen 5 | 2.37 ms | 20.5 us | 115.95 |
| integrate.solve_ivp BDF vdp | 33.2 ms | 280 us | 118.46 |
| optimize.fminbound | 31.8 us | 247 ns | 128.91 |
| optimize.linprog 30x50 | 1.06 ms | 7.76 us | 136.39 |
| optimize.minimize_scalar brent | 22.8 us | 154 ns | 148.21 |
| signal.ellip sos order 8 | 288 us | 1.93 us | 149.49 |
| integrate.quad_vec 3 | 233 us | 1.43 us | 162.77 |
| signal.butter bandpass sos order 4 | 250 us | 1.48 us | 169.67 |
| optimize.L-BFGS-B rosen 10 | 3.74 ms | 20.1 us | 185.67 |
| signal.cheby1 sos order 8 | 240 us | 1.15 us | 209.03 |
| signal.butter sos order 8 | 232 us | 1.08 us | 214.12 |
| signal.cheby2 sos order 8 | 259 us | 1.2 us | 216.48 |
| differentiate.derivative sin 1 | 300 us | 1.32 us | 227.29 |
| signal.butter ba order 8 | 72.7 us | 290 ns | 250.57 |
| optimize.CG rosen 10 | 38.9 ms | 111 us | 350.74 |
| optimize.Powell rosen 5 | 7.95 ms | 17.5 us | 455.09 |
| optimize.newton | 26.3 us | 56 ns | 469.96 |
