447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.63**; sci-rs is faster in 262 cases, slower in 185.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 18.3 ms | 0.06 |
| stats.t.ppf(5) 1e5 | 16.8 ms | 190 ms | 0.09 |
| sparse.csgraph.breadth_first_order 1e4 | 30.8 us | 258 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 399 us | 3.33 ms | 0.12 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 1.31 ms | 0.15 |
| optimize.lsq_linear 200x100 | 967 us | 6.38 ms | 0.15 |
| optimize.linear_sum_assignment 500 | 691 us | 4.06 ms | 0.17 |
| spatial.KDTree count_neighbors 2000 | 757 us | 4.41 ms | 0.17 |
| sparse.csr matmul 1e4 | 407 us | 2.36 ms | 0.17 |
| ndimage.label 512x512 | 635 us | 3.32 ms | 0.19 |
| ndimage.zoom order1 256x256 x2 | 2.3 ms | 12 ms | 0.19 |
| signal.wiener 1e4 | 65.8 us | 337 us | 0.20 |
| ndimage.binary_opening 512x512 | 1.78 ms | 8.81 ms | 0.20 |
| signal.savgol_filter 1e5 | 483 us | 2.36 ms | 0.20 |
| cluster.linkage single 1000 | 1.09 ms | 5.25 ms | 0.21 |
| linalg.solve_banded 1e5 | 994 us | 4.3 ms | 0.23 |
| sparse.csgraph.connected_components 1e4 | 27.1 us | 110 us | 0.25 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 8.9 ms | 0.25 |
| signal.medfilt2d 256x256 | 2.82 ms | 11.3 ms | 0.25 |
| signal.medfilt 1e5 | 714 us | 2.76 ms | 0.26 |
| fft.dctn 512x512 | 727 us | 2.8 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 731 us | 2.82 ms | 0.26 |
| interpolate.interp1d linear eval 1e6 | 1.78 ms | 6.83 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 656 us | 2.46 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.03 ms | 11.2 ms | 0.27 |
| ndimage.shift 256x256 | 2.69 ms | 9.72 ms | 0.28 |
| interpolate.CubicSpline construct 1e5 | 1.5 ms | 5.32 ms | 0.28 |
| optimize.isotonic_regression 1e5 | 167 us | 580 us | 0.29 |
| special.betainc(2,3) 1e6 | 18.2 ms | 61.7 ms | 0.29 |
| fft.dct type1 1e5 | 2.26 ms | 7.65 ms | 0.30 |
| sparse.eigsh 2d 30x30 | 4.94 ms | 16.6 ms | 0.30 |
| signal.sosfilt 1e5 | 430 us | 1.43 ms | 0.30 |
| interpolate.make_interp_spline 1000 | 66.8 us | 220 us | 0.30 |
| ndimage.sum_labels 256x256 | 193 us | 630 us | 0.31 |
| linalg.solve_triangular 500 | 71 us | 231 us | 0.31 |
| special.betainc(2,3) 1e3 | 19 us | 60.9 us | 0.31 |
| special.betainc 1e5 | 1.87 ms | 5.95 ms | 0.31 |
| signal.remez 101 | 152 us | 473 us | 0.32 |
| ndimage.map_coordinates 128x128 2e4 | 924 us | 2.83 ms | 0.33 |
| ndimage.affine_transform 256x256 | 3.22 ms | 9.61 ms | 0.33 |
| interpolate.splrep 1000 | 66.4 us | 197 us | 0.34 |
| spatial.Delaunay 2000 | 2.52 ms | 7.26 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.93 ms | 0.35 |
| ndimage.rotate 128x128 | 917 us | 2.63 ms | 0.35 |
| sparse.reverse_cuthill_mckee 1e4 | 156 us | 443 us | 0.35 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.33 ms | 0.36 |
| ndimage.rank_filter 256x256 | 1.87 ms | 5.15 ms | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.87 ms | 5.13 ms | 0.36 |
| stats.beta.cdf(2,3) 1e5 | 2.22 ms | 6.06 ms | 0.37 |
| ndimage.percentile_filter 256x256 | 1.78 ms | 4.78 ms | 0.37 |
| signal.freqz 8192 | 150 us | 393 us | 0.38 |
| spatial.Voronoi 1000 | 2.34 ms | 6.01 ms | 0.39 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 5.71 ms | 0.40 |
| stats.trim_mean 1e5 | 615 us | 1.52 ms | 0.40 |
| spatial.pdist cityblock 1000x10 | 771 us | 1.9 ms | 0.41 |
| signal.oaconvolve 1e6x1e3 | 9.13 ms | 22 ms | 0.42 |
| fft.fft2 1024x1024 | 3.05 ms | 7.28 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 777 us | 1.84 ms | 0.42 |
| linalg.solve_banded 1e3 | 18.4 us | 42.2 us | 0.44 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.79 ms | 0.44 |
| signal.decimate 1e5 | 1.3 ms | 2.94 ms | 0.44 |
| signal.sosfreqz 8192 | 608 us | 1.35 ms | 0.45 |
| fft.fft2 512x512 | 652 us | 1.44 ms | 0.45 |
| special.softmax 1e6 | 896 us | 1.98 ms | 0.45 |
| fft.rfft2 256x256 | 128 us | 278 us | 0.46 |
| sparse.svds 2d 30x30 | 8.06 ms | 17.4 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.54 ms | 9.73 ms | 0.47 |
| spatial.cdist euclidean 500x400 | 286 us | 611 us | 0.47 |
| optimize.curve_fit exp 1000 | 169 us | 357 us | 0.47 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 2.78 ms | 0.48 |
| fft.fftn 64x64x64 | 800 us | 1.65 ms | 0.48 |
| fft.fft2 256x256 | 153 us | 312 us | 0.49 |
| optimize.linear_sum_assignment 100 | 34.5 us | 70.2 us | 0.49 |
| fft.fft 1e6 | 5.52 ms | 11.2 ms | 0.49 |
| cluster.linkage complete 1000 | 3.08 ms | 6.21 ms | 0.50 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.33 ms | 10.5 ms | 0.51 |
| signal.spectrogram 1e5 | 520 us | 1 ms | 0.52 |
| fft.rfft2 512x512 | 568 us | 1.08 ms | 0.53 |
| interpolate.CubicSpline eval 1e6 | 4.19 ms | 7.97 ms | 0.53 |
| cluster.linkage average 1000 | 3.24 ms | 6.06 ms | 0.53 |
| fft.fft 10007 | 293 us | 547 us | 0.54 |
| cluster.linkage ward 1000 | 3.63 ms | 6.75 ms | 0.54 |
| special.erfcx 1e5 | 208 us | 383 us | 0.54 |
| stats.weibull_min.cdf(1.5) 1e5 | 849 us | 1.51 ms | 0.56 |
| cluster.cophenet 500 | 167 us | 295 us | 0.57 |
| fftpack.dst 1e5 | 472 us | 834 us | 0.57 |
| fft.rfft2 1024x1024 | 2.58 ms | 4.53 ms | 0.57 |
| fft.dst type2 1e5 | 471 us | 825 us | 0.57 |
| sparse.csr tocsc 1e4 | 57.1 us | 98.6 us | 0.58 |
| special.betaincinv(2,3) 1e5 | 35.4 ms | 61.1 ms | 0.58 |
| ndimage.binary_fill_holes 256x256 | 560 us | 963 us | 0.58 |
| sparse.csgraph.floyd_warshall 300 | 8.19 ms | 14.1 ms | 0.58 |
| cluster.linkage ward 300 | 379 us | 645 us | 0.59 |
| stats.beta.ppf(2,3) 1e5 | 35.9 ms | 60.9 ms | 0.59 |
| spatial.pdist euclidean 2000x3 | 2.82 ms | 4.72 ms | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.65 ms | 4.41 ms | 0.60 |
| ndimage.maximum_filter 512x512 | 2.37 ms | 3.94 ms | 0.60 |
| fft.dct type2 1e6 | 6.01 ms | 9.92 ms | 0.61 |
| special.stdtr(5) 1e5 | 7.28 ms | 11.8 ms | 0.62 |
| special.roots_laguerre 500 | 3.36 ms | 5.41 ms | 0.62 |
| spatial.squareform 1000 | 255 us | 409 us | 0.62 |
| spatial.pdist 500x3 | 187 us | 298 us | 0.63 |
| special.roots_legendre 1000 | 13.7 ms | 21.8 ms | 0.63 |
| signal.find_peaks 1e5 | 158 us | 251 us | 0.63 |
| interpolate.CubicSpline 2000 eval 1e5 | 528 us | 836 us | 0.63 |
| fftpack.shift 1e5 | 837 us | 1.33 ms | 0.63 |
| special.voigt_profile(1,0.5) 1e5 | 5.87 ms | 9.24 ms | 0.64 |
| fftpack.dct 1e5 | 459 us | 716 us | 0.64 |
| fft.dct 1e5 | 461 us | 714 us | 0.65 |
| spatial.pdist cosine 1000x10 | 801 us | 1.23 ms | 0.65 |
| ndimage.morphological_gradient 256x256 | 874 us | 1.34 ms | 0.65 |
| sparse.csr transpose 1e4 | 62.9 us | 95.9 us | 0.66 |
| fftpack.fft 1e5 | 449 us | 679 us | 0.66 |
| fft.idct type2 1e5 | 473 us | 706 us | 0.67 |
| ndimage.white_tophat 256x256 | 923 us | 1.37 ms | 0.67 |
| ndimage.grey_opening 256x256 | 913 us | 1.35 ms | 0.67 |
| spatial.KDTree build 1e4 | 1.34 ms | 1.97 ms | 0.68 |
| fft.dct type3 1e5 | 455 us | 667 us | 0.68 |
| special.softmax 1e5 | 95.9 us | 140 us | 0.68 |
| special.log_softmax 1e5 | 91.3 us | 133 us | 0.68 |
| differentiate.derivative sin 1e3 | 1.07 ms | 1.55 ms | 0.69 |
| signal.upfirdn 1e4 | 51.2 us | 73.6 us | 0.70 |
| cluster.linkage centroid 1000 | 4.24 ms | 6.08 ms | 0.70 |
| cluster.vq 1e5 | 1.98 ms | 2.84 ms | 0.70 |
| spatial.pdist correlation 1000x10 | 818 us | 1.17 ms | 0.70 |
| stats.t.cdf(5) 1e5 | 9.64 ms | 13.8 ms | 0.70 |
| special.dawsn 1e5 | 273 us | 389 us | 0.70 |
| special.erfinv 1e5 | 593 us | 841 us | 0.71 |
| fft.fft 1e5 | 453 us | 642 us | 0.71 |
| stats.gmean 1e5 | 138 us | 191 us | 0.72 |
| ndimage.spline_filter 256x256 | 727 us | 999 us | 0.73 |
| fft.dct type2 1e3 | 4.81 us | 6.61 us | 0.73 |
| optimize.nnls 200x100 | 13.9 us | 19 us | 0.73 |
| fftpack.cs_diff 1e5 | 825 us | 1.1 ms | 0.75 |
| signal.lfilter 1e6 | 3.72 ms | 4.92 ms | 0.76 |
| signal.lfilter 1e5 | 371 us | 491 us | 0.76 |
| signal.filtfilt 1e5 | 790 us | 1.04 ms | 0.76 |
| special.roots_laguerre 100 | 162 us | 212 us | 0.76 |
| integrate.trapezoid 1e6 | 548 us | 710 us | 0.77 |
| special.roots_legendre 100 | 171 us | 219 us | 0.78 |
| ndimage.grey_erosion 256x256 | 457 us | 584 us | 0.78 |
| stats.lognorm.cdf(0.5) 1e5 | 1.22 ms | 1.53 ms | 0.80 |
| fftpack.rfft 1e6 | 4.79 ms | 6.02 ms | 0.80 |
| signal.resample_poly 1e4 | 125 us | 155 us | 0.81 |
| fftpack.tilbert 1e5 | 823 us | 1.01 ms | 0.82 |
| special.expit 1e5 | 320 us | 390 us | 0.82 |
| fftpack.diff 1e5 | 823 us | 1 ms | 0.82 |
| integrate.cumulative_trapezoid 1e6 | 2.77 ms | 3.36 ms | 0.82 |
| linalg.sqrtm 100 | 2.02 ms | 2.45 ms | 0.83 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.78 ms | 0.83 |
| ndimage.minimum_filter 512x512 | 3 ms | 3.61 ms | 0.83 |
| integrate.simpson 1e6 | 418 us | 504 us | 0.83 |
| fftpack.irfft 1e5 | 424 us | 509 us | 0.83 |
| special.logit 1e5 | 349 us | 417 us | 0.84 |
| fftpack.rfft 1e5 | 412 us | 489 us | 0.84 |
| linalg.norm 500 | 119 us | 141 us | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.8 ms | 41.1 ms | 0.85 |
| sparse.csr matvec 1e4 | 16.7 us | 19.6 us | 0.85 |
| special.airy 1e5 | 16.8 ms | 19.7 ms | 0.85 |
| special.yv(1.5) 1e5 | 9.84 ms | 11.4 ms | 0.86 |
| spatial.procrustes 1000x3 | 59.1 us | 68.1 us | 0.87 |
| special.roots_jacobi 200 | 857 us | 975 us | 0.88 |
| fftpack.hilbert 1e5 | 825 us | 936 us | 0.88 |
| special.kv(2.5) 1e5 | 7.07 ms | 8.01 ms | 0.88 |
| cluster.kmeans 1e4 | 2.41 ms | 2.72 ms | 0.88 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.48 ms | 0.89 |
| fft.dct type4 1e5 | 447 us | 499 us | 0.90 |
| special.ndtri 1e5 | 582 us | 644 us | 0.90 |
| signal.hilbert 1e5 | 1.27 ms | 1.41 ms | 0.90 |
| integrate.trapezoid 1e5 | 58.7 us | 63.7 us | 0.92 |
| stats.ecdf 1e5 | 1.47 ms | 1.56 ms | 0.95 |
| fft.fft 1e3 | 4.39 us | 4.62 us | 0.95 |
| sparse.diags 1e5 | 418 us | 439 us | 0.95 |
| fft.irfft 1e5 | 444 us | 458 us | 0.97 |
| fft.fht 1e4 | 538 us | 554 us | 0.97 |
| special.erfcinv 1e5 | 798 us | 822 us | 0.97 |
| special.erf 1e6 | 7.42 ms | 7.63 ms | 0.97 |
| special.iv(2.5) 1e5 | 7.87 ms | 8.09 ms | 0.97 |
| special.erf 1e5 | 742 us | 763 us | 0.97 |
| special.expn(2) 1e5 | 11.4 ms | 11.6 ms | 0.98 |
| stats.kendalltau 2000 | 153 us | 156 us | 0.98 |
| sparse.gmres 2d 100x100 | 104 ms | 106 ms | 0.98 |
| special.ndtr 1e5 | 771 us | 779 us | 0.99 |
| linalg.pinv 200 | 10.6 ms | 10.6 ms | 0.99 |
| signal.fftconvolve 1e5x1e3 | 1.49 ms | 1.49 ms | 1.00 |
| signal.detrend 1e5 | 1.11 ms | 1.11 ms | 1.00 |
| special.k0 1e5 | 2.14 ms | 2.13 ms | 1.00 |
| special.k1 1e5 | 2.17 ms | 2.16 ms | 1.01 |
| fft.rfft 1e6 | 5.02 ms | 4.97 ms | 1.01 |
| special.erfi 1e5 | 592 us | 584 us | 1.01 |
| fft.rfft 1e5 | 430 us | 424 us | 1.01 |
| special.i0e 1e5 | 1.97 ms | 1.94 ms | 1.01 |
| special.gammaincc(2.5) 1e5 | 5.55 ms | 5.47 ms | 1.02 |
| special.gammainc(2.5) 1e5 | 5.71 ms | 5.56 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 57 ms | 55.5 ms | 1.03 |
| integrate.cumulative_trapezoid 1e5 | 276 us | 267 us | 1.03 |
| special.i1 1e5 | 2.25 ms | 2.18 ms | 1.03 |
| signal.resample 1e5 | 695 us | 673 us | 1.03 |
| special.erfc 1e5 | 700 us | 677 us | 1.03 |
| linalg.svd 50 | 254 us | 245 us | 1.04 |
| special.erf 1e3 | 8.04 us | 7.61 us | 1.06 |
| ndimage.median_filter 128x128 k3 | 219 us | 206 us | 1.06 |
| special.roots_hermite 100 | 136 us | 127 us | 1.07 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.2 ms | 30.7 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.08 ms | 5.63 ms | 1.08 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 20.6 ms | 1.08 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 13 ms | 11.9 ms | 1.08 |
| special.i0 1e5 | 2.35 ms | 2.17 ms | 1.09 |
| special.gammaincinv(2.5) 1e5 | 26.7 ms | 24.4 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.4 ms | 1.10 |
| linalg.solve_sylvester 100 | 4.53 ms | 4.13 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 27 ms | 24.5 ms | 1.10 |
| linalg.solve_toeplitz 1000 | 902 us | 819 us | 1.10 |
| sparse.bicgstab 2d 100x100 | 10.8 ms | 9.72 ms | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 452 us | 406 us | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.14 ms | 2.82 ms | 1.12 |
| fft.ifft 1e5 | 768 us | 684 us | 1.12 |
| sparse.minres 2d 100x100 | 7.07 ms | 6.28 ms | 1.13 |
| ndimage.median_filter 512x512 k3 | 3.54 ms | 3.13 ms | 1.13 |
| interpolate.pchip construct 1e5 | 891 us | 787 us | 1.13 |
| stats.chi2.ppf(4) 1e5 | 20.8 ms | 18.3 ms | 1.14 |
| linalg.polar 200 | 11.7 ms | 10.2 ms | 1.15 |
| special.j1 1e5 | 898 us | 778 us | 1.15 |
| linalg.eigh 200 | 9.12 ms | 7.9 ms | 1.15 |
| interpolate.akima construct 1e5 | 1.02 ms | 885 us | 1.15 |
| special.sici 1e5 | 1.19 ms | 1.03 ms | 1.16 |
| special.loggamma 1e5 | 707 us | 607 us | 1.17 |
| special.spence 1e5 | 1.03 ms | 882 us | 1.17 |
| special.gammaln 1e6 | 6.86 ms | 5.86 ms | 1.17 |
| linalg.solve_continuous_lyapunov 100 | 2.93 ms | 2.5 ms | 1.17 |
| linalg.sqrtm 200 | 17.2 ms | 14.7 ms | 1.17 |
| sparse.cg 2d 100x100 | 7.49 ms | 6.38 ms | 1.17 |
| special.j0 1e5 | 917 us | 776 us | 1.18 |
| special.gammaln 1e5 | 690 us | 582 us | 1.18 |
| signal.lfilter 1e3 | 5.91 us | 4.98 us | 1.19 |
| linalg.eig 50 | 239 us | 200 us | 1.19 |
| special.log_ndtr 1e5 | 1.25 ms | 1.04 ms | 1.20 |
| special.y1 1e5 | 1.17 ms | 964 us | 1.22 |
| linalg.eigvalsh 200 | 1.5 ms | 1.22 ms | 1.23 |
| stats.t.pdf(5) 1e5 | 2.49 ms | 2 ms | 1.24 |
| special.ellipe 1e5 | 736 us | 592 us | 1.25 |
| linalg.norm 200 | 20.1 us | 16.1 us | 1.25 |
| linalg.cholesky 200 | 340 us | 272 us | 1.25 |
| sparse.coo tocsr 8e4 | 280 us | 224 us | 1.25 |
| spatial.KDTree query 300 of 3000 | 286 us | 228 us | 1.26 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 413 ms | 325 ms | 1.27 |
| special.gammaln 1e3 | 7.51 us | 5.9 us | 1.27 |
| special.y0 1e5 | 1.19 ms | 923 us | 1.29 |
| stats.yeojohnson 1e4 | 2.33 ms | 1.79 ms | 1.30 |
| fft.rfft 1e3 | 4.37 us | 3.34 us | 1.31 |
| special.gamma 1e3 | 5.62 us | 4.28 us | 1.31 |
| linalg.inv 50 | 41.3 us | 31.4 us | 1.31 |
| special.gamma 1e5 | 555 us | 422 us | 1.32 |
| linalg.eigvals 200 | 7.14 ms | 5.34 ms | 1.34 |
| linalg.eigh 500 | 87.6 ms | 64.3 ms | 1.36 |
| special.psi 1e5 | 682 us | 492 us | 1.39 |
| linalg.eigvalsh 500 | 18.3 ms | 13.2 ms | 1.39 |
| sparse.kron 100 | 211 us | 151 us | 1.39 |
| spatial.KDTree query 1e4 of 1e4 | 8.23 ms | 5.84 ms | 1.41 |
| stats.wasserstein_distance 1e5 | 17.7 ms | 12.5 ms | 1.42 |
| stats.norm.sf 1e5 | 1.1 ms | 773 us | 1.42 |
| signal.fftconvolve 1e3x1e2 | 26.5 us | 18.4 us | 1.44 |
| stats.energy_distance 1e5 | 17.6 ms | 12.3 ms | 1.44 |
| linalg.solve_discrete_lyapunov 100 | 4.55 ms | 3.15 ms | 1.44 |
| stats.norm.ppf 1e5 | 1.07 ms | 743 us | 1.45 |
| special.jn_zeros 200 | 1.65 ms | 1.14 ms | 1.45 |
| cluster.whiten 1e5 | 2.25 ms | 1.55 ms | 1.45 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 8.18 ms | 1.48 |
| interpolate.griddata linear 2000 eval 1e4 | 12.2 ms | 8.12 ms | 1.50 |
| cluster.fcluster maxclust 500 | 58.1 us | 38.8 us | 1.50 |
| stats.gamma.pdf(2.5) 1e5 | 1.69 ms | 1.13 ms | 1.50 |
| stats.norm.cdf 1e5 | 1.11 ms | 731 us | 1.52 |
| sparse.spsolve 2d 60x60 | 3.36 ms | 2.2 ms | 1.52 |
| stats.kruskal 1e4 | 1.62 ms | 1.06 ms | 1.53 |
| special.hyp1f1(1.5,2.5) 1e5 | 6.02 ms | 3.92 ms | 1.54 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 691 us | 1.54 |
| special.fresnel 1e5 | 2.55 ms | 1.65 ms | 1.54 |
| special.exp1 1e5 | 16.7 ms | 10.7 ms | 1.56 |
| ndimage.distance_transform_edt 128x128 | 299 us | 190 us | 1.57 |
| stats.tukey_hsd 1e3 | 25.3 ms | 16.1 ms | 1.58 |
| linalg.cholesky 500 | 5.13 ms | 3.26 ms | 1.58 |
| stats.sigmaclip 1e5 | 119 us | 75 us | 1.58 |
| linalg.eig 200 | 15.4 ms | 9.72 ms | 1.59 |
| stats.mannwhitneyu 1e5 | 12.3 ms | 7.64 ms | 1.61 |
| linalg.svdvals 200 | 3.91 ms | 2.39 ms | 1.63 |
| linalg.logm 100 | 10.4 ms | 6.32 ms | 1.65 |
| stats.norm.pdf 1e5 | 526 us | 314 us | 1.67 |
| stats.siegelslopes 1e3 | 5.54 ms | 3.31 ms | 1.67 |
| special.expi 1e5 | 8.34 ms | 4.97 ms | 1.68 |
| special.logsumexp 1e5 | 206 us | 122 us | 1.69 |
| special.ellipk 1e5 | 790 us | 468 us | 1.69 |
| ndimage.gaussian_filter 128x128 | 148 us | 87.1 us | 1.70 |
| linalg.solve pos 200 | 451 us | 262 us | 1.72 |
| cluster.optimal_leaf_ordering 200 | 5.66 ms | 3.29 ms | 1.72 |
| linalg.schur 200 | 13 ms | 7.55 ms | 1.72 |
| stats.iqr 1e5 | 446 us | 259 us | 1.72 |
| stats.expon.ppf 1e5 | 766 us | 437 us | 1.75 |
| stats.norm.cdf 1e6 | 13.6 ms | 7.74 ms | 1.75 |
| integrate.simpson 1e5 | 80.1 us | 45.4 us | 1.76 |
| sparse.csgraph.dijkstra all 1000 | 81.1 ms | 45.7 ms | 1.77 |
| integrate.romb 65537 | 66 us | 37 us | 1.78 |
| linalg.null_space 200 | 8.26 ms | 4.59 ms | 1.80 |
| linalg.svd 200 | 8.26 ms | 4.57 ms | 1.81 |
| linalg.lstsq 400x200 | 7.86 ms | 4.3 ms | 1.83 |
| optimize.least_squares exp 1000 | 482 us | 262 us | 1.84 |
| stats.pearsonr 1e5 | 358 us | 192 us | 1.87 |
| stats.laplace.pdf 1e5 | 512 us | 274 us | 1.87 |
| special.beta(2.5) 1e5 | 2.47 ms | 1.3 ms | 1.91 |
| sparse.csgraph.johnson 300 | 7.38 ms | 3.84 ms | 1.92 |
| linalg.hessenberg 200 | 4.55 ms | 2.35 ms | 1.94 |
| linalg.solve 50 | 30.1 us | 15.5 us | 1.95 |
| optimize.root hybr 50 | 566 us | 288 us | 1.97 |
| linalg.expm 50 | 384 us | 193 us | 1.99 |
| linalg.solve pos 500 | 6.48 ms | 3.2 ms | 2.03 |
| linalg.qr 200 | 2.86 ms | 1.39 ms | 2.05 |
| special.zeta 1e5 | 1.25 ms | 602 us | 2.08 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.73 ms | 1.31 ms | 2.09 |
| special.logsumexp 1e6 | 4.18 ms | 1.99 ms | 2.10 |
| special.zetac 1e5 | 1.22 ms | 578 us | 2.11 |
| linalg.svd 500 | 109 ms | 51.2 ms | 2.13 |
| linalg.svdvals 500 | 47 ms | 21.9 ms | 2.14 |
| stats.logistic.cdf 1e5 | 724 us | 337 us | 2.15 |
| linalg.sinm 100 | 11.2 ms | 5.18 ms | 2.17 |
| stats.linregress 1e5 | 338 us | 151 us | 2.24 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.35 ms | 586 us | 2.30 |
| ndimage.correlate1d 512x512 | 590 us | 256 us | 2.31 |
| ndimage.gaussian_laplace 256x256 | 1.3 ms | 562 us | 2.31 |
| stats.binned_statistic 1e5 | 967 us | 418 us | 2.32 |
| signal.convolve2d 128x128 | 470 us | 203 us | 2.32 |
| signal.convolve2d 512x512 | 7.26 ms | 3.1 ms | 2.34 |
| linalg.det 200 | 673 us | 285 us | 2.36 |
| interpolate.BarycentricInterpolator 200 | 5.95 ms | 2.51 ms | 2.37 |
| linalg.expm 500 | 421 ms | 178 ms | 2.37 |
| stats.ranksums 1e5 | 11.7 ms | 4.94 ms | 2.38 |
| linalg.lu_factor 200 | 672 us | 283 us | 2.38 |
| stats.rankdata 1e5 | 5.29 ms | 2.17 ms | 2.44 |
| linalg.qr 500 | 45.5 ms | 18.6 ms | 2.45 |
| stats.ks_2samp 1e5 | 21 ms | 8.5 ms | 2.47 |
| stats.zscore 1e6 | 1.46 ms | 581 us | 2.52 |
| spatial.ConvexHull 1e5 | 7.13 ms | 2.81 ms | 2.53 |
| sparse.cg tridiagonal 2000 | 234 us | 91.8 us | 2.55 |
| signal.firwin 1001 | 60 us | 23.2 us | 2.58 |
| special.jv 1e5 | 32.3 ms | 12.3 ms | 2.63 |
| spatial.Delaunay 200 | 236 us | 88.8 us | 2.66 |
| sparse.spsolve tridiagonal 2000 | 249 us | 93.6 us | 2.66 |
| special.jv(2.5) 1e3 | 326 us | 121 us | 2.70 |
| stats.spearmanr 1e5 | 12.2 ms | 4.47 ms | 2.73 |
| stats.shapiro 4000 | 143 us | 52.3 us | 2.73 |
| linalg.expm 200 | 28.1 ms | 10.3 ms | 2.74 |
| stats.median_abs_deviation 1e5 | 883 us | 316 us | 2.80 |
| interpolate.splev 1e5 | 2.58 ms | 921 us | 2.81 |
| interpolate.BSpline eval 1e5 | 2.62 ms | 916 us | 2.85 |
| linalg.solve 200 | 830 us | 290 us | 2.86 |
| stats.mood 1e4 | 1.03 ms | 349 us | 2.94 |
| ndimage.correlate 256x256 | 452 us | 153 us | 2.96 |
| ndimage.convolve 256x256 | 452 us | 151 us | 3.00 |
| stats.hmean 1e5 | 158 us | 52.3 us | 3.03 |
| signal.correlate 1e4x1e2 | 262 us | 86.3 us | 3.03 |
| linalg.inv 500 | 27.5 ms | 9.07 ms | 3.03 |
| signal.welch 1e6 | 22.7 ms | 7.37 ms | 3.08 |
| sparse.spsolve 2d 30x30 | 715 us | 230 us | 3.11 |
| sparse.splu 2d 30x30 | 725 us | 232 us | 3.12 |
| linalg.inv 200 | 2.07 ms | 660 us | 3.14 |
| stats.norm.cdf 1e3 | 24.5 us | 7.74 us | 3.16 |
| signal.convolve 1e4x1e2 | 260 us | 80.9 us | 3.22 |
| linalg.solve 500 | 9.81 ms | 2.99 ms | 3.28 |
| stats.ks_1samp 1e5 | 5.27 ms | 1.58 ms | 3.32 |
| stats.zscore 1e5 | 198 us | 59.2 us | 3.34 |
| linalg.det 500 | 10.3 ms | 2.99 ms | 3.44 |
| linalg.lu_factor 500 | 10.3 ms | 2.97 ms | 3.45 |
| stats.theilslopes 1e3 | 32.1 ms | 8.82 ms | 3.65 |
| ndimage.gaussian_filter 512x512 | 3.69 ms | 983 us | 3.76 |
| spatial.ConvexHull 1e4 | 743 us | 181 us | 4.11 |
| ndimage.gaussian_filter 1024x1024 | 15 ms | 3.6 ms | 4.17 |
| signal.coherence 1e5 | 24 ms | 5.7 ms | 4.20 |
| stats.boxcox 1e4 | 5.76 ms | 1.32 ms | 4.35 |
| special.roots_hermite 500 | 1.1 ms | 250 us | 4.42 |
| stats.variation 1e5 | 185 us | 40.8 us | 4.52 |
| stats.sem 1e5 | 138 us | 30.3 us | 4.54 |
| differentiate.hessian 4 | 7.47 ms | 1.62 ms | 4.62 |
| spatial.distance_matrix 500x400 | 3.02 ms | 647 us | 4.66 |
| stats.ttest_rel 1e5 | 267 us | 56.3 us | 4.74 |
| stats.levene 1e4 | 329 us | 64.2 us | 5.13 |
| stats.ttest_ind 1e5 | 429 us | 80.9 us | 5.31 |
| stats.ttest_ind welch 1e5 | 429 us | 80.5 us | 5.33 |
| interpolate.make_smoothing_spline 300 | 1.46 ms | 245 us | 5.97 |
| signal.csd 1e5 | 11.9 ms | 1.9 ms | 6.25 |
| stats.ttest_1samp 1e5 | 262 us | 41 us | 6.38 |
| stats.norm.logpdf 1e5 | 516 us | 77.5 us | 6.65 |
| stats.f_oneway 1e4 | 196 us | 29 us | 6.75 |
| signal.welch 2e4 | 1.26 ms | 185 us | 6.80 |
| ndimage.laplace 512x512 | 2.69 ms | 385 us | 7.00 |
| ndimage.uniform_filter 1024x1024 | 10.9 ms | 1.49 ms | 7.33 |
| stats.shapiro 1e3 | 89 us | 12.1 us | 7.35 |
| optimize.direct rosen 2 | 3.81 ms | 504 us | 7.56 |
| ndimage.uniform_filter 512x512 | 2.74 ms | 360 us | 7.60 |
| signal.periodogram 1e5 | 5.03 ms | 558 us | 9.02 |
| ndimage.sobel 512x512 | 2.29 ms | 232 us | 9.89 |
| ndimage.prewitt 512x512 | 2.59 ms | 240 us | 10.79 |
| stats.wilcoxon 1e3 | 208 us | 19.2 us | 10.83 |
| integrate.fixed_quad 100 | 8.82 us | 785 ns | 11.23 |
| integrate.odeint 200 | 2.64 ms | 233 us | 11.31 |
| differentiate.jacobian 5 | 483 us | 42.6 us | 11.33 |
| signal.firwin 101 | 29.9 us | 2.38 us | 12.60 |
| stats.skew 1e6 | 35.4 ms | 2.22 ms | 15.98 |
| optimize.root hybr 10 | 157 us | 8.92 us | 17.64 |
| integrate.quad sin | 244 us | 11.3 us | 21.57 |
| integrate.quad oscillatory | 339 us | 15.4 us | 22.09 |
| stats.bartlett 1e4 | 222 us | 8.47 us | 26.21 |
| stats.describe 1e5 | 7.44 ms | 278 us | 26.81 |
| optimize.BFGS rosen_der 10 | 1.5 ms | 52.5 us | 28.48 |
| integrate.dblquad exp | 142 us | 4.92 us | 28.91 |
| stats.skew 1e5 | 3.66 ms | 109 us | 33.54 |
| stats.normaltest 1e5 | 7.25 ms | 209 us | 34.61 |
| stats.kurtosis 1e5 | 3.64 ms | 105 us | 34.73 |
| integrate.tanhsinh exp | 491 us | 13.6 us | 36.07 |
| cluster.leaves_list 500 | 61.5 us | 1.56 us | 39.37 |
| stats.jarque_bera 1e5 | 7.3 ms | 129 us | 56.62 |
| optimize.linprog 100x200 | 5.74 ms | 90.4 us | 63.50 |
| optimize.brenth | 5.54 us | 84 ns | 65.98 |
| integrate.solve_ivp Radau vdp | 43.8 ms | 658 us | 66.55 |
| optimize.bisect | 25.9 us | 378 ns | 68.58 |
| optimize.brentq | 5.74 us | 83 ns | 69.12 |
| integrate.solve_ivp DOP853 | 23 ms | 290 us | 79.19 |
| optimize.ridder | 7.97 us | 98 ns | 81.29 |
| integrate.solve_ivp RK45 | 24.3 ms | 294 us | 82.36 |
| signal.bessel sos order 8 | 710 us | 8.54 us | 83.12 |
| integrate.solve_ivp RK23 | 51.4 ms | 597 us | 86.10 |
| optimize.BFGS rosen 10 | 5.65 ms | 60.9 us | 92.70 |
| special.struve(1.5) 1e5 | 397 ms | 3.79 ms | 104.87 |
| optimize.Nelder-Mead rosen 5 | 2.34 ms | 20.7 us | 112.99 |
| integrate.solve_ivp BDF vdp | 32.7 ms | 268 us | 121.82 |
| optimize.fminbound | 31 us | 246 ns | 125.98 |
| optimize.linprog 30x50 | 1.06 ms | 7.89 us | 134.32 |
| optimize.minimize_scalar brent | 22.4 us | 154 ns | 145.63 |
| signal.ellip sos order 8 | 279 us | 1.89 us | 147.86 |
| integrate.quad_vec 3 | 215 us | 1.45 us | 148.58 |
| signal.butter bandpass sos order 4 | 247 us | 1.55 us | 159.43 |
| signal.cheby1 sos order 8 | 232 us | 1.26 us | 183.86 |
| optimize.L-BFGS-B rosen 10 | 3.74 ms | 19.3 us | 194.31 |
| signal.cheby2 sos order 8 | 248 us | 1.23 us | 200.97 |
| differentiate.derivative sin 1 | 293 us | 1.35 us | 216.98 |
| signal.butter sos order 8 | 232 us | 1.06 us | 219.27 |
| signal.butter ba order 8 | 70.9 us | 303 ns | 234.16 |
| optimize.CG rosen 10 | 38.4 ms | 96.7 us | 397.43 |
| optimize.Powell rosen 5 | 7.73 ms | 17.4 us | 443.51 |
| optimize.newton | 25.9 us | 56 ns | 462.48 |
