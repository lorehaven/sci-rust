447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.46**; sci-rs is faster in 250 cases, slower in 197.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| cluster.fcluster maxclust 500 | 57.9 us | 1.79 ms | 0.03 |
| integrate.fixed_quad 100 | 9.05 us | 278 us | 0.03 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.14 ms | 24 ms | 0.05 |
| sparse.csr tocsc 1e4 | 58.8 us | 798 us | 0.07 |
| stats.kendalltau 2000 | 153 us | 2.01 ms | 0.08 |
| sparse.csgraph.connected_components 1e4 | 27 us | 346 us | 0.08 |
| spatial.pdist correlation 1000x10 | 818 us | 10.3 ms | 0.08 |
| sparse.csr transpose 1e4 | 64.3 us | 800 us | 0.08 |
| stats.t.ppf(5) 1e5 | 16.7 ms | 184 ms | 0.09 |
| sparse.csgraph.breadth_first_order 1e4 | 30.6 us | 264 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 404 us | 3.35 ms | 0.12 |
| ndimage.correlate 256x256 | 452 us | 3.46 ms | 0.13 |
| ndimage.convolve 256x256 | 454 us | 3.45 ms | 0.13 |
| sparse.diags 1e5 | 407 us | 2.98 ms | 0.14 |
| stats.iqr 1e5 | 446 us | 3.02 ms | 0.15 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 1.29 ms | 0.15 |
| optimize.linear_sum_assignment 500 | 694 us | 4.07 ms | 0.17 |
| spatial.KDTree count_neighbors 2000 | 761 us | 4.45 ms | 0.17 |
| optimize.lsq_linear 200x100 | 974 us | 5.43 ms | 0.18 |
| ndimage.zoom order1 256x256 x2 | 2.32 ms | 12 ms | 0.19 |
| ndimage.label 512x512 | 632 us | 3.25 ms | 0.19 |
| signal.wiener 1e4 | 65.7 us | 331 us | 0.20 |
| spatial.pdist cosine 1000x10 | 806 us | 4.05 ms | 0.20 |
| signal.savgol_filter 1e5 | 478 us | 2.36 ms | 0.20 |
| cluster.linkage single 1000 | 1.09 ms | 5.37 ms | 0.20 |
| ndimage.binary_opening 512x512 | 1.8 ms | 8.84 ms | 0.20 |
| fft.fht 1e4 | 541 us | 2.52 ms | 0.21 |
| sparse.csr matmul 1e4 | 408 us | 1.86 ms | 0.22 |
| linalg.solve_banded 1e5 | 995 us | 4.5 ms | 0.22 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 8.98 ms | 0.25 |
| ndimage.percentile_filter 256x256 | 1.79 ms | 7.24 ms | 0.25 |
| ndimage.median_filter 256x256 k5 | 1.89 ms | 7.6 ms | 0.25 |
| ndimage.rank_filter 256x256 | 1.89 ms | 7.6 ms | 0.25 |
| interpolate.CubicSpline construct 1e5 | 1.52 ms | 5.83 ms | 0.26 |
| fft.dctn 512x512 | 744 us | 2.86 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 734 us | 2.82 ms | 0.26 |
| signal.medfilt2d 256x256 | 2.88 ms | 11 ms | 0.26 |
| signal.medfilt 1e5 | 714 us | 2.72 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 654 us | 2.48 ms | 0.26 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.02 ms | 11.3 ms | 0.27 |
| interpolate.interp1d linear eval 1e6 | 1.84 ms | 6.72 ms | 0.27 |
| ndimage.shift 256x256 | 2.69 ms | 9.77 ms | 0.27 |
| optimize.isotonic_regression 1e5 | 169 us | 579 us | 0.29 |
| fft.dct type1 1e5 | 2.23 ms | 7.64 ms | 0.29 |
| stats.median_abs_deviation 1e5 | 887 us | 3.03 ms | 0.29 |
| special.betainc(2,3) 1e6 | 18.1 ms | 60.8 ms | 0.30 |
| signal.sosfilt 1e5 | 431 us | 1.45 ms | 0.30 |
| ndimage.sum_labels 256x256 | 195 us | 631 us | 0.31 |
| special.betainc 1e5 | 1.86 ms | 5.93 ms | 0.31 |
| linalg.solve_triangular 500 | 72.3 us | 231 us | 0.31 |
| special.betainc(2,3) 1e3 | 18.9 us | 59.8 us | 0.32 |
| signal.remez 101 | 152 us | 469 us | 0.32 |
| ndimage.map_coordinates 128x128 2e4 | 925 us | 2.85 ms | 0.32 |
| ndimage.affine_transform 256x256 | 3.21 ms | 9.7 ms | 0.33 |
| interpolate.splrep 1000 | 67.6 us | 201 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.1 us | 197 us | 0.34 |
| ndimage.rotate 128x128 | 899 us | 2.62 ms | 0.34 |
| spatial.Delaunay 2000 | 2.53 ms | 7.23 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.91 ms | 0.35 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 436 us | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.33 ms | 0.36 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 6 ms | 0.37 |
| signal.freqz 8192 | 151 us | 395 us | 0.38 |
| signal.oaconvolve 1e6x1e3 | 8.46 ms | 21.9 ms | 0.39 |
| spatial.pdist cityblock 1000x10 | 774 us | 1.94 ms | 0.40 |
| stats.f.cdf(4,6) 1e5 | 2.26 ms | 5.68 ms | 0.40 |
| stats.trim_mean 1e5 | 614 us | 1.52 ms | 0.40 |
| sparse.eigsh 2d 30x30 | 6.72 ms | 16.5 ms | 0.41 |
| linalg.solve_banded 1e3 | 18.3 us | 44.2 us | 0.41 |
| spatial.Voronoi 1000 | 2.37 ms | 5.7 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 781 us | 1.87 ms | 0.42 |
| sparse.svds 2d 30x30 | 7.58 ms | 17.5 ms | 0.43 |
| fft.fft2 1024x1024 | 3.17 ms | 7.29 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.78 ms | 0.44 |
| signal.decimate 1e5 | 1.31 ms | 2.94 ms | 0.44 |
| signal.sosfreqz 8192 | 613 us | 1.35 ms | 0.45 |
| fft.fft2 512x512 | 654 us | 1.43 ms | 0.46 |
| stats.siegelslopes 1e3 | 6.24 ms | 13.7 ms | 0.46 |
| special.softmax 1e6 | 934 us | 2.03 ms | 0.46 |
| spatial.cdist euclidean 500x400 | 287 us | 623 us | 0.46 |
| stats.gaussian_kde 1000 | 4.52 ms | 9.67 ms | 0.47 |
| fft.fftn 64x64x64 | 786 us | 1.65 ms | 0.48 |
| fft.fft 1e6 | 5.5 ms | 11.6 ms | 0.48 |
| optimize.curve_fit exp 1000 | 173 us | 359 us | 0.48 |
| fft.rfft2 256x256 | 133 us | 274 us | 0.48 |
| cluster.linkage complete 1000 | 3.05 ms | 6.28 ms | 0.49 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 2.71 ms | 0.49 |
| optimize.linear_sum_assignment 100 | 34.8 us | 70.5 us | 0.49 |
| ndimage.median_filter 128x128 k3 | 222 us | 433 us | 0.51 |
| cluster.linkage average 1000 | 3.13 ms | 6.1 ms | 0.51 |
| fft.fft2 256x256 | 159 us | 309 us | 0.52 |
| interpolate.CubicSpline eval 1e6 | 4.09 ms | 7.86 ms | 0.52 |
| fft.rfft2 512x512 | 564 us | 1.08 ms | 0.52 |
| cluster.linkage ward 1000 | 3.58 ms | 6.8 ms | 0.53 |
| ndimage.median_filter 512x512 k3 | 3.57 ms | 6.78 ms | 0.53 |
| fft.fft 10007 | 290 us | 544 us | 0.53 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.39 ms | 10.1 ms | 0.54 |
| signal.spectrogram 1e5 | 528 us | 983 us | 0.54 |
| fft.rfft2 1024x1024 | 2.48 ms | 4.45 ms | 0.56 |
| spatial.pdist euclidean 2000x3 | 2.83 ms | 5.07 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 842 us | 1.5 ms | 0.56 |
| fftpack.dst 1e5 | 468 us | 835 us | 0.56 |
| ndimage.binary_fill_holes 256x256 | 549 us | 974 us | 0.56 |
| fft.dst type2 1e5 | 469 us | 829 us | 0.57 |
| cluster.linkage ward 300 | 392 us | 689 us | 0.57 |
| cluster.cophenet 500 | 168 us | 291 us | 0.58 |
| spatial.pdist 500x3 | 186 us | 319 us | 0.58 |
| sparse.csgraph.floyd_warshall 300 | 8.29 ms | 14.1 ms | 0.59 |
| special.betaincinv(2,3) 1e5 | 35.3 ms | 59.4 ms | 0.59 |
| signal.find_peaks 1e5 | 156 us | 262 us | 0.60 |
| fft.dct type2 1e6 | 6.06 ms | 10.1 ms | 0.60 |
| stats.beta.ppf(2,3) 1e5 | 35.6 ms | 59.5 ms | 0.60 |
| interpolate.CubicSpline 2000 eval 1e5 | 516 us | 856 us | 0.60 |
| spatial.squareform 1000 | 256 us | 418 us | 0.61 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 4.28 ms | 0.62 |
| special.stdtr(5) 1e5 | 7.25 ms | 11.6 ms | 0.62 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 1.69 ms | 0.63 |
| special.roots_laguerre 500 | 3.36 ms | 5.33 ms | 0.63 |
| fftpack.shift 1e5 | 831 us | 1.31 ms | 0.63 |
| special.roots_legendre 1000 | 13.8 ms | 21.6 ms | 0.64 |
| fftpack.dct 1e5 | 455 us | 712 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.83 ms | 9.12 ms | 0.64 |
| special.erfcx 1e5 | 244 us | 380 us | 0.64 |
| fft.dct type3 1e5 | 450 us | 700 us | 0.64 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.64 ms | 0.65 |
| fft.dct 1e5 | 455 us | 688 us | 0.66 |
| fft.idct type2 1e5 | 471 us | 705 us | 0.67 |
| special.softmax 1e5 | 95 us | 141 us | 0.67 |
| cluster.linkage centroid 1000 | 4.23 ms | 6.22 ms | 0.68 |
| special.log_softmax 1e5 | 92 us | 134 us | 0.69 |
| ndimage.grey_erosion 256x256 | 468 us | 678 us | 0.69 |
| spatial.KDTree build 1e4 | 1.37 ms | 1.96 ms | 0.70 |
| stats.t.cdf(5) 1e5 | 9.55 ms | 13.6 ms | 0.70 |
| fftpack.fft 1e5 | 445 us | 633 us | 0.70 |
| ndimage.spline_filter 256x256 | 710 us | 1 ms | 0.71 |
| special.erfinv 1e5 | 592 us | 837 us | 0.71 |
| cluster.vq 1e5 | 2 ms | 2.82 ms | 0.71 |
| fft.fft 1e5 | 450 us | 634 us | 0.71 |
| signal.upfirdn 1e4 | 51.6 us | 72.3 us | 0.71 |
| ndimage.white_tophat 256x256 | 922 us | 1.29 ms | 0.71 |
| fft.dct type2 1e3 | 4.75 us | 6.61 us | 0.72 |
| integrate.trapezoid 1e6 | 522 us | 721 us | 0.72 |
| ndimage.grey_opening 256x256 | 929 us | 1.27 ms | 0.73 |
| optimize.nnls 200x100 | 14 us | 18.9 us | 0.74 |
| stats.gmean 1e5 | 142 us | 190 us | 0.75 |
| special.dawsn 1e5 | 288 us | 384 us | 0.75 |
| signal.lfilter 1e5 | 371 us | 491 us | 0.76 |
| fftpack.cs_diff 1e5 | 817 us | 1.07 ms | 0.76 |
| signal.filtfilt 1e5 | 791 us | 1.04 ms | 0.76 |
| signal.lfilter 1e6 | 3.71 ms | 4.88 ms | 0.76 |
| ndimage.correlate1d 512x512 | 591 us | 773 us | 0.76 |
| ndimage.maximum_filter 512x512 | 2.16 ms | 2.79 ms | 0.77 |
| fftpack.rfft 1e6 | 4.8 ms | 6.16 ms | 0.78 |
| special.roots_laguerre 100 | 162 us | 207 us | 0.78 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 1.86 ms | 0.79 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 2.86 ms | 0.79 |
| stats.lognorm.cdf(0.5) 1e5 | 1.22 ms | 1.53 ms | 0.80 |
| integrate.simpson 1e6 | 426 us | 527 us | 0.81 |
| special.roots_legendre 100 | 174 us | 214 us | 0.81 |
| fftpack.diff 1e5 | 824 us | 1 ms | 0.82 |
| stats.levene 1e4 | 324 us | 391 us | 0.83 |
| fftpack.tilbert 1e5 | 826 us | 994 us | 0.83 |
| signal.resample_poly 1e4 | 127 us | 152 us | 0.83 |
| fftpack.irfft 1e5 | 420 us | 503 us | 0.83 |
| special.expit 1e5 | 319 us | 382 us | 0.84 |
| fftpack.rfft 1e5 | 406 us | 485 us | 0.84 |
| linalg.sqrtm 100 | 2.03 ms | 2.42 ms | 0.84 |
| integrate.cumulative_trapezoid 1e6 | 2.81 ms | 3.33 ms | 0.85 |
| spatial.pdist minkowski3 1000x10 | 35 ms | 41.3 ms | 0.85 |
| fft.dct type4 1e5 | 448 us | 527 us | 0.85 |
| special.logit 1e5 | 350 us | 411 us | 0.85 |
| sparse.csr matvec 1e4 | 17 us | 19.6 us | 0.86 |
| spatial.procrustes 1000x3 | 58.7 us | 67.6 us | 0.87 |
| special.yv(1.5) 1e5 | 9.78 ms | 11.2 ms | 0.87 |
| special.airy 1e5 | 17 ms | 19.4 ms | 0.87 |
| special.kv(2.5) 1e5 | 6.95 ms | 7.94 ms | 0.88 |
| special.roots_jacobi 200 | 857 us | 979 us | 0.88 |
| linalg.norm 500 | 121 us | 137 us | 0.88 |
| ndimage.morphological_gradient 256x256 | 901 us | 1.02 ms | 0.88 |
| fftpack.hilbert 1e5 | 822 us | 928 us | 0.89 |
| cluster.kmeans 1e4 | 2.43 ms | 2.72 ms | 0.89 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.47 ms | 0.90 |
| ndimage.gaussian_filter 128x128 | 149 us | 166 us | 0.90 |
| signal.hilbert 1e5 | 1.26 ms | 1.39 ms | 0.91 |
| special.erfcinv 1e5 | 742 us | 815 us | 0.91 |
| stats.ecdf 1e5 | 1.48 ms | 1.56 ms | 0.95 |
| integrate.trapezoid 1e5 | 60 us | 63.3 us | 0.95 |
| special.ndtri 1e5 | 606 us | 639 us | 0.95 |
| fft.fft 1e3 | 4.35 us | 4.5 us | 0.97 |
| special.iv(2.5) 1e5 | 7.77 ms | 7.98 ms | 0.97 |
| special.erf 1e6 | 7.4 ms | 7.6 ms | 0.97 |
| special.erf 1e5 | 741 us | 754 us | 0.98 |
| linalg.pinv 200 | 10.3 ms | 10.5 ms | 0.99 |
| special.expn(2) 1e5 | 11.3 ms | 11.5 ms | 0.99 |
| sparse.gmres 2d 100x100 | 105 ms | 105 ms | 0.99 |
| fft.rfft 1e6 | 5.01 ms | 5.03 ms | 1.00 |
| special.ndtr 1e5 | 771 us | 771 us | 1.00 |
| fft.irfft 1e5 | 441 us | 439 us | 1.01 |
| ndimage.gaussian_filter 512x512 | 3.45 ms | 3.43 ms | 1.01 |
| signal.detrend 1e5 | 1.1 ms | 1.1 ms | 1.01 |
| special.k0 1e5 | 2.14 ms | 2.13 ms | 1.01 |
| special.k1 1e5 | 2.17 ms | 2.15 ms | 1.01 |
| special.erfc 1e5 | 678 us | 670 us | 1.01 |
| special.erfi 1e5 | 590 us | 583 us | 1.01 |
| special.gammaincc(2.5) 1e5 | 5.56 ms | 5.41 ms | 1.03 |
| special.i0e 1e5 | 1.99 ms | 1.93 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.67 ms | 5.49 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 56.9 ms | 55.1 ms | 1.03 |
| fft.rfft 1e5 | 431 us | 416 us | 1.03 |
| special.i1 1e5 | 2.26 ms | 2.18 ms | 1.04 |
| signal.fftconvolve 1e5x1e3 | 1.48 ms | 1.42 ms | 1.04 |
| signal.resample 1e5 | 694 us | 660 us | 1.05 |
| ndimage.gaussian_laplace 256x256 | 1.31 ms | 1.24 ms | 1.06 |
| integrate.cumulative_trapezoid 1e5 | 282 us | 265 us | 1.06 |
| linalg.svd 50 | 259 us | 243 us | 1.06 |
| special.erf 1e3 | 8.08 us | 7.58 us | 1.07 |
| ndimage.gaussian_filter 1024x1024 | 15.1 ms | 14.1 ms | 1.07 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.35 ms | 1.27 ms | 1.07 |
| linalg.solve_sylvester 100 | 4.43 ms | 4.13 ms | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.9 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.05 ms | 5.58 ms | 1.08 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 10 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.4 ms | 1.10 |
| special.gammaincinv(2.5) 1e5 | 26.6 ms | 24.2 ms | 1.10 |
| special.i0 1e5 | 2.36 ms | 2.15 ms | 1.10 |
| special.roots_hermite 100 | 137 us | 125 us | 1.10 |
| linalg.polar 200 | 11.4 ms | 10.4 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 26.8 ms | 24.3 ms | 1.10 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.7 ms | 29.2 ms | 1.12 |
| stats.chi2.cdf(4) 1e5 | 3.13 ms | 2.77 ms | 1.13 |
| interpolate.pchip construct 1e5 | 891 us | 784 us | 1.14 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 448 us | 394 us | 1.14 |
| stats.chi2.ppf(4) 1e5 | 20.6 ms | 18.1 ms | 1.14 |
| sparse.minres 2d 100x100 | 7.06 ms | 6.17 ms | 1.14 |
| linalg.solve_continuous_lyapunov 100 | 2.9 ms | 2.54 ms | 1.14 |
| fft.ifft 1e5 | 771 us | 673 us | 1.15 |
| special.loggamma 1e5 | 711 us | 611 us | 1.16 |
| special.sici 1e5 | 1.19 ms | 1.02 ms | 1.16 |
| special.spence 1e5 | 1.03 ms | 881 us | 1.17 |
| linalg.eigh 200 | 9.26 ms | 7.85 ms | 1.18 |
| linalg.norm 200 | 20.1 us | 16.9 us | 1.19 |
| special.gammaln 1e6 | 6.93 ms | 5.84 ms | 1.19 |
| signal.lfilter 1e3 | 5.91 us | 4.96 us | 1.19 |
| linalg.sqrtm 200 | 17 ms | 14.3 ms | 1.19 |
| special.gammaln 1e5 | 692 us | 578 us | 1.20 |
| linalg.eig 50 | 239 us | 199 us | 1.20 |
| special.j1 1e5 | 939 us | 772 us | 1.22 |
| sparse.cg 2d 100x100 | 7.53 ms | 6.16 ms | 1.22 |
| interpolate.akima construct 1e5 | 1.03 ms | 837 us | 1.23 |
| stats.t.pdf(5) 1e5 | 2.46 ms | 2 ms | 1.23 |
| linalg.eigvalsh 200 | 1.51 ms | 1.22 ms | 1.23 |
| special.log_ndtr 1e5 | 1.27 ms | 1.03 ms | 1.24 |
| special.j0 1e5 | 951 us | 767 us | 1.24 |
| linalg.cholesky 200 | 340 us | 272 us | 1.25 |
| spatial.KDTree query 300 of 3000 | 289 us | 227 us | 1.27 |
| sparse.coo tocsr 8e4 | 282 us | 221 us | 1.28 |
| special.gamma 1e5 | 512 us | 400 us | 1.28 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 410 ms | 319 ms | 1.29 |
| special.gammaln 1e3 | 7.59 us | 5.89 us | 1.29 |
| special.y1 1e5 | 1.22 ms | 948 us | 1.29 |
| special.ellipe 1e5 | 757 us | 585 us | 1.29 |
| stats.yeojohnson 1e4 | 2.35 ms | 1.78 ms | 1.32 |
| fft.rfft 1e3 | 4.33 us | 3.27 us | 1.32 |
| linalg.eigvals 200 | 7.12 ms | 5.34 ms | 1.33 |
| spatial.KDTree query 1e4 of 1e4 | 8.22 ms | 6.14 ms | 1.34 |
| special.y0 1e5 | 1.23 ms | 909 us | 1.35 |
| linalg.inv 50 | 41.8 us | 30.8 us | 1.36 |
| cluster.whiten 1e5 | 2.26 ms | 1.65 ms | 1.37 |
| linalg.solve_toeplitz 5000 | 22.2 ms | 16.2 ms | 1.37 |
| linalg.eigh 500 | 88.8 ms | 63.4 ms | 1.40 |
| linalg.eigvalsh 500 | 18.5 ms | 13.2 ms | 1.40 |
| linalg.solve_toeplitz 1000 | 899 us | 639 us | 1.41 |
| linalg.solve_discrete_lyapunov 100 | 4.44 ms | 3.15 ms | 1.41 |
| special.gamma 1e3 | 5.72 us | 4.05 us | 1.41 |
| special.psi 1e5 | 691 us | 487 us | 1.42 |
| linalg.cholesky 500 | 4.67 ms | 3.24 ms | 1.44 |
| special.jn_zeros 200 | 1.64 ms | 1.13 ms | 1.45 |
| stats.energy_distance 1e5 | 17.7 ms | 12.2 ms | 1.45 |
| stats.norm.ppf 1e5 | 1.07 ms | 736 us | 1.45 |
| stats.norm.sf 1e5 | 1.11 ms | 763 us | 1.45 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.2 ms | 1.46 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 8.23 ms | 1.48 |
| signal.fftconvolve 1e3x1e2 | 26.4 us | 17.9 us | 1.48 |
| sparse.kron 100 | 209 us | 142 us | 1.48 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.94 ms | 3.96 ms | 1.50 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 8.12 ms | 1.51 |
| sparse.spsolve 2d 60x60 | 3.36 ms | 2.22 ms | 1.52 |
| stats.kruskal 1e4 | 1.63 ms | 1.06 ms | 1.53 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.12 ms | 1.54 |
| stats.norm.cdf 1e5 | 1.11 ms | 720 us | 1.54 |
| ndimage.distance_transform_edt 128x128 | 298 us | 192 us | 1.55 |
| special.fresnel 1e5 | 2.56 ms | 1.63 ms | 1.57 |
| special.exp1 1e5 | 16.9 ms | 10.8 ms | 1.57 |
| stats.tukey_hsd 1e3 | 25.3 ms | 16 ms | 1.58 |
| linalg.eig 200 | 15.3 ms | 9.6 ms | 1.60 |
| stats.sigmaclip 1e5 | 122 us | 76.5 us | 1.60 |
| linalg.svdvals 200 | 3.92 ms | 2.4 ms | 1.63 |
| stats.mannwhitneyu 1e5 | 12.6 ms | 7.6 ms | 1.66 |
| special.expi 1e5 | 8.41 ms | 4.96 ms | 1.69 |
| stats.norm.pdf 1e5 | 529 us | 311 us | 1.70 |
| linalg.logm 100 | 10.7 ms | 6.25 ms | 1.71 |
| cluster.optimal_leaf_ordering 200 | 5.67 ms | 3.3 ms | 1.72 |
| linalg.schur 200 | 13.2 ms | 7.56 ms | 1.74 |
| special.logsumexp 1e5 | 213 us | 122 us | 1.75 |
| integrate.romb 65537 | 65.5 us | 37.5 us | 1.75 |
| stats.norm.cdf 1e6 | 13.5 ms | 7.65 ms | 1.77 |
| integrate.simpson 1e5 | 80.2 us | 45.1 us | 1.78 |
| optimize.root hybr 50 | 587 us | 329 us | 1.78 |
| linalg.null_space 200 | 8.1 ms | 4.54 ms | 1.79 |
| sparse.csgraph.dijkstra all 1000 | 81.6 ms | 45.7 ms | 1.79 |
| linalg.svd 200 | 8.16 ms | 4.57 ms | 1.79 |
| special.ellipk 1e5 | 832 us | 462 us | 1.80 |
| stats.laplace.pdf 1e5 | 497 us | 273 us | 1.82 |
| stats.expon.ppf 1e5 | 790 us | 428 us | 1.85 |
| linalg.solve pos 200 | 485 us | 262 us | 1.85 |
| linalg.lstsq 400x200 | 7.82 ms | 4.23 ms | 1.85 |
| stats.pearsonr 1e5 | 359 us | 191 us | 1.88 |
| linalg.hessenberg 200 | 4.5 ms | 2.35 ms | 1.91 |
| optimize.least_squares exp 1000 | 500 us | 261 us | 1.92 |
| sparse.csgraph.johnson 300 | 7.38 ms | 3.84 ms | 1.92 |
| special.beta(2.5) 1e5 | 2.46 ms | 1.27 ms | 1.94 |
| linalg.expm 50 | 388 us | 196 us | 1.98 |
| stats.theilslopes 1e3 | 32.4 ms | 16.3 ms | 1.98 |
| linalg.solve 50 | 30.7 us | 15.3 us | 2.01 |
| linalg.solve pos 500 | 6.49 ms | 3.16 ms | 2.05 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.74 ms | 1.33 ms | 2.06 |
| linalg.qr 200 | 2.87 ms | 1.39 ms | 2.07 |
| linalg.svd 500 | 110 ms | 52.8 ms | 2.08 |
| special.logsumexp 1e6 | 4.74 ms | 2.27 ms | 2.09 |
| special.zeta 1e5 | 1.25 ms | 593 us | 2.11 |
| linalg.svdvals 500 | 46.7 ms | 21.8 ms | 2.14 |
| special.zetac 1e5 | 1.23 ms | 566 us | 2.17 |
| stats.logistic.cdf 1e5 | 732 us | 334 us | 2.19 |
| stats.linregress 1e5 | 341 us | 152 us | 2.24 |
| linalg.sinm 100 | 11.2 ms | 5.01 ms | 2.24 |
| linalg.lu_factor 500 | 9.15 ms | 4.04 ms | 2.27 |
| ndimage.laplace 512x512 | 2.15 ms | 933 us | 2.31 |
| stats.binned_statistic 1e5 | 975 us | 418 us | 2.33 |
| linalg.expm 500 | 419 ms | 179 ms | 2.34 |
| ndimage.prewitt 512x512 | 1.87 ms | 789 us | 2.37 |
| signal.convolve2d 512x512 | 7.27 ms | 3.06 ms | 2.38 |
| linalg.det 200 | 674 us | 282 us | 2.39 |
| linalg.qr 500 | 45.6 ms | 19 ms | 2.40 |
| linalg.lu_factor 200 | 669 us | 278 us | 2.41 |
| stats.ranksums 1e5 | 11.9 ms | 4.92 ms | 2.41 |
| signal.convolve2d 128x128 | 473 us | 196 us | 2.42 |
| stats.rankdata 1e5 | 5.31 ms | 2.19 ms | 2.42 |
| sparse.spsolve tridiagonal 2000 | 247 us | 101 us | 2.44 |
| stats.ks_2samp 1e5 | 21.2 ms | 8.56 ms | 2.47 |
| ndimage.uniform_filter 512x512 | 2.54 ms | 1.01 ms | 2.51 |
| spatial.ConvexHull 1e5 | 7.21 ms | 2.85 ms | 2.53 |
| signal.firwin 1001 | 60 us | 23.3 us | 2.58 |
| ndimage.uniform_filter 1024x1024 | 10.7 ms | 4.14 ms | 2.59 |
| linalg.expm 200 | 27.4 ms | 10.5 ms | 2.60 |
| stats.zscore 1e6 | 1.49 ms | 571 us | 2.60 |
| sparse.cg tridiagonal 2000 | 236 us | 90.4 us | 2.61 |
| special.jv 1e5 | 32 ms | 12.2 ms | 2.62 |
| stats.spearmanr 1e5 | 12.2 ms | 4.59 ms | 2.65 |
| spatial.Delaunay 200 | 238 us | 87.8 us | 2.71 |
| special.jv(2.5) 1e3 | 323 us | 119 us | 2.71 |
| ndimage.sobel 512x512 | 2.16 ms | 792 us | 2.73 |
| interpolate.splev 1e5 | 2.59 ms | 936 us | 2.77 |
| linalg.det 500 | 9.16 ms | 3.29 ms | 2.79 |
| stats.shapiro 4000 | 146 us | 51.9 us | 2.82 |
| interpolate.BSpline eval 1e5 | 2.65 ms | 928 us | 2.85 |
| interpolate.BarycentricInterpolator 200 | 6.08 ms | 2.13 ms | 2.86 |
| linalg.inv 500 | 28 ms | 9.44 ms | 2.97 |
| linalg.inv 200 | 2.08 ms | 699 us | 2.97 |
| linalg.solve 200 | 835 us | 281 us | 2.97 |
| sparse.spsolve 2d 30x30 | 717 us | 240 us | 2.99 |
| stats.mood 1e4 | 1.03 ms | 340 us | 3.02 |
| linalg.solve 500 | 9.76 ms | 3.17 ms | 3.08 |
| sparse.splu 2d 30x30 | 721 us | 233 us | 3.10 |
| stats.hmean 1e5 | 161 us | 51.7 us | 3.12 |
| signal.convolve 1e4x1e2 | 261 us | 81.7 us | 3.20 |
| stats.norm.cdf 1e3 | 24.8 us | 7.68 us | 3.23 |
| signal.welch 1e6 | 23.6 ms | 7.27 ms | 3.25 |
| stats.ks_1samp 1e5 | 5.31 ms | 1.57 ms | 3.37 |
| stats.zscore 1e5 | 201 us | 59.4 us | 3.38 |
| signal.correlate 1e4x1e2 | 262 us | 71.5 us | 3.67 |
| spatial.ConvexHull 1e4 | 752 us | 182 us | 4.13 |
| signal.coherence 1e5 | 24.1 ms | 5.61 ms | 4.30 |
| differentiate.hessian 4 | 7.5 ms | 1.74 ms | 4.31 |
| stats.boxcox 1e4 | 5.76 ms | 1.31 ms | 4.40 |
| special.roots_hermite 500 | 1.09 ms | 246 us | 4.44 |
| stats.sem 1e5 | 139 us | 30.4 us | 4.57 |
| stats.ttest_rel 1e5 | 266 us | 57.8 us | 4.60 |
| spatial.distance_matrix 500x400 | 3.03 ms | 659 us | 4.60 |
| stats.variation 1e5 | 188 us | 40.6 us | 4.62 |
| stats.ttest_ind welch 1e5 | 433 us | 82.4 us | 5.26 |
| stats.ttest_ind 1e5 | 434 us | 82 us | 5.30 |
| stats.ttest_1samp 1e5 | 262 us | 40.5 us | 6.46 |
| signal.csd 1e5 | 12.1 ms | 1.87 ms | 6.49 |
| interpolate.make_smoothing_spline 300 | 1.53 ms | 235 us | 6.49 |
| stats.f_oneway 1e4 | 197 us | 28.9 us | 6.81 |
| signal.welch 2e4 | 1.24 ms | 181 us | 6.84 |
| stats.norm.logpdf 1e5 | 539 us | 77.3 us | 6.97 |
| stats.shapiro 1e3 | 89.7 us | 12 us | 7.48 |
| optimize.direct rosen 2 | 3.88 ms | 475 us | 8.17 |
| signal.periodogram 1e5 | 5.12 ms | 555 us | 9.23 |
| differentiate.jacobian 5 | 486 us | 45.9 us | 10.59 |
| stats.wilcoxon 1e3 | 206 us | 19.2 us | 10.72 |
| integrate.odeint 200 | 2.71 ms | 225 us | 12.07 |
| signal.firwin 101 | 30.6 us | 2.38 us | 12.89 |
| stats.skew 1e6 | 35.6 ms | 2.5 ms | 14.27 |
| optimize.root hybr 10 | 159 us | 8.99 us | 17.67 |
| integrate.quad sin | 242 us | 11.1 us | 21.78 |
| integrate.quad oscillatory | 342 us | 15.3 us | 22.35 |
| stats.bartlett 1e4 | 222 us | 8.32 us | 26.62 |
| stats.describe 1e5 | 7.51 ms | 278 us | 27.06 |
| integrate.dblquad exp | 140 us | 4.9 us | 28.62 |
| optimize.BFGS rosen_der 10 | 1.51 ms | 51.7 us | 29.19 |
| stats.skew 1e5 | 3.65 ms | 117 us | 31.30 |
| stats.kurtosis 1e5 | 3.7 ms | 108 us | 34.36 |
| stats.normaltest 1e5 | 7.37 ms | 212 us | 34.78 |
| integrate.tanhsinh exp | 498 us | 13.4 us | 37.17 |
| cluster.leaves_list 500 | 61.7 us | 1.56 us | 39.52 |
| stats.jarque_bera 1e5 | 7.33 ms | 128 us | 57.33 |
| optimize.linprog 100x200 | 5.73 ms | 89.4 us | 64.10 |
| optimize.brentq | 5.79 us | 84 ns | 68.96 |
| integrate.solve_ivp Radau vdp | 44.4 ms | 643 us | 69.04 |
| optimize.brenth | 5.77 us | 83 ns | 69.55 |
| optimize.bisect | 27.2 us | 378 ns | 72.01 |
| integrate.solve_ivp DOP853 | 23.7 ms | 291 us | 81.29 |
| signal.bessel sos order 8 | 719 us | 8.61 us | 83.51 |
| optimize.ridder | 8.38 us | 98 ns | 85.49 |
| integrate.solve_ivp RK45 | 24.6 ms | 274 us | 89.81 |
| integrate.solve_ivp RK23 | 53.7 ms | 580 us | 92.61 |
| optimize.BFGS rosen 10 | 5.71 ms | 60.8 us | 93.84 |
| special.struve(1.5) 1e5 | 393 ms | 3.74 ms | 105.01 |
| integrate.solve_ivp BDF vdp | 33.3 ms | 276 us | 120.76 |
| optimize.Nelder-Mead rosen 5 | 2.43 ms | 20 us | 121.60 |
| integrate.quad_vec 3 | 227 us | 1.78 us | 127.43 |
| optimize.linprog 30x50 | 1.08 ms | 8.05 us | 133.56 |
| optimize.fminbound | 33.2 us | 246 ns | 134.84 |
| signal.ellip sos order 8 | 284 us | 1.87 us | 151.73 |
| optimize.minimize_scalar brent | 23.8 us | 153 ns | 155.47 |
| signal.butter bandpass sos order 4 | 252 us | 1.49 us | 168.87 |
| signal.cheby1 sos order 8 | 234 us | 1.21 us | 193.50 |
| optimize.L-BFGS-B rosen 10 | 3.77 ms | 18.6 us | 202.52 |
| differentiate.derivative sin 1 | 295 us | 1.44 us | 204.49 |
| signal.butter sos order 8 | 230 us | 1.07 us | 215.89 |
| signal.cheby2 sos order 8 | 256 us | 1.16 us | 221.92 |
| signal.butter ba order 8 | 72.4 us | 297 ns | 243.87 |
| optimize.CG rosen 10 | 39 ms | 92.4 us | 422.25 |
| optimize.Powell rosen 5 | 8.12 ms | 17.9 us | 453.84 |
| optimize.newton | 27.4 us | 55 ns | 498.84 |
