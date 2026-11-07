447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.71**; sci-rs is faster in 267 cases, slower in 180.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.14 ms | 18.8 ms | 0.06 |
| stats.t.ppf(5) 1e5 | 16.9 ms | 186 ms | 0.09 |
| sparse.csgraph.breadth_first_order 1e4 | 31.1 us | 257 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 411 us | 3.23 ms | 0.13 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 199 us | 1.34 ms | 0.15 |
| spatial.KDTree count_neighbors 2000 | 764 us | 4.53 ms | 0.17 |
| optimize.lsq_linear 200x100 | 980 us | 5.39 ms | 0.18 |
| optimize.linear_sum_assignment 500 | 702 us | 3.78 ms | 0.19 |
| signal.wiener 1e4 | 67 us | 343 us | 0.20 |
| sparse.csr matmul 1e4 | 412 us | 2.09 ms | 0.20 |
| cluster.linkage single 1000 | 1.1 ms | 5.49 ms | 0.20 |
| signal.savgol_filter 1e5 | 491 us | 2.41 ms | 0.20 |
| linalg.solve_banded 1e5 | 983 us | 4.36 ms | 0.23 |
| sparse.csgraph.connected_components 1e4 | 27.5 us | 111 us | 0.25 |
| fft.dctn 512x512 | 740 us | 2.81 ms | 0.26 |
| signal.medfilt2d 256x256 | 2.92 ms | 11 ms | 0.26 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.07 ms | 11.3 ms | 0.27 |
| interpolate.CubicSpline construct 1e5 | 1.54 ms | 5.32 ms | 0.29 |
| interpolate.interp1d linear eval 1e6 | 1.96 ms | 6.76 ms | 0.29 |
| fft.dct type1 1e5 | 2.27 ms | 7.81 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 170 us | 582 us | 0.29 |
| special.betainc(2,3) 1e6 | 18.2 ms | 61.6 ms | 0.30 |
| signal.medfilt 1e5 | 724 us | 2.41 ms | 0.30 |
| sparse.eigsh 2d 30x30 | 4.92 ms | 16.3 ms | 0.30 |
| signal.sosfilt 1e5 | 436 us | 1.44 ms | 0.30 |
| linalg.solve_triangular 500 | 72.1 us | 232 us | 0.31 |
| special.betainc 1e5 | 1.87 ms | 6.02 ms | 0.31 |
| ndimage.sum_labels 256x256 | 196 us | 626 us | 0.31 |
| special.betainc(2,3) 1e3 | 19.1 us | 60.7 us | 0.31 |
| signal.remez 101 | 153 us | 473 us | 0.32 |
| interpolate.make_interp_spline 1000 | 67 us | 203 us | 0.33 |
| interpolate.splrep 1000 | 67.6 us | 198 us | 0.34 |
| spatial.Delaunay 2000 | 2.53 ms | 7.28 ms | 0.35 |
| ndimage.rank_filter 256x256 | 1.91 ms | 5.49 ms | 0.35 |
| ndimage.median_filter 256x256 k5 | 1.92 ms | 5.48 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.03 ms | 2.92 ms | 0.35 |
| ndimage.percentile_filter 256x256 | 1.81 ms | 5.06 ms | 0.36 |
| stats.beta.cdf(2,3) 1e5 | 2.22 ms | 6.08 ms | 0.37 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 429 us | 0.37 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 3.3 ms | 0.37 |
| signal.freqz 8192 | 153 us | 395 us | 0.39 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 5.72 ms | 0.40 |
| spatial.pdist cityblock 1000x10 | 776 us | 1.93 ms | 0.40 |
| stats.trim_mean 1e5 | 620 us | 1.52 ms | 0.41 |
| signal.oaconvolve 1e6x1e3 | 9.06 ms | 22 ms | 0.41 |
| ndimage.label 512x512 | 630 us | 1.53 ms | 0.41 |
| spatial.Voronoi 1000 | 2.37 ms | 5.69 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 783 us | 1.86 ms | 0.42 |
| sparse.svds 2d 30x30 | 7.45 ms | 17.4 ms | 0.43 |
| fft.fft2 1024x1024 | 3.18 ms | 7.37 ms | 0.43 |
| linalg.solve_banded 1e3 | 18.5 us | 42.6 us | 0.43 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.82 ms | 0.44 |
| special.softmax 1e6 | 914 us | 2.09 ms | 0.44 |
| fft.fft2 512x512 | 645 us | 1.45 ms | 0.45 |
| signal.decimate 1e5 | 1.33 ms | 2.95 ms | 0.45 |
| signal.sosfreqz 8192 | 613 us | 1.35 ms | 0.45 |
| interpolate.UnivariateSpline 500 | 1.34 ms | 2.88 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.53 ms | 9.74 ms | 0.47 |
| fft.fft 1e6 | 5.65 ms | 12.1 ms | 0.47 |
| fft.rfft2 256x256 | 131 us | 274 us | 0.48 |
| spatial.cdist euclidean 500x400 | 287 us | 591 us | 0.49 |
| optimize.curve_fit exp 1000 | 173 us | 356 us | 0.49 |
| fft.fftn 64x64x64 | 798 us | 1.62 ms | 0.49 |
| fft.fft2 256x256 | 154 us | 311 us | 0.49 |
| cluster.linkage complete 1000 | 3.18 ms | 6.36 ms | 0.50 |
| signal.spectrogram 1e5 | 507 us | 988 us | 0.51 |
| optimize.linear_sum_assignment 100 | 35.3 us | 68.5 us | 0.52 |
| fft.rfft2 512x512 | 566 us | 1.08 ms | 0.52 |
| cluster.linkage ward 1000 | 3.69 ms | 6.96 ms | 0.53 |
| interpolate.CubicSpline eval 1e6 | 4.18 ms | 7.85 ms | 0.53 |
| special.erfcx 1e5 | 208 us | 384 us | 0.54 |
| cluster.linkage average 1000 | 3.37 ms | 6.12 ms | 0.55 |
| fft.fft 10007 | 294 us | 532 us | 0.55 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.45 ms | 9.82 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 842 us | 1.52 ms | 0.56 |
| cluster.linkage ward 300 | 382 us | 683 us | 0.56 |
| fftpack.dst 1e5 | 469 us | 836 us | 0.56 |
| fft.rfft2 1024x1024 | 2.54 ms | 4.47 ms | 0.57 |
| sparse.csgraph.floyd_warshall 300 | 8.19 ms | 14.4 ms | 0.57 |
| fft.dst type2 1e5 | 474 us | 832 us | 0.57 |
| spatial.pdist euclidean 2000x3 | 2.84 ms | 4.9 ms | 0.58 |
| special.betaincinv(2,3) 1e5 | 35.3 ms | 60.2 ms | 0.59 |
| cluster.cophenet 500 | 168 us | 287 us | 0.59 |
| ndimage.grey_erosion 256x256 | 464 us | 783 us | 0.59 |
| stats.beta.ppf(2,3) 1e5 | 36.1 ms | 60.1 ms | 0.60 |
| fft.dct type2 1e6 | 6.22 ms | 10.3 ms | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.69 ms | 4.43 ms | 0.61 |
| spatial.pdist 500x3 | 187 us | 307 us | 0.61 |
| special.roots_laguerre 500 | 3.34 ms | 5.39 ms | 0.62 |
| special.stdtr(5) 1e5 | 7.29 ms | 11.8 ms | 0.62 |
| spatial.squareform 1000 | 257 us | 414 us | 0.62 |
| special.roots_legendre 1000 | 13.7 ms | 21.9 ms | 0.62 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 3.62 ms | 0.63 |
| fftpack.dct 1e5 | 456 us | 718 us | 0.64 |
| fft.dct 1e5 | 461 us | 725 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.88 ms | 9.25 ms | 0.64 |
| cluster.linkage centroid 1000 | 4.28 ms | 6.69 ms | 0.64 |
| sparse.csr tocsc 1e4 | 58.3 us | 90.8 us | 0.64 |
| signal.find_peaks 1e5 | 165 us | 257 us | 0.64 |
| fftpack.shift 1e5 | 843 us | 1.31 ms | 0.64 |
| fft.dct type3 1e5 | 457 us | 710 us | 0.64 |
| differentiate.derivative sin 1e3 | 1.08 ms | 1.68 ms | 0.65 |
| interpolate.CubicSpline 2000 eval 1e5 | 531 us | 809 us | 0.66 |
| ndimage.white_tophat 256x256 | 920 us | 1.4 ms | 0.66 |
| spatial.pdist cosine 1000x10 | 807 us | 1.21 ms | 0.67 |
| special.dawsn 1e5 | 258 us | 387 us | 0.67 |
| ndimage.grey_opening 256x256 | 922 us | 1.38 ms | 0.67 |
| fft.idct type2 1e5 | 476 us | 713 us | 0.67 |
| special.erfinv 1e5 | 598 us | 889 us | 0.67 |
| fftpack.fft 1e5 | 452 us | 671 us | 0.67 |
| special.softmax 1e5 | 96.6 us | 143 us | 0.68 |
| ndimage.spline_filter 256x256 | 698 us | 1.02 ms | 0.68 |
| ndimage.maximum_filter 512x512 | 2.16 ms | 3.15 ms | 0.68 |
| fft.fft 1e5 | 452 us | 659 us | 0.69 |
| signal.upfirdn 1e4 | 51.7 us | 74.4 us | 0.70 |
| special.log_softmax 1e5 | 93.8 us | 134 us | 0.70 |
| stats.t.cdf(5) 1e5 | 9.64 ms | 13.7 ms | 0.70 |
| cluster.vq 1e5 | 2 ms | 2.83 ms | 0.70 |
| sparse.csr transpose 1e4 | 63.9 us | 90.5 us | 0.71 |
| integrate.trapezoid 1e6 | 538 us | 759 us | 0.71 |
| spatial.KDTree build 1e4 | 1.37 ms | 1.93 ms | 0.71 |
| spatial.pdist correlation 1000x10 | 824 us | 1.14 ms | 0.72 |
| fft.dct type2 1e3 | 4.81 us | 6.62 us | 0.73 |
| stats.gmean 1e5 | 140 us | 191 us | 0.73 |
| optimize.nnls 200x100 | 14.2 us | 18.9 us | 0.75 |
| special.roots_laguerre 100 | 161 us | 213 us | 0.75 |
| ndimage.zoom order1 256x256 x2 | 2.31 ms | 3.05 ms | 0.76 |
| ndimage.affine_transform 256x256 | 3.04 ms | 4.02 ms | 0.76 |
| signal.lfilter 1e6 | 3.75 ms | 4.94 ms | 0.76 |
| signal.lfilter 1e5 | 375 us | 494 us | 0.76 |
| signal.filtfilt 1e5 | 798 us | 1.04 ms | 0.77 |
| fftpack.cs_diff 1e5 | 829 us | 1.08 ms | 0.77 |
| integrate.simpson 1e6 | 444 us | 576 us | 0.77 |
| special.roots_legendre 100 | 173 us | 220 us | 0.78 |
| ndimage.morphological_gradient 256x256 | 884 us | 1.12 ms | 0.79 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.54 ms | 0.80 |
| signal.resample_poly 1e4 | 127 us | 155 us | 0.82 |
| special.expit 1e5 | 322 us | 390 us | 0.82 |
| fftpack.diff 1e5 | 825 us | 1e+03 us | 0.83 |
| fftpack.irfft 1e5 | 426 us | 515 us | 0.83 |
| signal.hilbert 1e5 | 1.25 ms | 1.51 ms | 0.83 |
| special.ndtri 1e5 | 586 us | 707 us | 0.83 |
| fftpack.tilbert 1e5 | 824 us | 987 us | 0.84 |
| linalg.sqrtm 100 | 2.03 ms | 2.43 ms | 0.84 |
| ndimage.rotate 128x128 | 893 us | 1.06 ms | 0.84 |
| ndimage.map_coordinates 128x128 2e4 | 879 us | 1.04 ms | 0.84 |
| spatial.pdist minkowski3 1000x10 | 35 ms | 41.3 ms | 0.85 |
| special.logit 1e5 | 354 us | 416 us | 0.85 |
| special.erfcinv 1e5 | 747 us | 878 us | 0.85 |
| special.yv(1.5) 1e5 | 9.72 ms | 11.4 ms | 0.85 |
| fft.dct type4 1e5 | 445 us | 521 us | 0.86 |
| integrate.cumulative_trapezoid 1e6 | 2.88 ms | 3.36 ms | 0.86 |
| linalg.norm 500 | 120 us | 141 us | 0.86 |
| ndimage.binary_fill_holes 256x256 | 547 us | 638 us | 0.86 |
| sparse.csr matvec 1e4 | 16.9 us | 19.7 us | 0.86 |
| special.airy 1e5 | 16.9 ms | 19.7 ms | 0.86 |
| fftpack.rfft 1e5 | 413 us | 480 us | 0.86 |
| fftpack.rfft 1e6 | 5.08 ms | 5.89 ms | 0.86 |
| spatial.pdist chebyshev 1000x10 | 1.55 ms | 1.78 ms | 0.87 |
| special.roots_jacobi 200 | 848 us | 971 us | 0.87 |
| special.kv(2.5) 1e5 | 7.03 ms | 8.04 ms | 0.87 |
| cluster.kmeans 1e4 | 2.42 ms | 2.74 ms | 0.89 |
| spatial.procrustes 1000x3 | 58.9 us | 66.1 us | 0.89 |
| cluster.kmeans2 1e4 | 1.33 ms | 1.49 ms | 0.89 |
| fftpack.hilbert 1e5 | 825 us | 915 us | 0.90 |
| integrate.trapezoid 1e5 | 60.8 us | 64.9 us | 0.94 |
| sparse.diags 1e5 | 414 us | 438 us | 0.94 |
| fft.irfft 1e5 | 444 us | 465 us | 0.95 |
| fft.fft 1e3 | 4.41 us | 4.56 us | 0.97 |
| ndimage.median_filter 128x128 k3 | 219 us | 225 us | 0.97 |
| special.erf 1e5 | 744 us | 766 us | 0.97 |
| special.iv(2.5) 1e5 | 7.88 ms | 8.1 ms | 0.97 |
| stats.ecdf 1e5 | 1.51 ms | 1.55 ms | 0.98 |
| stats.kendalltau 2000 | 154 us | 158 us | 0.98 |
| sparse.gmres 2d 100x100 | 107 ms | 109 ms | 0.98 |
| special.expn(2) 1e5 | 11.4 ms | 11.5 ms | 0.99 |
| linalg.pinv 200 | 10.5 ms | 10.6 ms | 0.99 |
| special.ndtr 1e5 | 772 us | 776 us | 0.99 |
| ndimage.median_filter 512x512 k3 | 3.6 ms | 3.6 ms | 1.00 |
| fft.fht 1e4 | 555 us | 556 us | 1.00 |
| special.erf 1e6 | 7.64 ms | 7.63 ms | 1.00 |
| special.k0 1e5 | 2.15 ms | 2.14 ms | 1.00 |
| special.k1 1e5 | 2.18 ms | 2.16 ms | 1.01 |
| special.erfi 1e5 | 593 us | 587 us | 1.01 |
| special.erfc 1e5 | 686 us | 678 us | 1.01 |
| signal.detrend 1e5 | 1.13 ms | 1.11 ms | 1.02 |
| fft.rfft 1e6 | 5.19 ms | 5.08 ms | 1.02 |
| special.i0e 1e5 | 1.98 ms | 1.94 ms | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.59 ms | 5.45 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.7 ms | 5.55 ms | 1.03 |
| signal.fftconvolve 1e5x1e3 | 1.53 ms | 1.49 ms | 1.03 |
| fft.rfft 1e5 | 433 us | 421 us | 1.03 |
| special.gammainc(2.5) 1e6 | 57.1 ms | 55.4 ms | 1.03 |
| special.i1 1e5 | 2.27 ms | 2.19 ms | 1.04 |
| linalg.svd 50 | 255 us | 245 us | 1.04 |
| signal.resample 1e5 | 695 us | 666 us | 1.04 |
| integrate.cumulative_trapezoid 1e5 | 281 us | 269 us | 1.05 |
| special.erf 1e3 | 8.11 us | 7.64 us | 1.06 |
| fft.ifft 1e5 | 773 us | 725 us | 1.07 |
| special.roots_hermite 100 | 135 us | 127 us | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.9 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.1 ms | 5.62 ms | 1.08 |
| sparse.bicgstab 2d 100x100 | 10.8 ms | 9.93 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.4 ms | 1.09 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 453 us | 413 us | 1.10 |
| special.gammaincinv(2.5) 1e5 | 26.7 ms | 24.4 ms | 1.10 |
| special.i0 1e5 | 2.36 ms | 2.15 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 27.2 ms | 24.5 ms | 1.11 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33 ms | 29.7 ms | 1.11 |
| linalg.solve_sylvester 100 | 4.61 ms | 4.14 ms | 1.11 |
| ndimage.shift 256x256 | 2.69 ms | 2.4 ms | 1.12 |
| stats.chi2.cdf(4) 1e5 | 3.16 ms | 2.82 ms | 1.12 |
| special.ellipe 1e5 | 671 us | 591 us | 1.13 |
| special.spence 1e5 | 1.01 ms | 888 us | 1.14 |
| special.j1 1e5 | 886 us | 778 us | 1.14 |
| sparse.minres 2d 100x100 | 7.13 ms | 6.25 ms | 1.14 |
| stats.chi2.ppf(4) 1e5 | 20.9 ms | 18.3 ms | 1.14 |
| interpolate.pchip construct 1e5 | 910 us | 792 us | 1.15 |
| linalg.polar 200 | 11.8 ms | 10.2 ms | 1.16 |
| special.j0 1e5 | 899 us | 774 us | 1.16 |
| special.sici 1e5 | 1.2 ms | 1.03 ms | 1.17 |
| linalg.eigh 200 | 9.23 ms | 7.87 ms | 1.17 |
| special.loggamma 1e5 | 713 us | 607 us | 1.17 |
| signal.lfilter 1e3 | 5.91 us | 4.99 us | 1.19 |
| special.gammaln 1e5 | 692 us | 584 us | 1.19 |
| special.gammaln 1e6 | 6.92 ms | 5.84 ms | 1.19 |
| linalg.sqrtm 200 | 17.4 ms | 14.5 ms | 1.20 |
| special.log_ndtr 1e5 | 1.25 ms | 1.04 ms | 1.21 |
| special.gamma 1e5 | 489 us | 403 us | 1.21 |
| sparse.cg 2d 100x100 | 7.55 ms | 6.19 ms | 1.22 |
| linalg.solve_continuous_lyapunov 100 | 3.04 ms | 2.49 ms | 1.22 |
| interpolate.akima construct 1e5 | 1.05 ms | 854 us | 1.22 |
| linalg.eig 50 | 241 us | 196 us | 1.23 |
| special.y1 1e5 | 1.18 ms | 957 us | 1.23 |
| linalg.eigvalsh 200 | 1.5 ms | 1.22 ms | 1.23 |
| linalg.cholesky 200 | 340 us | 274 us | 1.24 |
| sparse.coo tocsr 8e4 | 281 us | 225 us | 1.25 |
| stats.t.pdf(5) 1e5 | 2.51 ms | 2.01 ms | 1.25 |
| linalg.norm 200 | 20.2 us | 16.1 us | 1.25 |
| special.y0 1e5 | 1.18 ms | 918 us | 1.29 |
| special.gammaln 1e3 | 7.66 us | 5.91 us | 1.30 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 418 ms | 317 ms | 1.32 |
| stats.yeojohnson 1e4 | 2.36 ms | 1.79 ms | 1.32 |
| sparse.kron 100 | 211 us | 159 us | 1.32 |
| spatial.KDTree query 300 of 3000 | 305 us | 227 us | 1.34 |
| fft.rfft 1e3 | 4.41 us | 3.27 us | 1.35 |
| linalg.inv 50 | 42 us | 31.1 us | 1.35 |
| special.gamma 1e3 | 5.57 us | 4.12 us | 1.35 |
| linalg.eigvals 200 | 7.2 ms | 5.3 ms | 1.36 |
| special.psi 1e5 | 678 us | 491 us | 1.38 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 16.1 ms | 1.39 |
| ndimage.zoom 128x128 x2 | 2.22 ms | 1.6 ms | 1.39 |
| linalg.eigh 500 | 89.7 ms | 64.1 ms | 1.40 |
| cluster.whiten 1e5 | 2.26 ms | 1.61 ms | 1.40 |
| linalg.eigvalsh 500 | 18.5 ms | 13.2 ms | 1.40 |
| linalg.solve_toeplitz 1000 | 909 us | 640 us | 1.42 |
| linalg.cholesky 500 | 4.65 ms | 3.26 ms | 1.43 |
| spatial.KDTree query 1e4 of 1e4 | 8.43 ms | 5.88 ms | 1.43 |
| stats.energy_distance 1e5 | 17.7 ms | 12.3 ms | 1.44 |
| stats.norm.sf 1e5 | 1.11 ms | 770 us | 1.45 |
| special.jn_zeros 200 | 1.65 ms | 1.14 ms | 1.45 |
| stats.wasserstein_distance 1e5 | 17.7 ms | 12.3 ms | 1.45 |
| stats.norm.ppf 1e5 | 1.08 ms | 744 us | 1.45 |
| signal.fftconvolve 1e3x1e2 | 26.4 us | 18.1 us | 1.46 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 8.31 ms | 1.47 |
| cluster.fcluster maxclust 500 | 58 us | 39 us | 1.49 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 8.22 ms | 1.49 |
| special.ellipk 1e5 | 697 us | 465 us | 1.50 |
| linalg.solve_discrete_lyapunov 100 | 4.67 ms | 3.12 ms | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 6 ms | 4 ms | 1.50 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.13 ms | 1.52 |
| ndimage.distance_transform_edt 128x128 | 293 us | 193 us | 1.52 |
| stats.norm.cdf 1e5 | 1.11 ms | 728 us | 1.53 |
| stats.kruskal 1e4 | 1.63 ms | 1.06 ms | 1.53 |
| special.fresnel 1e5 | 2.56 ms | 1.65 ms | 1.55 |
| special.exp1 1e5 | 16.8 ms | 10.8 ms | 1.55 |
| linalg.svdvals 200 | 3.73 ms | 2.38 ms | 1.57 |
| stats.tukey_hsd 1e3 | 25.4 ms | 16.1 ms | 1.58 |
| stats.sigmaclip 1e5 | 120 us | 75.8 us | 1.58 |
| sparse.spsolve 2d 60x60 | 3.38 ms | 2.1 ms | 1.61 |
| linalg.eig 200 | 15.6 ms | 9.62 ms | 1.62 |
| stats.mannwhitneyu 1e5 | 12.5 ms | 7.7 ms | 1.63 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 653 us | 1.64 |
| linalg.logm 100 | 10.6 ms | 6.36 ms | 1.66 |
| special.expi 1e5 | 8.35 ms | 5 ms | 1.67 |
| stats.norm.pdf 1e5 | 531 us | 315 us | 1.69 |
| special.logsumexp 1e5 | 210 us | 124 us | 1.69 |
| signal.convolve2d 512x512 | 7.33 ms | 4.31 ms | 1.70 |
| ndimage.gaussian_filter 128x128 | 148 us | 86.5 us | 1.71 |
| cluster.optimal_leaf_ordering 200 | 5.67 ms | 3.3 ms | 1.72 |
| stats.iqr 1e5 | 450 us | 262 us | 1.72 |
| integrate.simpson 1e5 | 79.9 us | 46.3 us | 1.72 |
| linalg.schur 200 | 13.2 ms | 7.54 ms | 1.75 |
| signal.convolve2d 128x128 | 475 us | 269 us | 1.76 |
| optimize.root hybr 50 | 581 us | 330 us | 1.76 |
| integrate.romb 65537 | 66 us | 37.3 us | 1.77 |
| sparse.csgraph.dijkstra all 1000 | 81.9 ms | 46 ms | 1.78 |
| stats.siegelslopes 1e3 | 5.94 ms | 3.32 ms | 1.79 |
| stats.norm.cdf 1e6 | 13.9 ms | 7.75 ms | 1.80 |
| stats.laplace.pdf 1e5 | 498 us | 275 us | 1.81 |
| linalg.solve pos 200 | 482 us | 266 us | 1.81 |
| linalg.null_space 200 | 8.23 ms | 4.52 ms | 1.82 |
| linalg.svd 200 | 8.25 ms | 4.53 ms | 1.82 |
| stats.expon.ppf 1e5 | 775 us | 423 us | 1.83 |
| linalg.lstsq 400x200 | 7.98 ms | 4.28 ms | 1.87 |
| stats.pearsonr 1e5 | 361 us | 193 us | 1.87 |
| sparse.csgraph.johnson 300 | 7.44 ms | 3.91 ms | 1.90 |
| optimize.least_squares exp 1000 | 499 us | 261 us | 1.91 |
| linalg.expm 50 | 378 us | 196 us | 1.92 |
| special.beta(2.5) 1e5 | 2.48 ms | 1.28 ms | 1.94 |
| linalg.hessenberg 200 | 4.56 ms | 2.33 ms | 1.95 |
| linalg.qr 200 | 2.76 ms | 1.41 ms | 1.95 |
| special.logsumexp 1e6 | 4.63 ms | 2.36 ms | 1.96 |
| linalg.solve 50 | 30.7 us | 15.4 us | 1.99 |
| linalg.solve pos 500 | 6.49 ms | 3.21 ms | 2.02 |
| special.zeta 1e5 | 1.25 ms | 603 us | 2.07 |
| linalg.svdvals 500 | 46.7 ms | 22.4 ms | 2.09 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.76 ms | 1.31 ms | 2.11 |
| linalg.svd 500 | 110 ms | 52 ms | 2.12 |
| special.zetac 1e5 | 1.22 ms | 577 us | 2.12 |
| stats.logistic.cdf 1e5 | 746 us | 338 us | 2.21 |
| stats.linregress 1e5 | 339 us | 152 us | 2.23 |
| linalg.sinm 100 | 11.3 ms | 5.02 ms | 2.25 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.35 ms | 574 us | 2.36 |
| ndimage.gaussian_laplace 256x256 | 1.3 ms | 549 us | 2.37 |
| stats.binned_statistic 1e5 | 967 us | 407 us | 2.38 |
| stats.rankdata 1e5 | 5.32 ms | 2.22 ms | 2.39 |
| stats.ks_2samp 1e5 | 20.8 ms | 8.66 ms | 2.40 |
| stats.ranksums 1e5 | 11.8 ms | 4.89 ms | 2.41 |
| ndimage.correlate1d 512x512 | 601 us | 247 us | 2.43 |
| linalg.lu_factor 200 | 676 us | 278 us | 2.43 |
| linalg.det 200 | 696 us | 282 us | 2.47 |
| linalg.expm 500 | 427 ms | 173 ms | 2.47 |
| linalg.qr 500 | 45.9 ms | 18.4 ms | 2.49 |
| spatial.ConvexHull 1e5 | 7.22 ms | 2.83 ms | 2.55 |
| sparse.cg tridiagonal 2000 | 235 us | 91.3 us | 2.58 |
| stats.zscore 1e6 | 1.5 ms | 578 us | 2.59 |
| special.jv 1e5 | 32.3 ms | 12.4 ms | 2.61 |
| signal.firwin 1001 | 61.6 us | 23.4 us | 2.63 |
| stats.spearmanr 1e5 | 12.3 ms | 4.59 ms | 2.67 |
| sparse.spsolve tridiagonal 2000 | 247 us | 92.2 us | 2.68 |
| special.jv(2.5) 1e3 | 326 us | 121 us | 2.70 |
| spatial.Delaunay 200 | 244 us | 88.7 us | 2.75 |
| linalg.expm 200 | 28 ms | 10.1 ms | 2.76 |
| stats.shapiro 4000 | 145 us | 52.3 us | 2.76 |
| interpolate.splev 1e5 | 2.62 ms | 936 us | 2.80 |
| stats.median_abs_deviation 1e5 | 888 us | 317 us | 2.80 |
| interpolate.BSpline eval 1e5 | 2.66 ms | 922 us | 2.89 |
| ndimage.correlate 256x256 | 443 us | 151 us | 2.93 |
| ndimage.convolve 256x256 | 445 us | 151 us | 2.94 |
| linalg.solve 200 | 833 us | 278 us | 2.99 |
| stats.mood 1e4 | 1.02 ms | 340 us | 3.00 |
| stats.hmean 1e5 | 161 us | 52.7 us | 3.06 |
| linalg.inv 200 | 2.16 ms | 703 us | 3.08 |
| interpolate.BarycentricInterpolator 200 | 6.38 ms | 2.07 ms | 3.08 |
| linalg.det 500 | 9.12 ms | 2.96 ms | 3.09 |
| linalg.lu_factor 500 | 9.12 ms | 2.93 ms | 3.11 |
| sparse.splu 2d 30x30 | 724 us | 231 us | 3.14 |
| sparse.spsolve 2d 30x30 | 718 us | 227 us | 3.16 |
| signal.correlate 1e4x1e2 | 263 us | 81.8 us | 3.21 |
| signal.convolve 1e4x1e2 | 261 us | 81 us | 3.23 |
| stats.norm.cdf 1e3 | 25 us | 7.71 us | 3.24 |
| linalg.solve 500 | 9.81 ms | 2.98 ms | 3.29 |
| signal.welch 1e6 | 23.9 ms | 7.21 ms | 3.32 |
| stats.zscore 1e5 | 197 us | 59.2 us | 3.33 |
| ndimage.gaussian_filter 512x512 | 3.29 ms | 988 us | 3.33 |
| stats.ks_1samp 1e5 | 5.31 ms | 1.59 ms | 3.35 |
| linalg.inv 500 | 28.2 ms | 8.21 ms | 3.44 |
| stats.theilslopes 1e3 | 32.4 ms | 8.78 ms | 3.69 |
| spatial.ConvexHull 1e4 | 750 us | 182 us | 4.13 |
| signal.coherence 1e5 | 24 ms | 5.59 ms | 4.29 |
| stats.boxcox 1e4 | 5.8 ms | 1.33 ms | 4.36 |
| differentiate.hessian 4 | 7.63 ms | 1.72 ms | 4.43 |
| ndimage.gaussian_filter 1024x1024 | 14.3 ms | 3.21 ms | 4.45 |
| special.roots_hermite 500 | 1.12 ms | 250 us | 4.50 |
| stats.sem 1e5 | 140 us | 30.8 us | 4.53 |
| stats.variation 1e5 | 189 us | 40.7 us | 4.65 |
| stats.ttest_rel 1e5 | 268 us | 56.6 us | 4.73 |
| spatial.distance_matrix 500x400 | 3.07 ms | 635 us | 4.84 |
| stats.levene 1e4 | 330 us | 65.1 us | 5.07 |
| stats.ttest_ind welch 1e5 | 431 us | 82.4 us | 5.23 |
| stats.ttest_ind 1e5 | 433 us | 82.1 us | 5.28 |
| ndimage.laplace 512x512 | 2.16 ms | 380 us | 5.70 |
| signal.csd 1e5 | 12 ms | 1.89 ms | 6.35 |
| interpolate.make_smoothing_spline 300 | 1.53 ms | 239 us | 6.40 |
| stats.ttest_1samp 1e5 | 266 us | 40.4 us | 6.58 |
| ndimage.uniform_filter 512x512 | 2.35 ms | 350 us | 6.72 |
| stats.norm.logpdf 1e5 | 521 us | 77.5 us | 6.73 |
| ndimage.binary_dilation 512x512 | 670 us | 96.9 us | 6.91 |
| signal.welch 2e4 | 1.26 ms | 179 us | 7.02 |
| stats.f_oneway 1e4 | 197 us | 27.7 us | 7.09 |
| stats.shapiro 1e3 | 89.5 us | 12 us | 7.44 |
| ndimage.uniform_filter 1024x1024 | 10.5 ms | 1.41 ms | 7.50 |
| ndimage.binary_erosion 512x512 | 741 us | 97 us | 7.64 |
| ndimage.prewitt 512x512 | 1.91 ms | 246 us | 7.76 |
| optimize.direct rosen 2 | 3.95 ms | 497 us | 7.95 |
| ndimage.binary_opening 512x512 | 1.81 ms | 195 us | 9.31 |
| ndimage.sobel 512x512 | 2.24 ms | 241 us | 9.32 |
| signal.periodogram 1e5 | 5.42 ms | 556 us | 9.75 |
| stats.wilcoxon 1e3 | 209 us | 19.1 us | 10.93 |
| differentiate.jacobian 5 | 497 us | 44.1 us | 11.27 |
| integrate.fixed_quad 100 | 9.02 us | 788 ns | 11.45 |
| integrate.odeint 200 | 2.71 ms | 229 us | 11.83 |
| signal.firwin 101 | 31 us | 2.39 us | 13.00 |
| stats.skew 1e6 | 36.4 ms | 2.41 ms | 15.08 |
| optimize.root hybr 10 | 160 us | 9.08 us | 17.60 |
| integrate.quad sin | 254 us | 11.3 us | 22.50 |
| integrate.quad oscillatory | 352 us | 15.4 us | 22.90 |
| stats.bartlett 1e4 | 222 us | 8.5 us | 26.12 |
| stats.describe 1e5 | 7.53 ms | 280 us | 26.86 |
| optimize.BFGS rosen_der 10 | 1.51 ms | 54.3 us | 27.89 |
| integrate.dblquad exp | 144 us | 4.79 us | 30.14 |
| stats.skew 1e5 | 3.69 ms | 118 us | 31.19 |
| stats.normaltest 1e5 | 7.3 ms | 222 us | 32.85 |
| stats.kurtosis 1e5 | 3.69 ms | 107 us | 34.44 |
| integrate.tanhsinh exp | 524 us | 13.6 us | 38.38 |
| cluster.leaves_list 500 | 61.8 us | 1.55 us | 39.74 |
| stats.jarque_bera 1e5 | 7.24 ms | 129 us | 56.10 |
| integrate.solve_ivp Radau vdp | 44.6 ms | 687 us | 64.93 |
| optimize.linprog 100x200 | 5.86 ms | 84.8 us | 69.03 |
| optimize.brenth | 5.81 us | 83 ns | 70.04 |
| optimize.bisect | 27.1 us | 380 ns | 71.43 |
| optimize.brentq | 6.04 us | 84 ns | 71.90 |
| integrate.solve_ivp DOP853 | 24 ms | 293 us | 81.75 |
| integrate.solve_ivp RK45 | 24.8 ms | 296 us | 83.53 |
| signal.bessel sos order 8 | 734 us | 8.61 us | 85.30 |
| optimize.ridder | 8.46 us | 98 ns | 86.35 |
| integrate.solve_ivp RK23 | 53.7 ms | 598 us | 89.71 |
| optimize.BFGS rosen 10 | 5.78 ms | 62.4 us | 92.71 |
| special.struve(1.5) 1e5 | 395 ms | 3.79 ms | 104.20 |
| integrate.solve_ivp BDF vdp | 33.4 ms | 282 us | 118.76 |
| optimize.Nelder-Mead rosen 5 | 2.4 ms | 20.1 us | 119.44 |
| optimize.fminbound | 33.4 us | 246 ns | 135.81 |
| optimize.linprog 30x50 | 1.09 ms | 7.69 us | 141.58 |
| signal.ellip sos order 8 | 288 us | 1.88 us | 153.54 |
| integrate.quad_vec 3 | 225 us | 1.46 us | 154.32 |
| optimize.minimize_scalar brent | 24.2 us | 154 ns | 156.99 |
| signal.butter bandpass sos order 4 | 253 us | 1.54 us | 164.29 |
| optimize.L-BFGS-B rosen 10 | 3.76 ms | 18.4 us | 203.80 |
| signal.cheby1 sos order 8 | 242 us | 1.18 us | 204.68 |
| differentiate.derivative sin 1 | 300 us | 1.45 us | 206.81 |
| signal.cheby2 sos order 8 | 259 us | 1.22 us | 211.81 |
| signal.butter sos order 8 | 235 us | 1.06 us | 221.92 |
| signal.butter ba order 8 | 73.4 us | 306 ns | 239.78 |
| optimize.CG rosen 10 | 39.2 ms | 93 us | 421.98 |
| optimize.Powell rosen 5 | 8.07 ms | 17.6 us | 457.54 |
| optimize.newton | 27.5 us | 56 ns | 491.82 |
