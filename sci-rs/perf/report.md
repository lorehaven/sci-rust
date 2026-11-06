447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.33**; sci-rs is faster in 232 cases, slower in 215.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| integrate.fixed_quad 100 | 8.9 us | 340 us | 0.03 |
| cluster.fcluster maxclust 500 | 58.2 us | 1.79 ms | 0.03 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 18.1 ms | 0.06 |
| sparse.csr tocsc 1e4 | 57.5 us | 798 us | 0.07 |
| stats.kendalltau 2000 | 155 us | 2 ms | 0.08 |
| sparse.csr transpose 1e4 | 62.9 us | 796 us | 0.08 |
| spatial.pdist correlation 1000x10 | 830 us | 10.4 ms | 0.08 |
| sparse.csgraph.connected_components 1e4 | 27.1 us | 339 us | 0.08 |
| stats.t.ppf(5) 1e5 | 16.8 ms | 180 ms | 0.09 |
| special.roots_hermite 500 | 1.1 ms | 9.99 ms | 0.11 |
| fft.dctn 512x512 | 750 us | 6.63 ms | 0.11 |
| special.zetac 1e5 | 1.22 ms | 10.2 ms | 0.12 |
| sparse.csgraph.breadth_first_order 1e4 | 30.7 us | 252 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 401 us | 3.19 ms | 0.13 |
| special.zeta 1e5 | 1.24 ms | 9.81 ms | 0.13 |
| ndimage.convolve 256x256 | 449 us | 3.43 ms | 0.13 |
| ndimage.correlate 256x256 | 456 us | 3.44 ms | 0.13 |
| sparse.diags 1e5 | 416 us | 2.83 ms | 0.15 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 1.32 ms | 0.15 |
| stats.iqr 1e5 | 445 us | 2.98 ms | 0.15 |
| fft.dct type1 1e5 | 2.27 ms | 14.7 ms | 0.15 |
| fft.dct type4 1e5 | 456 us | 2.87 ms | 0.16 |
| optimize.lsq_linear 200x100 | 967 us | 5.92 ms | 0.16 |
| spatial.KDTree count_neighbors 2000 | 753 us | 4.48 ms | 0.17 |
| optimize.linear_sum_assignment 500 | 688 us | 4.03 ms | 0.17 |
| sparse.csr matmul 1e4 | 409 us | 2.3 ms | 0.18 |
| special.roots_legendre 1000 | 13.7 ms | 76.5 ms | 0.18 |
| ndimage.label 512x512 | 618 us | 3.24 ms | 0.19 |
| signal.wiener 1e4 | 65.6 us | 341 us | 0.19 |
| ndimage.zoom order1 256x256 x2 | 2.3 ms | 11.9 ms | 0.19 |
| fft.fftn 64x64x64 | 795 us | 4.09 ms | 0.19 |
| signal.savgol_filter 1e5 | 482 us | 2.38 ms | 0.20 |
| ndimage.binary_opening 512x512 | 1.78 ms | 8.73 ms | 0.20 |
| spatial.pdist cosine 1000x10 | 805 us | 3.92 ms | 0.21 |
| fft.dct type3 1e5 | 458 us | 2.18 ms | 0.21 |
| fft.fht 1e4 | 538 us | 2.54 ms | 0.21 |
| cluster.linkage single 1000 | 1.11 ms | 5.09 ms | 0.22 |
| fft.idct type2 1e5 | 472 us | 2.17 ms | 0.22 |
| linalg.solve_banded 1e5 | 981 us | 4.26 ms | 0.23 |
| ndimage.rank_filter 256x256 | 1.88 ms | 7.61 ms | 0.25 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 8.86 ms | 0.25 |
| ndimage.median_filter 256x256 k5 | 1.88 ms | 7.59 ms | 0.25 |
| fft.fft2 1024x1024 | 3.15 ms | 12.7 ms | 0.25 |
| ndimage.percentile_filter 256x256 | 1.78 ms | 7.16 ms | 0.25 |
| fft.rfft2 1024x1024 | 2.55 ms | 10.1 ms | 0.25 |
| interpolate.interp1d linear eval 1e6 | 1.79 ms | 6.93 ms | 0.26 |
| signal.medfilt2d 256x256 | 2.94 ms | 11.2 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 741 us | 2.76 ms | 0.27 |
| ndimage.binary_dilation 512x512 | 658 us | 2.44 ms | 0.27 |
| ndimage.shift 256x256 | 2.61 ms | 9.65 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.13 ms | 11.2 ms | 0.28 |
| fft.fft2 256x256 | 157 us | 556 us | 0.28 |
| interpolate.CubicSpline construct 1e5 | 1.51 ms | 5.33 ms | 0.28 |
| special.roots_laguerre 500 | 3.31 ms | 11.5 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 167 us | 576 us | 0.29 |
| special.softmax 1e6 | 958 us | 3.29 ms | 0.29 |
| stats.median_abs_deviation 1e5 | 885 us | 3 ms | 0.30 |
| special.airy 1e5 | 16.7 ms | 56.5 ms | 0.30 |
| fft.fft2 512x512 | 650 us | 2.2 ms | 0.30 |
| signal.medfilt 1e5 | 710 us | 2.39 ms | 0.30 |
| fft.rfft2 256x256 | 131 us | 438 us | 0.30 |
| special.fresnel 1e5 | 2.53 ms | 8.48 ms | 0.30 |
| signal.sosfilt 1e5 | 430 us | 1.42 ms | 0.30 |
| signal.oaconvolve 1e6x1e3 | 8.75 ms | 28.6 ms | 0.31 |
| sparse.eigsh 2d 30x30 | 5.03 ms | 16.4 ms | 0.31 |
| special.betainc(2,3) 1e6 | 18.1 ms | 58.7 ms | 0.31 |
| ndimage.map_coordinates 128x128 2e4 | 869 us | 2.82 ms | 0.31 |
| ndimage.sum_labels 256x256 | 195 us | 624 us | 0.31 |
| linalg.solve_triangular 500 | 73.2 us | 231 us | 0.32 |
| ndimage.affine_transform 256x256 | 3.03 ms | 9.51 ms | 0.32 |
| special.betainc 1e5 | 1.87 ms | 5.74 ms | 0.32 |
| signal.remez 101 | 153 us | 469 us | 0.33 |
| special.betainc(2,3) 1e3 | 18.9 us | 57.4 us | 0.33 |
| interpolate.splrep 1000 | 66.4 us | 198 us | 0.34 |
| special.softmax 1e5 | 94.6 us | 281 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.2 us | 198 us | 0.34 |
| ndimage.rotate 128x128 | 892 us | 2.61 ms | 0.34 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.89 ms | 0.35 |
| spatial.Delaunay 2000 | 2.54 ms | 7.17 ms | 0.35 |
| fftpack.dct 1e5 | 452 us | 1.28 ms | 0.35 |
| fft.rfft2 512x512 | 565 us | 1.58 ms | 0.36 |
| fftpack.dst 1e5 | 467 us | 1.29 ms | 0.36 |
| fft.dct 1e5 | 455 us | 1.25 ms | 0.36 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 431 us | 0.36 |
| fft.dct type2 1e6 | 6.38 ms | 17.5 ms | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.32 ms | 0.37 |
| fft.dst type2 1e5 | 473 us | 1.27 ms | 0.37 |
| special.log_softmax 1e5 | 92.4 us | 243 us | 0.38 |
| signal.freqz 8192 | 149 us | 390 us | 0.38 |
| spatial.Voronoi 1000 | 2.36 ms | 6.16 ms | 0.38 |
| special.spence 1e5 | 994 us | 2.56 ms | 0.39 |
| stats.beta.cdf(2,3) 1e5 | 2.33 ms | 5.86 ms | 0.40 |
| fft.dct type2 1e3 | 4.78 us | 11.9 us | 0.40 |
| stats.trim_mean 1e5 | 612 us | 1.51 ms | 0.41 |
| spatial.pdist cityblock 1000x10 | 770 us | 1.88 ms | 0.41 |
| stats.f.cdf(4,6) 1e5 | 2.26 ms | 5.49 ms | 0.41 |
| sparse.svds 2d 30x30 | 7.38 ms | 17.4 ms | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 776 us | 1.83 ms | 0.42 |
| special.roots_laguerre 100 | 159 us | 367 us | 0.43 |
| stats.gaussian_kde 500x2 | 1.22 ms | 2.77 ms | 0.44 |
| linalg.solve_banded 1e3 | 18.4 us | 41.7 us | 0.44 |
| special.roots_hermite 100 | 135 us | 305 us | 0.44 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.8 ms | 28.3 ms | 0.45 |
| signal.sosfreqz 8192 | 604 us | 1.34 ms | 0.45 |
| signal.decimate 1e5 | 1.32 ms | 2.89 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.5 ms | 9.65 ms | 0.47 |
| stats.siegelslopes 1e3 | 6.35 ms | 13.4 ms | 0.47 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 2.76 ms | 0.48 |
| optimize.curve_fit exp 1000 | 171 us | 354 us | 0.48 |
| interpolate.CubicSpline eval 1e6 | 4.07 ms | 8.36 ms | 0.49 |
| spatial.cdist euclidean 500x400 | 285 us | 586 us | 0.49 |
| fft.fft 1e6 | 5.6 ms | 11.4 ms | 0.49 |
| optimize.linear_sum_assignment 100 | 34.8 us | 69.7 us | 0.50 |
| ndimage.median_filter 128x128 k3 | 220 us | 434 us | 0.51 |
| cluster.linkage complete 1000 | 3.07 ms | 6.04 ms | 0.51 |
| fftpack.shift 1e5 | 830 us | 1.63 ms | 0.51 |
| special.roots_legendre 100 | 173 us | 340 us | 0.51 |
| signal.spectrogram 1e5 | 502 us | 956 us | 0.52 |
| ndimage.median_filter 512x512 k3 | 3.57 ms | 6.74 ms | 0.53 |
| fftpack.irfft 1e5 | 420 us | 791 us | 0.53 |
| cluster.linkage average 1000 | 3.22 ms | 6.04 ms | 0.53 |
| special.erfcx 1e5 | 207 us | 381 us | 0.54 |
| cluster.linkage ward 1000 | 3.67 ms | 6.76 ms | 0.54 |
| fft.fft 10007 | 295 us | 535 us | 0.55 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.38 ms | 9.66 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 835 us | 1.5 ms | 0.56 |
| cluster.linkage ward 300 | 371 us | 665 us | 0.56 |
| ndimage.binary_fill_holes 256x256 | 544 us | 974 us | 0.56 |
| fft.irfft 1e5 | 444 us | 789 us | 0.56 |
| sparse.csgraph.floyd_warshall 300 | 8.13 ms | 14.2 ms | 0.57 |
| spatial.pdist euclidean 2000x3 | 2.81 ms | 4.87 ms | 0.58 |
| fftpack.cs_diff 1e5 | 819 us | 1.4 ms | 0.58 |
| cluster.cophenet 500 | 169 us | 286 us | 0.59 |
| spatial.pdist 500x3 | 186 us | 306 us | 0.61 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 4.34 ms | 0.61 |
| special.betaincinv(2,3) 1e5 | 35 ms | 57 ms | 0.61 |
| ndimage.gaussian_filter1d 512x512 | 1.06 ms | 1.71 ms | 0.62 |
| spatial.squareform 1000 | 256 us | 412 us | 0.62 |
| fftpack.tilbert 1e5 | 819 us | 1.32 ms | 0.62 |
| special.stdtr(5) 1e5 | 7.24 ms | 11.7 ms | 0.62 |
| stats.beta.ppf(2,3) 1e5 | 35.7 ms | 57 ms | 0.63 |
| fftpack.diff 1e5 | 824 us | 1.32 ms | 0.63 |
| interpolate.CubicSpline 2000 eval 1e5 | 533 us | 844 us | 0.63 |
| special.voigt_profile(1,0.5) 1e5 | 5.82 ms | 9.17 ms | 0.64 |
| signal.find_peaks 1e5 | 164 us | 256 us | 0.64 |
| special.gammaincinv(2.5) 1e5 | 26.4 ms | 40.6 ms | 0.65 |
| fftpack.hilbert 1e5 | 823 us | 1.26 ms | 0.65 |
| stats.gamma.ppf(2.5) 1e5 | 26.9 ms | 40.8 ms | 0.66 |
| special.dawsn 1e5 | 255 us | 385 us | 0.66 |
| spatial.KDTree build 1e4 | 1.34 ms | 1.96 ms | 0.68 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.54 ms | 0.69 |
| special.gammaincc(2.5) 1e5 | 5.54 ms | 8.06 ms | 0.69 |
| ndimage.morphological_gradient 256x256 | 865 us | 1.25 ms | 0.69 |
| cluster.linkage centroid 1000 | 4.27 ms | 6.15 ms | 0.69 |
| cluster.vq 1e5 | 1.95 ms | 2.81 ms | 0.69 |
| fft.fft 1e5 | 452 us | 651 us | 0.69 |
| ndimage.spline_filter 256x256 | 694 us | 998 us | 0.70 |
| special.gammainc(2.5) 1e5 | 5.67 ms | 8.09 ms | 0.70 |
| fftpack.fft 1e5 | 448 us | 638 us | 0.70 |
| integrate.trapezoid 1e6 | 523 us | 743 us | 0.70 |
| special.gammainc(2.5) 1e6 | 56.8 ms | 80.7 ms | 0.70 |
| ndimage.maximum_filter 512x512 | 2.15 ms | 3.04 ms | 0.71 |
| stats.t.cdf(5) 1e5 | 9.56 ms | 13.4 ms | 0.71 |
| signal.upfirdn 1e4 | 51.3 us | 71.7 us | 0.72 |
| special.erfinv 1e5 | 593 us | 828 us | 0.72 |
| stats.gamma.cdf(2.5) 1e5 | 6.06 ms | 8.34 ms | 0.73 |
| stats.lognorm.cdf(0.5) 1e5 | 1.21 ms | 1.66 ms | 0.73 |
| ndimage.white_tophat 256x256 | 919 us | 1.25 ms | 0.74 |
| optimize.nnls 200x100 | 13.9 us | 18.8 us | 0.74 |
| stats.gmean 1e5 | 142 us | 189 us | 0.75 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 3.01 ms | 0.76 |
| signal.lfilter 1e6 | 3.69 ms | 4.87 ms | 0.76 |
| ndimage.grey_opening 256x256 | 926 us | 1.22 ms | 0.76 |
| signal.lfilter 1e5 | 370 us | 488 us | 0.76 |
| ndimage.correlate1d 512x512 | 590 us | 765 us | 0.77 |
| stats.chi2.ppf(4) 1e5 | 20.7 ms | 26.8 ms | 0.77 |
| integrate.simpson 1e6 | 420 us | 540 us | 0.78 |
| signal.filtfilt 1e5 | 790 us | 1.02 ms | 0.78 |
| special.erfc 1e5 | 670 us | 852 us | 0.79 |
| signal.fftconvolve 1e5x1e3 | 1.49 ms | 1.89 ms | 0.79 |
| ndimage.grey_erosion 256x256 | 466 us | 587 us | 0.79 |
| special.expit 1e5 | 320 us | 387 us | 0.83 |
| integrate.cumulative_trapezoid 1e6 | 2.86 ms | 3.45 ms | 0.83 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.77 ms | 0.83 |
| linalg.sqrtm 100 | 2.02 ms | 2.41 ms | 0.84 |
| fftpack.rfft 1e6 | 4.85 ms | 5.76 ms | 0.84 |
| special.logit 1e5 | 349 us | 413 us | 0.84 |
| stats.levene 1e4 | 326 us | 386 us | 0.84 |
| special.roots_jacobi 200 | 842 us | 996 us | 0.85 |
| signal.resample_poly 1e4 | 128 us | 150 us | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.8 ms | 40.9 ms | 0.85 |
| sparse.csr matvec 1e4 | 16.7 us | 19.5 us | 0.86 |
| fftpack.rfft 1e5 | 407 us | 474 us | 0.86 |
| special.yv(1.5) 1e5 | 9.67 ms | 11.2 ms | 0.86 |
| signal.resample 1e5 | 691 us | 794 us | 0.87 |
| special.erf 1e5 | 740 us | 846 us | 0.88 |
| special.ndtr 1e5 | 766 us | 875 us | 0.88 |
| special.erf 1e6 | 7.41 ms | 8.46 ms | 0.88 |
| spatial.procrustes 1000x3 | 58.8 us | 66.8 us | 0.88 |
| special.kv(2.5) 1e5 | 6.97 ms | 7.9 ms | 0.88 |
| ndimage.gaussian_filter 128x128 | 149 us | 166 us | 0.90 |
| signal.hilbert 1e5 | 1.24 ms | 1.39 ms | 0.90 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.46 ms | 0.90 |
| cluster.kmeans 1e4 | 2.42 ms | 2.68 ms | 0.90 |
| special.ndtri 1e5 | 579 us | 638 us | 0.91 |
| special.logsumexp 1e5 | 212 us | 231 us | 0.92 |
| special.erf 1e3 | 8.04 us | 8.71 us | 0.92 |
| ndimage.gaussian_filter 512x512 | 3.25 ms | 3.48 ms | 0.93 |
| linalg.norm 500 | 120 us | 127 us | 0.94 |
| integrate.trapezoid 1e5 | 60.8 us | 64.5 us | 0.94 |
| fft.fft 1e3 | 4.35 us | 4.59 us | 0.95 |
| special.erfcinv 1e5 | 769 us | 811 us | 0.95 |
| linalg.pinv 200 | 10.3 ms | 10.7 ms | 0.96 |
| stats.ecdf 1e5 | 1.49 ms | 1.54 ms | 0.97 |
| special.iv(2.5) 1e5 | 7.78 ms | 7.96 ms | 0.98 |
| special.erfi 1e5 | 588 us | 587 us | 1.00 |
| special.expn(2) 1e5 | 11.4 ms | 11.3 ms | 1.00 |
| special.k1 1e5 | 2.16 ms | 2.14 ms | 1.01 |
| special.k0 1e5 | 2.13 ms | 2.12 ms | 1.01 |
| sparse.gmres 2d 100x100 | 106 ms | 104 ms | 1.01 |
| signal.detrend 1e5 | 1.11 ms | 1.09 ms | 1.02 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 1.26 ms | 1.03 |
| special.i0e 1e5 | 1.96 ms | 1.91 ms | 1.03 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.34 ms | 1.29 ms | 1.04 |
| special.i1 1e5 | 2.24 ms | 2.16 ms | 1.04 |
| linalg.svd 50 | 253 us | 243 us | 1.04 |
| integrate.cumulative_trapezoid 1e5 | 278 us | 264 us | 1.05 |
| fft.rfft 1e5 | 433 us | 411 us | 1.05 |
| fft.rfft 1e6 | 5.25 ms | 4.95 ms | 1.06 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.4 ms | 1.08 |
| ndimage.gaussian_filter 1024x1024 | 14.4 ms | 13.3 ms | 1.08 |
| special.i0 1e5 | 2.34 ms | 2.13 ms | 1.10 |
| sparse.bicgstab 2d 100x100 | 10.7 ms | 9.68 ms | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 445 us | 401 us | 1.11 |
| linalg.solve_sylvester 100 | 4.56 ms | 4.11 ms | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.12 ms | 2.79 ms | 1.12 |
| special.log_ndtr 1e5 | 1.24 ms | 1.1 ms | 1.12 |
| special.j1 1e5 | 870 us | 775 us | 1.12 |
| linalg.polar 200 | 11.5 ms | 10.2 ms | 1.13 |
| fft.ifft 1e5 | 772 us | 682 us | 1.13 |
| sparse.minres 2d 100x100 | 6.99 ms | 6.15 ms | 1.14 |
| special.sici 1e5 | 1.17 ms | 1.02 ms | 1.15 |
| interpolate.pchip construct 1e5 | 892 us | 776 us | 1.15 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.1 ms | 28.8 ms | 1.15 |
| linalg.sqrtm 200 | 17 ms | 14.7 ms | 1.16 |
| special.j0 1e5 | 893 us | 769 us | 1.16 |
| linalg.eigh 200 | 9.27 ms | 7.84 ms | 1.18 |
| signal.lfilter 1e3 | 5.9 us | 4.93 us | 1.20 |
| sparse.cg 2d 100x100 | 7.41 ms | 6.17 ms | 1.20 |
| special.gamma 1e5 | 489 us | 406 us | 1.21 |
| linalg.solve_continuous_lyapunov 100 | 3 ms | 2.49 ms | 1.21 |
| linalg.cholesky 200 | 333 us | 276 us | 1.21 |
| linalg.eig 50 | 239 us | 196 us | 1.22 |
| special.gammaln 1e5 | 685 us | 561 us | 1.22 |
| special.gammaln 1e6 | 6.88 ms | 5.59 ms | 1.23 |
| special.loggamma 1e5 | 703 us | 570 us | 1.23 |
| linalg.eigvalsh 200 | 1.51 ms | 1.22 ms | 1.24 |
| interpolate.akima construct 1e5 | 1.03 ms | 827 us | 1.25 |
| special.y1 1e5 | 1.19 ms | 951 us | 1.25 |
| special.ellipe 1e5 | 735 us | 587 us | 1.25 |
| stats.norm.sf 1e5 | 1.11 ms | 882 us | 1.25 |
| stats.t.pdf(5) 1e5 | 2.46 ms | 1.93 ms | 1.27 |
| special.y0 1e5 | 1.16 ms | 911 us | 1.28 |
| spatial.KDTree query 300 of 3000 | 292 us | 226 us | 1.29 |
| linalg.norm 200 | 20.1 us | 15.4 us | 1.30 |
| stats.yeojohnson 1e4 | 2.33 ms | 1.78 ms | 1.31 |
| linalg.eigvals 200 | 7.07 ms | 5.38 ms | 1.32 |
| sparse.coo tocsr 8e4 | 283 us | 213 us | 1.33 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 415 ms | 312 ms | 1.33 |
| fft.rfft 1e3 | 4.35 us | 3.26 us | 1.34 |
| stats.norm.cdf 1e5 | 1.1 ms | 825 us | 1.34 |
| special.gammaln 1e3 | 7.58 us | 5.65 us | 1.34 |
| linalg.inv 50 | 41.5 us | 30.7 us | 1.35 |
| special.gamma 1e3 | 5.59 us | 4.13 us | 1.35 |
| linalg.eigh 500 | 87 ms | 63.8 ms | 1.36 |
| special.psi 1e5 | 676 us | 490 us | 1.38 |
| linalg.eigvalsh 500 | 18.4 ms | 13.2 ms | 1.39 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 16.1 ms | 1.39 |
| linalg.cholesky 500 | 4.57 ms | 3.24 ms | 1.41 |
| spatial.KDTree query 1e4 of 1e4 | 8.15 ms | 5.77 ms | 1.41 |
| linalg.solve_toeplitz 1000 | 899 us | 634 us | 1.42 |
| cluster.whiten 1e5 | 2.27 ms | 1.58 ms | 1.43 |
| special.jn_zeros 200 | 1.63 ms | 1.14 ms | 1.44 |
| stats.wasserstein_distance 1e5 | 17.6 ms | 12.2 ms | 1.44 |
| signal.fftconvolve 1e3x1e2 | 26.4 us | 18.2 us | 1.45 |
| linalg.solve_discrete_lyapunov 100 | 4.54 ms | 3.13 ms | 1.45 |
| stats.energy_distance 1e5 | 17.8 ms | 12.3 ms | 1.45 |
| sparse.kron 100 | 208 us | 143 us | 1.45 |
| stats.norm.ppf 1e5 | 1.07 ms | 730 us | 1.47 |
| special.ellipk 1e5 | 687 us | 465 us | 1.48 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 8.14 ms | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.95 ms | 3.96 ms | 1.50 |
| interpolate.griddata linear 2000 eval 1e4 | 12.2 ms | 8.05 ms | 1.51 |
| ndimage.distance_transform_edt 128x128 | 295 us | 191 us | 1.54 |
| stats.kruskal 1e4 | 1.63 ms | 1.05 ms | 1.55 |
| stats.sigmaclip 1e5 | 119 us | 76.4 us | 1.55 |
| special.exp1 1e5 | 16.6 ms | 10.7 ms | 1.56 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 1.09 ms | 1.56 |
| linalg.logm 100 | 10.4 ms | 6.65 ms | 1.56 |
| sparse.spsolve 2d 60x60 | 3.41 ms | 2.18 ms | 1.57 |
| linalg.eig 200 | 15.2 ms | 9.71 ms | 1.57 |
| stats.tukey_hsd 1e3 | 25.2 ms | 16 ms | 1.57 |
| linalg.svdvals 200 | 3.83 ms | 2.42 ms | 1.58 |
| stats.norm.cdf 1e6 | 14 ms | 8.81 ms | 1.58 |
| stats.mannwhitneyu 1e5 | 12.5 ms | 7.59 ms | 1.65 |
| special.expi 1e5 | 8.28 ms | 4.94 ms | 1.67 |
| stats.norm.pdf 1e5 | 525 us | 311 us | 1.69 |
| cluster.optimal_leaf_ordering 200 | 5.67 ms | 3.28 ms | 1.73 |
| linalg.svd 200 | 8 ms | 4.62 ms | 1.73 |
| linalg.null_space 200 | 8.03 ms | 4.61 ms | 1.74 |
| integrate.simpson 1e5 | 80.1 us | 45.9 us | 1.75 |
| linalg.schur 200 | 13.2 ms | 7.56 ms | 1.75 |
| integrate.romb 65537 | 66.4 us | 37.3 us | 1.78 |
| sparse.csgraph.dijkstra all 1000 | 81.7 ms | 45.6 ms | 1.79 |
| stats.laplace.pdf 1e5 | 493 us | 272 us | 1.81 |
| linalg.lstsq 400x200 | 7.79 ms | 4.28 ms | 1.82 |
| linalg.solve pos 200 | 481 us | 264 us | 1.82 |
| stats.expon.ppf 1e5 | 756 us | 410 us | 1.84 |
| stats.pearsonr 1e5 | 358 us | 191 us | 1.87 |
| optimize.least_squares exp 1000 | 489 us | 259 us | 1.89 |
| sparse.csgraph.johnson 300 | 7.37 ms | 3.84 ms | 1.92 |
| linalg.hessenberg 200 | 4.53 ms | 2.35 ms | 1.93 |
| special.beta(2.5) 1e5 | 2.48 ms | 1.28 ms | 1.94 |
| linalg.expm 50 | 369 us | 189 us | 1.95 |
| linalg.solve 50 | 30.4 us | 15.3 us | 1.98 |
| optimize.root hybr 50 | 575 us | 283 us | 2.03 |
| linalg.svd 500 | 108 ms | 52.5 ms | 2.06 |
| stats.theilslopes 1e3 | 33.1 ms | 16 ms | 2.07 |
| special.logsumexp 1e6 | 4.81 ms | 2.32 ms | 2.07 |
| linalg.qr 200 | 2.94 ms | 1.41 ms | 2.09 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.73 ms | 1.3 ms | 2.10 |
| linalg.solve pos 500 | 6.75 ms | 3.18 ms | 2.12 |
| linalg.svdvals 500 | 48.6 ms | 22.8 ms | 2.14 |
| stats.logistic.cdf 1e5 | 727 us | 333 us | 2.18 |
| stats.linregress 1e5 | 338 us | 153 us | 2.22 |
| ndimage.uniform_filter 512x512 | 2.31 ms | 1.02 ms | 2.26 |
| linalg.sinm 100 | 11.3 ms | 5 ms | 2.26 |
| linalg.det 200 | 673 us | 291 us | 2.31 |
| signal.convolve2d 128x128 | 472 us | 203 us | 2.32 |
| ndimage.prewitt 512x512 | 1.9 ms | 813 us | 2.34 |
| stats.rankdata 1e5 | 5.26 ms | 2.23 ms | 2.36 |
| linalg.lu_factor 200 | 687 us | 288 us | 2.38 |
| stats.binned_statistic 1e5 | 966 us | 403 us | 2.40 |
| signal.convolve2d 512x512 | 7.29 ms | 3.03 ms | 2.40 |
| stats.ks_2samp 1e5 | 20.7 ms | 8.53 ms | 2.43 |
| stats.ranksums 1e5 | 11.9 ms | 4.88 ms | 2.44 |
| linalg.expm 500 | 422 ms | 173 ms | 2.45 |
| linalg.qr 500 | 45.1 ms | 18.3 ms | 2.46 |
| ndimage.uniform_filter 1024x1024 | 10.7 ms | 4.25 ms | 2.51 |
| spatial.ConvexHull 1e5 | 7.24 ms | 2.85 ms | 2.54 |
| stats.zscore 1e6 | 1.52 ms | 590 us | 2.57 |
| sparse.cg tridiagonal 2000 | 235 us | 91.1 us | 2.58 |
| signal.firwin 1001 | 60 us | 23 us | 2.60 |
| sparse.spsolve tridiagonal 2000 | 246 us | 92.3 us | 2.66 |
| special.jv 1e5 | 32.2 ms | 12.1 ms | 2.66 |
| stats.spearmanr 1e5 | 12.2 ms | 4.57 ms | 2.67 |
| special.jv(2.5) 1e3 | 324 us | 119 us | 2.73 |
| spatial.Delaunay 200 | 238 us | 87.1 us | 2.73 |
| linalg.expm 200 | 27.7 ms | 9.97 ms | 2.78 |
| stats.norm.cdf 1e3 | 24.7 us | 8.85 us | 2.79 |
| ndimage.laplace 512x512 | 2.63 ms | 941 us | 2.79 |
| interpolate.splev 1e5 | 2.58 ms | 922 us | 2.80 |
| stats.shapiro 4000 | 146 us | 52.2 us | 2.80 |
| linalg.solve 200 | 820 us | 291 us | 2.82 |
| interpolate.BSpline eval 1e5 | 2.61 ms | 912 us | 2.87 |
| stats.ks_1samp 1e5 | 5.3 ms | 1.84 ms | 2.88 |
| stats.mood 1e4 | 1.02 ms | 340 us | 3.00 |
| linalg.det 500 | 9.01 ms | 3 ms | 3.01 |
| ndimage.sobel 512x512 | 2.42 ms | 802 us | 3.02 |
| stats.hmean 1e5 | 160 us | 52.6 us | 3.05 |
| linalg.lu_factor 500 | 9.07 ms | 2.97 ms | 3.06 |
| linalg.inv 200 | 2.06 ms | 665 us | 3.09 |
| interpolate.BarycentricInterpolator 200 | 6.41 ms | 2.03 ms | 3.15 |
| signal.convolve 1e4x1e2 | 259 us | 81.4 us | 3.18 |
| linalg.solve 500 | 9.61 ms | 3.03 ms | 3.18 |
| sparse.spsolve 2d 30x30 | 719 us | 226 us | 3.18 |
| sparse.splu 2d 30x30 | 722 us | 227 us | 3.19 |
| signal.correlate 1e4x1e2 | 263 us | 81.2 us | 3.24 |
| signal.welch 1e6 | 23.5 ms | 7.17 ms | 3.28 |
| linalg.inv 500 | 27.6 ms | 8.37 ms | 3.30 |
| stats.zscore 1e5 | 197 us | 59.2 us | 3.34 |
| spatial.ConvexHull 1e4 | 755 us | 184 us | 4.10 |
| signal.coherence 1e5 | 23.5 ms | 5.44 ms | 4.31 |
| stats.boxcox 1e4 | 5.72 ms | 1.3 ms | 4.39 |
| stats.sem 1e5 | 135 us | 30.5 us | 4.42 |
| stats.variation 1e5 | 182 us | 40.5 us | 4.49 |
| differentiate.hessian 4 | 7.43 ms | 1.63 ms | 4.56 |
| stats.ttest_rel 1e5 | 268 us | 57.6 us | 4.66 |
| spatial.distance_matrix 500x400 | 3.16 ms | 644 us | 4.90 |
| stats.ttest_ind welch 1e5 | 431 us | 82.3 us | 5.23 |
| stats.ttest_ind 1e5 | 438 us | 82 us | 5.34 |
| interpolate.make_smoothing_spline 300 | 1.47 ms | 245 us | 5.99 |
| stats.f_oneway 1e4 | 197 us | 32.8 us | 6.00 |
| stats.ttest_1samp 1e5 | 262 us | 40.7 us | 6.43 |
| signal.csd 1e5 | 11.9 ms | 1.82 ms | 6.51 |
| stats.norm.logpdf 1e5 | 523 us | 76.8 us | 6.80 |
| signal.welch 2e4 | 1.24 ms | 179 us | 6.93 |
| stats.shapiro 1e3 | 89.1 us | 12.1 us | 7.39 |
| optimize.direct rosen 2 | 3.97 ms | 472 us | 8.41 |
| signal.periodogram 1e5 | 5.05 ms | 547 us | 9.23 |
| integrate.odeint 200 | 2.6 ms | 242 us | 10.75 |
| stats.wilcoxon 1e3 | 209 us | 18.8 us | 11.11 |
| differentiate.jacobian 5 | 482 us | 42.7 us | 11.29 |
| signal.firwin 101 | 30.3 us | 2.35 us | 12.90 |
| stats.skew 1e6 | 36.3 ms | 2.32 ms | 15.61 |
| optimize.root hybr 10 | 158 us | 9.04 us | 17.50 |
| integrate.quad sin | 247 us | 11.3 us | 21.87 |
| integrate.quad oscillatory | 346 us | 15.3 us | 22.65 |
| stats.describe 1e5 | 7.44 ms | 280 us | 26.53 |
| stats.bartlett 1e4 | 220 us | 8.28 us | 26.56 |
| optimize.BFGS rosen_der 10 | 1.49 ms | 52.9 us | 28.14 |
| integrate.dblquad exp | 141 us | 4.8 us | 29.29 |
| stats.skew 1e5 | 3.65 ms | 112 us | 32.52 |
| stats.normaltest 1e5 | 7.25 ms | 215 us | 33.65 |
| stats.kurtosis 1e5 | 3.66 ms | 107 us | 34.11 |
| integrate.tanhsinh exp | 499 us | 13.5 us | 36.90 |
| cluster.leaves_list 500 | 62 us | 1.55 us | 39.96 |
| stats.jarque_bera 1e5 | 7.2 ms | 128 us | 56.31 |
| integrate.solve_ivp Radau vdp | 43.8 ms | 665 us | 65.79 |
| optimize.brenth | 5.65 us | 83 ns | 68.06 |
| optimize.linprog 100x200 | 5.72 ms | 83 us | 68.98 |
| optimize.brentq | 5.77 us | 83 ns | 69.54 |
| optimize.bisect | 26.8 us | 373 ns | 71.90 |
| integrate.solve_ivp DOP853 | 23.2 ms | 299 us | 77.67 |
| optimize.ridder | 8.14 us | 97 ns | 83.95 |
| signal.bessel sos order 8 | 724 us | 8.35 us | 86.73 |
| integrate.solve_ivp RK45 | 24 ms | 274 us | 87.62 |
| integrate.solve_ivp RK23 | 52.8 ms | 597 us | 88.46 |
| optimize.BFGS rosen 10 | 5.77 ms | 61.4 us | 93.91 |
| special.struve(1.5) 1e5 | 392 ms | 3.74 ms | 104.73 |
| optimize.Nelder-Mead rosen 5 | 2.4 ms | 20.1 us | 119.43 |
| integrate.solve_ivp BDF vdp | 33.4 ms | 277 us | 120.73 |
| optimize.fminbound | 31.7 us | 245 ns | 129.36 |
| optimize.linprog 30x50 | 1.06 ms | 7.56 us | 140.63 |
| optimize.minimize_scalar brent | 22.8 us | 152 ns | 149.68 |
| signal.ellip sos order 8 | 284 us | 1.86 us | 152.99 |
| integrate.quad_vec 3 | 227 us | 1.41 us | 160.47 |
| signal.butter bandpass sos order 4 | 250 us | 1.49 us | 167.56 |
| optimize.L-BFGS-B rosen 10 | 3.7 ms | 19.1 us | 194.03 |
| signal.cheby1 sos order 8 | 238 us | 1.11 us | 215.02 |
| differentiate.derivative sin 1 | 295 us | 1.32 us | 223.12 |
| signal.cheby2 sos order 8 | 258 us | 1.15 us | 224.58 |
| signal.butter sos order 8 | 231 us | 1.02 us | 226.29 |
| signal.butter ba order 8 | 72 us | 285 ns | 252.56 |
| optimize.CG rosen 10 | 39 ms | 97.6 us | 399.04 |
| optimize.Powell rosen 5 | 7.93 ms | 17.5 us | 452.82 |
| optimize.newton | 26.5 us | 55 ns | 482.18 |
