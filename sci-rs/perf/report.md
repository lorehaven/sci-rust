447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.38**; sci-rs is faster in 238 cases, slower in 209.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| cluster.fcluster maxclust 500 | 56.8 us | 1.79 ms | 0.03 |
| integrate.fixed_quad 100 | 9.04 us | 217 us | 0.04 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 20.5 ms | 0.05 |
| sparse.csr tocsc 1e4 | 56.5 us | 808 us | 0.07 |
| stats.kendalltau 2000 | 153 us | 2.02 ms | 0.08 |
| sparse.csr transpose 1e4 | 62.1 us | 808 us | 0.08 |
| sparse.csgraph.connected_components 1e4 | 26.9 us | 336 us | 0.08 |
| spatial.pdist correlation 1000x10 | 818 us | 10.2 ms | 0.08 |
| stats.t.ppf(5) 1e5 | 16.6 ms | 179 ms | 0.09 |
| fft.dctn 512x512 | 738 us | 6.67 ms | 0.11 |
| special.roots_hermite 500 | 1.11 ms | 9.95 ms | 0.11 |
| sparse.csgraph.breadth_first_order 1e4 | 30.8 us | 254 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 407 us | 3.17 ms | 0.13 |
| ndimage.correlate 256x256 | 444 us | 3.44 ms | 0.13 |
| ndimage.convolve 256x256 | 445 us | 3.44 ms | 0.13 |
| sparse.diags 1e5 | 413 us | 2.92 ms | 0.14 |
| stats.iqr 1e5 | 444 us | 2.98 ms | 0.15 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 1.3 ms | 0.15 |
| fft.dct type1 1e5 | 2.24 ms | 14.5 ms | 0.15 |
| fft.dct type4 1e5 | 443 us | 2.87 ms | 0.15 |
| optimize.lsq_linear 200x100 | 969 us | 6.16 ms | 0.16 |
| spatial.KDTree count_neighbors 2000 | 749 us | 4.46 ms | 0.17 |
| sparse.csr matmul 1e4 | 407 us | 2.35 ms | 0.17 |
| optimize.linear_sum_assignment 500 | 685 us | 3.88 ms | 0.18 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 11.9 ms | 0.19 |
| fft.fftn 64x64x64 | 786 us | 4.06 ms | 0.19 |
| signal.wiener 1e4 | 65 us | 335 us | 0.19 |
| ndimage.label 512x512 | 631 us | 3.2 ms | 0.20 |
| signal.savgol_filter 1e5 | 480 us | 2.39 ms | 0.20 |
| ndimage.binary_opening 512x512 | 1.78 ms | 8.75 ms | 0.20 |
| spatial.pdist cosine 1000x10 | 809 us | 3.91 ms | 0.21 |
| fft.fht 1e4 | 534 us | 2.53 ms | 0.21 |
| fft.dct type3 1e5 | 455 us | 2.15 ms | 0.21 |
| fft.idct type2 1e5 | 468 us | 2.18 ms | 0.22 |
| linalg.solve_banded 1e5 | 975 us | 4.5 ms | 0.22 |
| cluster.linkage single 1000 | 1.09 ms | 4.99 ms | 0.22 |
| ndimage.zoom 128x128 x2 | 2.19 ms | 8.83 ms | 0.25 |
| fft.fft2 1024x1024 | 3.17 ms | 12.8 ms | 0.25 |
| signal.medfilt2d 256x256 | 2.87 ms | 11.6 ms | 0.25 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 7.08 ms | 0.25 |
| ndimage.rank_filter 256x256 | 1.87 ms | 7.44 ms | 0.25 |
| ndimage.median_filter 256x256 k5 | 1.89 ms | 7.4 ms | 0.25 |
| interpolate.CubicSpline construct 1e5 | 1.51 ms | 5.83 ms | 0.26 |
| ndimage.binary_erosion 512x512 | 729 us | 2.8 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 652 us | 2.44 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.02 ms | 11.2 ms | 0.27 |
| linalg.solve_triangular 500 | 71.8 us | 263 us | 0.27 |
| fft.rfft2 1024x1024 | 2.5 ms | 9.05 ms | 0.28 |
| ndimage.shift 256x256 | 2.65 ms | 9.57 ms | 0.28 |
| fft.fft2 256x256 | 157 us | 562 us | 0.28 |
| optimize.isotonic_regression 1e5 | 167 us | 583 us | 0.29 |
| fft.rfft2 256x256 | 128 us | 445 us | 0.29 |
| interpolate.interp1d linear eval 1e6 | 1.93 ms | 6.62 ms | 0.29 |
| fft.fft2 512x512 | 650 us | 2.22 ms | 0.29 |
| stats.median_abs_deviation 1e5 | 883 us | 3 ms | 0.29 |
| signal.medfilt 1e5 | 711 us | 2.4 ms | 0.30 |
| signal.sosfilt 1e5 | 429 us | 1.42 ms | 0.30 |
| sparse.eigsh 2d 30x30 | 4.95 ms | 16.4 ms | 0.30 |
| ndimage.sum_labels 256x256 | 193 us | 626 us | 0.31 |
| special.betainc(2,3) 1e6 | 18.1 ms | 58.7 ms | 0.31 |
| signal.oaconvolve 1e6x1e3 | 8.69 ms | 28 ms | 0.31 |
| special.betainc 1e5 | 1.87 ms | 5.78 ms | 0.32 |
| interpolate.splrep 1000 | 66.3 us | 204 us | 0.32 |
| signal.remez 101 | 151 us | 465 us | 0.33 |
| ndimage.map_coordinates 128x128 2e4 | 919 us | 2.82 ms | 0.33 |
| special.betainc(2,3) 1e3 | 19 us | 57.5 us | 0.33 |
| interpolate.make_interp_spline 1000 | 66.6 us | 199 us | 0.33 |
| ndimage.affine_transform 256x256 | 3.18 ms | 9.48 ms | 0.34 |
| ndimage.rotate 128x128 | 882 us | 2.6 ms | 0.34 |
| fft.dct type2 1e6 | 6.08 ms | 17.7 ms | 0.34 |
| spatial.Delaunay 2000 | 2.49 ms | 7.23 ms | 0.34 |
| fftpack.dct 1e5 | 452 us | 1.28 ms | 0.35 |
| fft.rfft2 512x512 | 562 us | 1.59 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 2.88 ms | 0.35 |
| fft.dct 1e5 | 455 us | 1.25 ms | 0.36 |
| fftpack.dst 1e5 | 464 us | 1.27 ms | 0.36 |
| fft.dst type2 1e5 | 465 us | 1.27 ms | 0.37 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.28 ms | 0.37 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 2.85 ms | 0.37 |
| sparse.reverse_cuthill_mckee 1e4 | 156 us | 417 us | 0.38 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 5.86 ms | 0.38 |
| signal.freqz 8192 | 148 us | 390 us | 0.38 |
| spatial.Voronoi 1000 | 2.32 ms | 5.86 ms | 0.39 |
| spatial.pdist cityblock 1000x10 | 770 us | 1.94 ms | 0.40 |
| fft.dct type2 1e3 | 4.77 us | 12 us | 0.40 |
| special.softmax 1e6 | 930 us | 2.31 ms | 0.40 |
| stats.trim_mean 1e5 | 615 us | 1.5 ms | 0.41 |
| stats.f.cdf(4,6) 1e5 | 2.26 ms | 5.49 ms | 0.41 |
| linalg.solve_banded 1e3 | 18.3 us | 44 us | 0.42 |
| spatial.pdist sqeuclidean 1000x10 | 777 us | 1.85 ms | 0.42 |
| stats.gaussian_kde 500x2 | 1.21 ms | 2.82 ms | 0.43 |
| sparse.svds 2d 30x30 | 7.62 ms | 17.6 ms | 0.43 |
| stats.siegelslopes 1e3 | 5.88 ms | 13.5 ms | 0.43 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.8 ms | 29.2 ms | 0.44 |
| spatial.cdist euclidean 500x400 | 285 us | 641 us | 0.44 |
| signal.sosfreqz 8192 | 598 us | 1.34 ms | 0.45 |
| signal.decimate 1e5 | 1.3 ms | 2.89 ms | 0.45 |
| fft.fft 1e6 | 5.52 ms | 12.2 ms | 0.45 |
| stats.gaussian_kde 1000 | 4.51 ms | 9.56 ms | 0.47 |
| optimize.curve_fit exp 1000 | 171 us | 356 us | 0.48 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 2.74 ms | 0.48 |
| optimize.linear_sum_assignment 100 | 35 us | 70.1 us | 0.50 |
| ndimage.median_filter 128x128 k3 | 218 us | 428 us | 0.51 |
| cluster.linkage complete 1000 | 3.11 ms | 5.92 ms | 0.53 |
| ndimage.median_filter 512x512 k3 | 3.52 ms | 6.7 ms | 0.53 |
| fftpack.shift 1e5 | 829 us | 1.55 ms | 0.53 |
| special.gammaincc(2.5) 1e5 | 5.53 ms | 10.3 ms | 0.53 |
| fftpack.irfft 1e5 | 420 us | 784 us | 0.54 |
| interpolate.CubicSpline eval 1e6 | 4.18 ms | 7.77 ms | 0.54 |
| special.erfcx 1e5 | 205 us | 381 us | 0.54 |
| cluster.linkage average 1000 | 3.13 ms | 5.78 ms | 0.54 |
| signal.spectrogram 1e5 | 525 us | 962 us | 0.55 |
| cluster.linkage ward 1000 | 3.56 ms | 6.44 ms | 0.55 |
| fft.fft 10007 | 291 us | 526 us | 0.55 |
| spatial.pdist euclidean 2000x3 | 2.8 ms | 5.06 ms | 0.55 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.33 ms | 9.61 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 840 us | 1.5 ms | 0.56 |
| fft.irfft 1e5 | 441 us | 783 us | 0.56 |
| ndimage.binary_fill_holes 256x256 | 541 us | 944 us | 0.57 |
| sparse.csgraph.floyd_warshall 300 | 8.27 ms | 14.1 ms | 0.59 |
| spatial.pdist 500x3 | 185 us | 311 us | 0.60 |
| cluster.linkage ward 300 | 377 us | 633 us | 0.60 |
| spatial.squareform 1000 | 254 us | 420 us | 0.61 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.65 ms | 4.33 ms | 0.61 |
| special.betaincinv(2,3) 1e5 | 35 ms | 57.1 ms | 0.61 |
| special.roots_laguerre 500 | 3.32 ms | 5.35 ms | 0.62 |
| fftpack.cs_diff 1e5 | 820 us | 1.32 ms | 0.62 |
| cluster.cophenet 500 | 169 us | 272 us | 0.62 |
| special.roots_legendre 1000 | 13.6 ms | 21.8 ms | 0.62 |
| stats.beta.ppf(2,3) 1e5 | 35.6 ms | 56.9 ms | 0.63 |
| special.stdtr(5) 1e5 | 7.24 ms | 11.5 ms | 0.63 |
| special.voigt_profile(1,0.5) 1e5 | 5.83 ms | 9.08 ms | 0.64 |
| interpolate.CubicSpline 2000 eval 1e5 | 523 us | 813 us | 0.64 |
| ndimage.maximum_filter 512x512 | 2.14 ms | 3.3 ms | 0.65 |
| special.gammaincinv(2.5) 1e5 | 26.4 ms | 40.4 ms | 0.65 |
| stats.gamma.ppf(2.5) 1e5 | 26.8 ms | 40.7 ms | 0.66 |
| fftpack.diff 1e5 | 821 us | 1.24 ms | 0.66 |
| fftpack.tilbert 1e5 | 817 us | 1.24 ms | 0.66 |
| signal.find_peaks 1e5 | 161 us | 244 us | 0.66 |
| special.dawsn 1e5 | 255 us | 382 us | 0.67 |
| ndimage.grey_erosion 256x256 | 452 us | 676 us | 0.67 |
| fftpack.fft 1e5 | 446 us | 663 us | 0.67 |
| fft.fft 1e5 | 455 us | 667 us | 0.68 |
| ndimage.white_tophat 256x256 | 915 us | 1.34 ms | 0.68 |
| ndimage.grey_opening 256x256 | 914 us | 1.32 ms | 0.69 |
| fftpack.hilbert 1e5 | 818 us | 1.18 ms | 0.70 |
| linalg.norm 500 | 119 us | 171 us | 0.70 |
| ndimage.spline_filter 256x256 | 693 us | 994 us | 0.70 |
| special.gammainc(2.5) 1e5 | 5.67 ms | 8.12 ms | 0.70 |
| spatial.KDTree build 1e4 | 1.36 ms | 1.95 ms | 0.70 |
| special.gammainc(2.5) 1e6 | 56.8 ms | 80.9 ms | 0.70 |
| cluster.vq 1e5 | 1.98 ms | 2.81 ms | 0.71 |
| special.log_softmax 1e5 | 95.7 us | 135 us | 0.71 |
| special.erfinv 1e5 | 589 us | 832 us | 0.71 |
| ndimage.morphological_gradient 256x256 | 878 us | 1.24 ms | 0.71 |
| differentiate.derivative sin 1e3 | 1.07 ms | 1.5 ms | 0.71 |
| signal.upfirdn 1e4 | 51.1 us | 71.7 us | 0.71 |
| stats.t.cdf(5) 1e5 | 9.56 ms | 13.4 ms | 0.71 |
| cluster.linkage centroid 1000 | 4.23 ms | 5.91 ms | 0.72 |
| special.softmax 1e5 | 99.6 us | 139 us | 0.72 |
| stats.gamma.cdf(2.5) 1e5 | 6.05 ms | 8.35 ms | 0.72 |
| optimize.nnls 200x100 | 13.8 us | 18.9 us | 0.73 |
| integrate.trapezoid 1e6 | 522 us | 710 us | 0.74 |
| stats.gmean 1e5 | 141 us | 189 us | 0.74 |
| signal.lfilter 1e6 | 3.68 ms | 4.89 ms | 0.75 |
| signal.lfilter 1e5 | 370 us | 488 us | 0.76 |
| special.roots_laguerre 100 | 159 us | 208 us | 0.76 |
| signal.filtfilt 1e5 | 787 us | 1.02 ms | 0.77 |
| stats.chi2.ppf(4) 1e5 | 20.6 ms | 26.7 ms | 0.77 |
| ndimage.correlate1d 512x512 | 595 us | 765 us | 0.78 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.85 ms | 0.79 |
| special.roots_legendre 100 | 172 us | 216 us | 0.80 |
| ndimage.minimum_filter 512x512 | 2.17 ms | 2.72 ms | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.22 ms | 1.52 ms | 0.80 |
| signal.fftconvolve 1e5x1e3 | 1.49 ms | 1.86 ms | 0.80 |
| integrate.simpson 1e6 | 423 us | 526 us | 0.80 |
| stats.levene 1e4 | 317 us | 386 us | 0.82 |
| special.expit 1e5 | 319 us | 384 us | 0.83 |
| signal.hilbert 1e5 | 1.25 ms | 1.51 ms | 0.83 |
| sparse.csr matvec 1e4 | 16.8 us | 20.1 us | 0.83 |
| signal.resample_poly 1e4 | 126 us | 150 us | 0.83 |
| fftpack.rfft 1e6 | 4.82 ms | 5.76 ms | 0.84 |
| special.logit 1e5 | 348 us | 411 us | 0.85 |
| special.roots_jacobi 200 | 845 us | 992 us | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.9 ms | 40.9 ms | 0.85 |
| special.yv(1.5) 1e5 | 9.62 ms | 11.3 ms | 0.85 |
| special.airy 1e5 | 16.7 ms | 19.5 ms | 0.86 |
| special.kv(2.5) 1e5 | 6.93 ms | 8.05 ms | 0.86 |
| integrate.cumulative_trapezoid 1e6 | 2.93 ms | 3.4 ms | 0.86 |
| linalg.sqrtm 100 | 2.09 ms | 2.42 ms | 0.86 |
| fftpack.rfft 1e5 | 405 us | 467 us | 0.87 |
| signal.resample 1e5 | 691 us | 793 us | 0.87 |
| spatial.procrustes 1000x3 | 57.9 us | 66.5 us | 0.87 |
| cluster.kmeans 1e4 | 2.4 ms | 2.7 ms | 0.89 |
| ndimage.gaussian_filter 128x128 | 146 us | 163 us | 0.90 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.46 ms | 0.90 |
| fft.fft 1e3 | 4.34 us | 4.65 us | 0.93 |
| integrate.trapezoid 1e5 | 60.6 us | 64.4 us | 0.94 |
| signal.detrend 1e5 | 1.09 ms | 1.14 ms | 0.96 |
| stats.ecdf 1e5 | 1.48 ms | 1.53 ms | 0.96 |
| special.iv(2.5) 1e5 | 7.76 ms | 8.04 ms | 0.97 |
| special.ndtri 1e5 | 617 us | 637 us | 0.97 |
| special.erfcinv 1e5 | 792 us | 811 us | 0.98 |
| special.erf 1e6 | 7.38 ms | 7.56 ms | 0.98 |
| special.erf 1e5 | 737 us | 752 us | 0.98 |
| special.erfi 1e5 | 586 us | 598 us | 0.98 |
| sparse.gmres 2d 100x100 | 105 ms | 106 ms | 0.99 |
| special.ndtr 1e5 | 766 us | 772 us | 0.99 |
| special.expn(2) 1e5 | 11.3 ms | 11.3 ms | 1.00 |
| linalg.pinv 200 | 10.6 ms | 10.5 ms | 1.01 |
| special.k0 1e5 | 2.13 ms | 2.11 ms | 1.01 |
| special.k1 1e5 | 2.16 ms | 2.13 ms | 1.02 |
| special.i0e 1e5 | 1.96 ms | 1.91 ms | 1.03 |
| special.erfc 1e5 | 693 us | 673 us | 1.03 |
| fft.rfft 1e6 | 5.09 ms | 4.93 ms | 1.03 |
| fft.rfft 1e5 | 427 us | 414 us | 1.03 |
| special.i1 1e5 | 2.24 ms | 2.16 ms | 1.04 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 1.24 ms | 1.04 |
| ndimage.gaussian_filter 512x512 | 3.55 ms | 3.41 ms | 1.04 |
| linalg.svd 50 | 252 us | 241 us | 1.04 |
| integrate.cumulative_trapezoid 1e5 | 278 us | 265 us | 1.05 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.34 ms | 1.26 ms | 1.06 |
| special.erf 1e3 | 8.03 us | 7.55 us | 1.06 |
| ndimage.gaussian_filter 1024x1024 | 14 ms | 13.1 ms | 1.07 |
| special.roots_hermite 100 | 135 us | 125 us | 1.08 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.4 ms | 1.08 |
| sparse.bicgstab 2d 100x100 | 10.6 ms | 9.8 ms | 1.09 |
| linalg.solve_toeplitz 5000 | 22.2 ms | 20.4 ms | 1.09 |
| linalg.solve_toeplitz 1000 | 900 us | 825 us | 1.09 |
| special.i0 1e5 | 2.34 ms | 2.13 ms | 1.10 |
| fft.ifft 1e5 | 774 us | 704 us | 1.10 |
| sparse.minres 2d 100x100 | 6.97 ms | 6.31 ms | 1.10 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 451 us | 405 us | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.12 ms | 2.8 ms | 1.11 |
| linalg.solve_sylvester 100 | 4.58 ms | 4.08 ms | 1.12 |
| linalg.polar 200 | 11.4 ms | 10.2 ms | 1.12 |
| special.spence 1e5 | 996 us | 885 us | 1.13 |
| special.ellipe 1e5 | 662 us | 587 us | 1.13 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.1 ms | 29.2 ms | 1.13 |
| special.sici 1e5 | 1.17 ms | 1.02 ms | 1.14 |
| special.j1 1e5 | 885 us | 770 us | 1.15 |
| interpolate.pchip construct 1e5 | 904 us | 786 us | 1.15 |
| linalg.eigh 200 | 9.04 ms | 7.83 ms | 1.15 |
| sparse.cg 2d 100x100 | 7.37 ms | 6.34 ms | 1.16 |
| special.j0 1e5 | 896 us | 767 us | 1.17 |
| interpolate.akima construct 1e5 | 1.03 ms | 880 us | 1.17 |
| signal.lfilter 1e3 | 5.83 us | 4.93 us | 1.18 |
| linalg.sqrtm 200 | 17 ms | 14.3 ms | 1.19 |
| linalg.eig 50 | 236 us | 197 us | 1.20 |
| linalg.solve_continuous_lyapunov 100 | 2.95 ms | 2.44 ms | 1.21 |
| special.y1 1e5 | 1.15 ms | 951 us | 1.21 |
| special.log_ndtr 1e5 | 1.25 ms | 1.03 ms | 1.21 |
| special.gammaln 1e5 | 682 us | 559 us | 1.22 |
| special.gammaln 1e6 | 6.85 ms | 5.61 ms | 1.22 |
| special.loggamma 1e5 | 702 us | 572 us | 1.23 |
| special.gamma 1e5 | 493 us | 400 us | 1.23 |
| linalg.norm 200 | 20 us | 16.1 us | 1.24 |
| linalg.eigvalsh 200 | 1.5 ms | 1.19 ms | 1.26 |
| spatial.KDTree query 300 of 3000 | 285 us | 225 us | 1.27 |
| stats.t.pdf(5) 1e5 | 2.46 ms | 1.92 ms | 1.28 |
| linalg.cholesky 200 | 347 us | 270 us | 1.29 |
| linalg.eigvals 200 | 7.04 ms | 5.43 ms | 1.30 |
| special.y0 1e5 | 1.18 ms | 908 us | 1.30 |
| stats.yeojohnson 1e4 | 2.34 ms | 1.78 ms | 1.31 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 414 ms | 314 ms | 1.32 |
| sparse.coo tocsr 8e4 | 282 us | 213 us | 1.33 |
| special.gammaln 1e3 | 7.52 us | 5.65 us | 1.33 |
| fft.rfft 1e3 | 4.33 us | 3.24 us | 1.34 |
| linalg.inv 50 | 41.5 us | 30.9 us | 1.34 |
| spatial.KDTree query 1e4 of 1e4 | 8.23 ms | 5.99 ms | 1.37 |
| linalg.eigh 500 | 87.2 ms | 63.5 ms | 1.37 |
| special.gamma 1e3 | 5.61 us | 4.07 us | 1.38 |
| linalg.eigvalsh 500 | 18.3 ms | 13.2 ms | 1.39 |
| special.psi 1e5 | 677 us | 484 us | 1.40 |
| signal.fftconvolve 1e3x1e2 | 25.8 us | 18.3 us | 1.41 |
| sparse.kron 100 | 206 us | 145 us | 1.42 |
| cluster.whiten 1e5 | 2.24 ms | 1.56 ms | 1.43 |
| special.jn_zeros 200 | 1.64 ms | 1.14 ms | 1.44 |
| stats.energy_distance 1e5 | 17.7 ms | 12.2 ms | 1.45 |
| stats.wasserstein_distance 1e5 | 17.7 ms | 12.2 ms | 1.45 |
| stats.norm.ppf 1e5 | 1.07 ms | 733 us | 1.46 |
| stats.norm.sf 1e5 | 1.11 ms | 762 us | 1.46 |
| linalg.solve_discrete_lyapunov 100 | 4.53 ms | 3.04 ms | 1.49 |
| special.ellipk 1e5 | 693 us | 464 us | 1.49 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 8.13 ms | 1.50 |
| ndimage.distance_transform_edt 128x128 | 286 us | 189 us | 1.51 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 8.07 ms | 1.52 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.91 ms | 3.86 ms | 1.53 |
| special.fresnel 1e5 | 2.53 ms | 1.64 ms | 1.54 |
| stats.norm.cdf 1e5 | 1.11 ms | 721 us | 1.54 |
| stats.kruskal 1e4 | 1.63 ms | 1.05 ms | 1.55 |
| linalg.logm 100 | 10.3 ms | 6.63 ms | 1.55 |
| linalg.svdvals 200 | 3.72 ms | 2.39 ms | 1.55 |
| linalg.eig 200 | 15.1 ms | 9.72 ms | 1.56 |
| stats.gamma.pdf(2.5) 1e5 | 1.69 ms | 1.08 ms | 1.56 |
| stats.sigmaclip 1e5 | 119 us | 76.3 us | 1.57 |
| special.exp1 1e5 | 16.8 ms | 10.6 ms | 1.58 |
| linalg.cholesky 500 | 5.15 ms | 3.26 ms | 1.58 |
| sparse.spsolve 2d 60x60 | 3.35 ms | 2.11 ms | 1.59 |
| stats.tukey_hsd 1e3 | 25.3 ms | 15.9 ms | 1.59 |
| stats.mannwhitneyu 1e5 | 12.4 ms | 7.59 ms | 1.63 |
| special.expi 1e5 | 8.31 ms | 4.92 ms | 1.69 |
| stats.norm.pdf 1e5 | 525 us | 309 us | 1.70 |
| cluster.optimal_leaf_ordering 200 | 5.65 ms | 3.28 ms | 1.73 |
| integrate.romb 65537 | 65.4 us | 37.9 us | 1.73 |
| integrate.simpson 1e5 | 80.3 us | 46.3 us | 1.73 |
| linalg.solve pos 200 | 452 us | 260 us | 1.74 |
| linalg.schur 200 | 13.4 ms | 7.57 ms | 1.77 |
| linalg.null_space 200 | 8.17 ms | 4.61 ms | 1.77 |
| special.logsumexp 1e5 | 219 us | 123 us | 1.77 |
| sparse.csgraph.dijkstra all 1000 | 81.3 ms | 45.3 ms | 1.80 |
| stats.norm.cdf 1e6 | 13.7 ms | 7.63 ms | 1.80 |
| linalg.svd 200 | 8.28 ms | 4.56 ms | 1.82 |
| stats.laplace.pdf 1e5 | 495 us | 272 us | 1.82 |
| stats.expon.ppf 1e5 | 775 us | 418 us | 1.86 |
| stats.pearsonr 1e5 | 354 us | 191 us | 1.86 |
| linalg.lstsq 400x200 | 7.94 ms | 4.26 ms | 1.86 |
| optimize.least_squares exp 1000 | 488 us | 260 us | 1.87 |
| sparse.csgraph.johnson 300 | 7.37 ms | 3.86 ms | 1.91 |
| linalg.qr 200 | 2.73 ms | 1.42 ms | 1.93 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.72 ms | 1.41 ms | 1.93 |
| linalg.hessenberg 200 | 4.58 ms | 2.35 ms | 1.95 |
| special.beta(2.5) 1e5 | 2.47 ms | 1.26 ms | 1.96 |
| linalg.expm 50 | 369 us | 188 us | 1.96 |
| linalg.solve 50 | 30.1 us | 15.3 us | 1.97 |
| optimize.root hybr 50 | 574 us | 291 us | 1.97 |
| linalg.solve pos 500 | 6.45 ms | 3.19 ms | 2.02 |
| stats.theilslopes 1e3 | 32.6 ms | 16.1 ms | 2.03 |
| linalg.svdvals 500 | 46.4 ms | 22.4 ms | 2.07 |
| special.zeta 1e5 | 1.24 ms | 591 us | 2.09 |
| linalg.svd 500 | 109 ms | 52 ms | 2.10 |
| special.logsumexp 1e6 | 4.87 ms | 2.31 ms | 2.11 |
| signal.convolve2d 512x512 | 7.26 ms | 3.43 ms | 2.12 |
| signal.convolve2d 128x128 | 471 us | 221 us | 2.13 |
| special.zetac 1e5 | 1.21 ms | 564 us | 2.15 |
| stats.logistic.cdf 1e5 | 733 us | 333 us | 2.20 |
| linalg.sinm 100 | 11.2 ms | 5 ms | 2.25 |
| stats.linregress 1e5 | 340 us | 151 us | 2.26 |
| stats.rankdata 1e5 | 5.28 ms | 2.22 ms | 2.38 |
| linalg.det 200 | 700 us | 291 us | 2.41 |
| stats.binned_statistic 1e5 | 974 us | 403 us | 2.42 |
| stats.ranksums 1e5 | 11.8 ms | 4.89 ms | 2.42 |
| ndimage.prewitt 512x512 | 1.9 ms | 782 us | 2.43 |
| linalg.lu_factor 200 | 702 us | 287 us | 2.44 |
| linalg.qr 500 | 45.1 ms | 18.4 ms | 2.45 |
| linalg.expm 500 | 422 ms | 172 ms | 2.46 |
| stats.ks_2samp 1e5 | 20.6 ms | 8.36 ms | 2.46 |
| spatial.ConvexHull 1e5 | 7.08 ms | 2.85 ms | 2.49 |
| stats.zscore 1e6 | 1.48 ms | 585 us | 2.53 |
| ndimage.uniform_filter 1024x1024 | 10.4 ms | 4.07 ms | 2.56 |
| ndimage.sobel 512x512 | 1.95 ms | 762 us | 2.56 |
| sparse.cg tridiagonal 2000 | 235 us | 90.5 us | 2.59 |
| signal.firwin 1001 | 59.9 us | 23.1 us | 2.60 |
| special.jv 1e5 | 32.2 ms | 12.2 ms | 2.64 |
| ndimage.laplace 512x512 | 2.39 ms | 900 us | 2.65 |
| spatial.Delaunay 200 | 236 us | 88.7 us | 2.66 |
| stats.spearmanr 1e5 | 12.2 ms | 4.57 ms | 2.67 |
| special.jv(2.5) 1e3 | 323 us | 119 us | 2.71 |
| ndimage.uniform_filter 512x512 | 2.65 ms | 977 us | 2.71 |
| linalg.solve 200 | 788 us | 290 us | 2.72 |
| linalg.expm 200 | 27.4 ms | 10.1 ms | 2.73 |
| sparse.spsolve tridiagonal 2000 | 246 us | 90.1 us | 2.73 |
| stats.shapiro 4000 | 145 us | 51.8 us | 2.79 |
| interpolate.splev 1e5 | 2.58 ms | 913 us | 2.82 |
| interpolate.BarycentricInterpolator 200 | 6.17 ms | 2.17 ms | 2.84 |
| interpolate.BSpline eval 1e5 | 2.61 ms | 918 us | 2.84 |
| linalg.det 500 | 9.02 ms | 3 ms | 3.00 |
| linalg.inv 200 | 2.03 ms | 667 us | 3.04 |
| linalg.lu_factor 500 | 9.03 ms | 2.97 ms | 3.04 |
| stats.mood 1e4 | 1.02 ms | 334 us | 3.06 |
| sparse.splu 2d 30x30 | 721 us | 228 us | 3.16 |
| stats.hmean 1e5 | 164 us | 51.5 us | 3.17 |
| signal.convolve 1e4x1e2 | 259 us | 81.4 us | 3.18 |
| sparse.spsolve 2d 30x30 | 716 us | 225 us | 3.18 |
| linalg.solve 500 | 9.69 ms | 3.04 ms | 3.19 |
| stats.norm.cdf 1e3 | 24.7 us | 7.67 us | 3.23 |
| signal.welch 1e6 | 23 ms | 7.12 ms | 3.24 |
| linalg.inv 500 | 27.8 ms | 8.39 ms | 3.31 |
| stats.ks_1samp 1e5 | 5.26 ms | 1.57 ms | 3.34 |
| stats.zscore 1e5 | 203 us | 59.1 us | 3.43 |
| signal.correlate 1e4x1e2 | 260 us | 71.6 us | 3.63 |
| spatial.ConvexHull 1e4 | 737 us | 179 us | 4.12 |
| signal.coherence 1e5 | 23.6 ms | 5.54 ms | 4.25 |
| stats.boxcox 1e4 | 5.71 ms | 1.32 ms | 4.32 |
| stats.sem 1e5 | 138 us | 30.5 us | 4.51 |
| stats.ttest_rel 1e5 | 264 us | 58 us | 4.55 |
| stats.variation 1e5 | 185 us | 40.3 us | 4.60 |
| spatial.distance_matrix 500x400 | 3.02 ms | 647 us | 4.66 |
| differentiate.hessian 4 | 7.49 ms | 1.61 ms | 4.66 |
| stats.ttest_ind 1e5 | 437 us | 82.9 us | 5.27 |
| stats.ttest_ind welch 1e5 | 447 us | 83.8 us | 5.33 |
| interpolate.make_smoothing_spline 300 | 1.49 ms | 234 us | 6.38 |
| signal.csd 1e5 | 11.8 ms | 1.84 ms | 6.41 |
| stats.ttest_1samp 1e5 | 260 us | 40.3 us | 6.45 |
| stats.f_oneway 1e4 | 195 us | 28.9 us | 6.75 |
| stats.norm.logpdf 1e5 | 521 us | 77 us | 6.77 |
| signal.welch 2e4 | 1.25 ms | 177 us | 7.08 |
| stats.shapiro 1e3 | 90.1 us | 12 us | 7.51 |
| optimize.direct rosen 2 | 3.88 ms | 466 us | 8.34 |
| signal.periodogram 1e5 | 5.14 ms | 546 us | 9.42 |
| stats.wilcoxon 1e3 | 202 us | 18.8 us | 10.73 |
| integrate.odeint 200 | 2.53 ms | 230 us | 10.97 |
| differentiate.jacobian 5 | 486 us | 42.2 us | 11.51 |
| stats.skew 1e6 | 35.8 ms | 3.09 ms | 11.61 |
| signal.firwin 101 | 30.2 us | 2.35 us | 12.86 |
| optimize.root hybr 10 | 158 us | 9.03 us | 17.47 |
| integrate.quad sin | 247 us | 11.2 us | 21.96 |
| integrate.quad oscillatory | 350 us | 15.2 us | 23.03 |
| stats.bartlett 1e4 | 220 us | 8.18 us | 26.95 |
| stats.describe 1e5 | 7.46 ms | 261 us | 28.59 |
| optimize.BFGS rosen_der 10 | 1.5 ms | 51.8 us | 28.97 |
| integrate.dblquad exp | 139 us | 4.77 us | 29.24 |
| stats.skew 1e5 | 3.64 ms | 109 us | 33.38 |
| stats.kurtosis 1e5 | 3.65 ms | 107 us | 34.06 |
| stats.normaltest 1e5 | 7.25 ms | 207 us | 35.01 |
| integrate.tanhsinh exp | 502 us | 13.5 us | 37.28 |
| cluster.leaves_list 500 | 60.8 us | 1.54 us | 39.43 |
| stats.jarque_bera 1e5 | 7.22 ms | 128 us | 56.40 |
| integrate.solve_ivp Radau vdp | 43.7 ms | 702 us | 62.18 |
| optimize.linprog 100x200 | 5.7 ms | 91.3 us | 62.39 |
| optimize.brentq | 5.76 us | 84 ns | 68.55 |
| optimize.brenth | 5.71 us | 82 ns | 69.62 |
| optimize.bisect | 27.2 us | 378 ns | 72.05 |
| integrate.solve_ivp DOP853 | 23.2 ms | 293 us | 79.01 |
| optimize.ridder | 8.28 us | 97 ns | 85.39 |
| integrate.solve_ivp RK45 | 24 ms | 275 us | 87.16 |
| signal.bessel sos order 8 | 721 us | 8.26 us | 87.30 |
| integrate.solve_ivp RK23 | 52.1 ms | 576 us | 90.48 |
| optimize.BFGS rosen 10 | 5.65 ms | 61.9 us | 91.27 |
| special.struve(1.5) 1e5 | 392 ms | 3.75 ms | 104.55 |
| optimize.Nelder-Mead rosen 5 | 2.43 ms | 20.5 us | 118.63 |
| integrate.solve_ivp BDF vdp | 33.1 ms | 269 us | 123.37 |
| optimize.fminbound | 31.4 us | 245 ns | 127.97 |
| optimize.linprog 30x50 | 1.06 ms | 8.11 us | 130.82 |
| optimize.minimize_scalar brent | 22.5 us | 153 ns | 146.93 |
| signal.ellip sos order 8 | 284 us | 1.85 us | 153.53 |
| integrate.quad_vec 3 | 227 us | 1.41 us | 160.81 |
| signal.butter bandpass sos order 4 | 248 us | 1.48 us | 167.76 |
| optimize.L-BFGS-B rosen 10 | 3.72 ms | 18.8 us | 198.19 |
| signal.cheby1 sos order 8 | 238 us | 1.12 us | 212.24 |
| signal.butter sos order 8 | 229 us | 1.06 us | 217.31 |
| signal.cheby2 sos order 8 | 256 us | 1.16 us | 220.71 |
| differentiate.derivative sin 1 | 295 us | 1.33 us | 221.24 |
| signal.butter ba order 8 | 71.7 us | 293 ns | 244.82 |
| optimize.CG rosen 10 | 38.6 ms | 85.7 us | 450.51 |
| optimize.Powell rosen 5 | 8.02 ms | 17.6 us | 456.48 |
| optimize.newton | 26.4 us | 56 ns | 471.07 |
