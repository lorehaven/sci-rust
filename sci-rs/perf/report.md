447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.79**; sci-rs is faster in 278 cases, slower in 169.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| stats.t.ppf(5) 1e5 | 16.8 ms | 187 ms | 0.09 |
| sparse.csgraph.breadth_first_order 1e4 | 31.2 us | 254 us | 0.12 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 1.32 ms | 0.15 |
| optimize.lsq_linear 200x100 | 987 us | 5.83 ms | 0.17 |
| sparse.csr matmul 1e4 | 414 us | 2.37 ms | 0.17 |
| optimize.linear_sum_assignment 500 | 694 us | 3.72 ms | 0.19 |
| linalg.solve_banded 1e5 | 986 us | 4.88 ms | 0.20 |
| cluster.linkage single 1000 | 1.1 ms | 5.18 ms | 0.21 |
| sparse.csgraph.connected_components 1e4 | 27.3 us | 112 us | 0.24 |
| interpolate.interp1d linear eval 1e6 | 1.8 ms | 6.89 ms | 0.26 |
| fft.dctn 512x512 | 735 us | 2.78 ms | 0.26 |
| fft.dct type1 1e5 | 2.25 ms | 8.51 ms | 0.26 |
| interpolate.CubicSpline construct 1e5 | 1.53 ms | 5.51 ms | 0.28 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.15 ms | 11.3 ms | 0.28 |
| optimize.isotonic_regression 1e5 | 170 us | 584 us | 0.29 |
| special.betainc(2,3) 1e6 | 18.4 ms | 61.6 ms | 0.30 |
| sparse.eigsh 2d 30x30 | 5.01 ms | 16.6 ms | 0.30 |
| linalg.solve_triangular 500 | 72.6 us | 237 us | 0.31 |
| ndimage.sum_labels 256x256 | 195 us | 635 us | 0.31 |
| special.betainc 1e5 | 1.88 ms | 5.99 ms | 0.31 |
| special.betainc(2,3) 1e3 | 19.1 us | 60.4 us | 0.32 |
| signal.remez 101 | 154 us | 476 us | 0.32 |
| interpolate.splrep 1000 | 67.1 us | 200 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.4 us | 198 us | 0.34 |
| spatial.Delaunay 2000 | 2.51 ms | 7.27 ms | 0.35 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 3.35 ms | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.88 ms | 5.14 ms | 0.37 |
| stats.beta.cdf(2,3) 1e5 | 2.22 ms | 6.04 ms | 0.37 |
| ndimage.rank_filter 256x256 | 1.91 ms | 5.14 ms | 0.37 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 424 us | 0.37 |
| ndimage.percentile_filter 256x256 | 1.81 ms | 4.8 ms | 0.38 |
| signal.freqz 8192 | 152 us | 395 us | 0.39 |
| linalg.solve_banded 1e3 | 18.6 us | 47.9 us | 0.39 |
| stats.f.cdf(4,6) 1e5 | 2.28 ms | 5.7 ms | 0.40 |
| stats.trim_mean 1e5 | 612 us | 1.51 ms | 0.40 |
| spatial.pdist cityblock 1000x10 | 774 us | 1.88 ms | 0.41 |
| signal.oaconvolve 1e6x1e3 | 9.14 ms | 22.1 ms | 0.41 |
| ndimage.label 512x512 | 633 us | 1.52 ms | 0.42 |
| signal.medfilt 1e5 | 718 us | 1.73 ms | 0.42 |
| spatial.Voronoi 1000 | 2.37 ms | 5.65 ms | 0.42 |
| sparse.svds 2d 30x30 | 7.67 ms | 17.7 ms | 0.43 |
| spatial.pdist sqeuclidean 1000x10 | 779 us | 1.79 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.82 ms | 0.43 |
| signal.sosfreqz 8192 | 615 us | 1.39 ms | 0.44 |
| fft.fft2 1024x1024 | 3.25 ms | 7.2 ms | 0.45 |
| fft.fft2 512x512 | 655 us | 1.43 ms | 0.46 |
| spatial.cdist euclidean 500x400 | 289 us | 618 us | 0.47 |
| stats.gaussian_kde 1000 | 4.54 ms | 9.65 ms | 0.47 |
| fft.fft 1e6 | 5.63 ms | 11.8 ms | 0.48 |
| optimize.curve_fit exp 1000 | 172 us | 361 us | 0.48 |
| fft.rfft2 256x256 | 130 us | 272 us | 0.48 |
| special.softmax 1e6 | 983 us | 2.05 ms | 0.48 |
| interpolate.UnivariateSpline 500 | 1.34 ms | 2.76 ms | 0.49 |
| cluster.linkage complete 1000 | 3.06 ms | 6.24 ms | 0.49 |
| fft.fftn 64x64x64 | 800 us | 1.59 ms | 0.50 |
| cluster.linkage average 1000 | 3.1 ms | 6.1 ms | 0.51 |
| optimize.linear_sum_assignment 100 | 34.8 us | 67.4 us | 0.52 |
| signal.spectrogram 1e5 | 523 us | 1.01 ms | 0.52 |
| fft.fft2 256x256 | 160 us | 308 us | 0.52 |
| interpolate.CubicSpline eval 1e6 | 4.12 ms | 7.91 ms | 0.52 |
| fft.rfft2 512x512 | 567 us | 1.08 ms | 0.52 |
| cluster.linkage ward 1000 | 3.55 ms | 6.71 ms | 0.53 |
| spatial.pdist euclidean 2000x3 | 2.83 ms | 5.29 ms | 0.53 |
| special.erfcx 1e5 | 208 us | 384 us | 0.54 |
| fft.fft 10007 | 294 us | 542 us | 0.54 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.48 ms | 10.1 ms | 0.54 |
| sparse.csgraph.floyd_warshall 300 | 8.11 ms | 14.7 ms | 0.55 |
| signal.medfilt2d 256x256 | 2.86 ms | 5.14 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 843 us | 1.52 ms | 0.56 |
| cluster.linkage ward 300 | 372 us | 661 us | 0.56 |
| fftpack.dst 1e5 | 470 us | 833 us | 0.56 |
| fft.rfft2 1024x1024 | 2.51 ms | 4.42 ms | 0.57 |
| special.betaincinv(2,3) 1e5 | 35.1 ms | 61.5 ms | 0.57 |
| fft.dst type2 1e5 | 474 us | 828 us | 0.57 |
| stats.beta.ppf(2,3) 1e5 | 36 ms | 60.9 ms | 0.59 |
| spatial.pdist 500x3 | 187 us | 312 us | 0.60 |
| cluster.cophenet 500 | 168 us | 281 us | 0.60 |
| spatial.squareform 1000 | 257 us | 427 us | 0.60 |
| signal.find_peaks 1e5 | 159 us | 262 us | 0.61 |
| fft.dct type2 1e6 | 6.18 ms | 10.1 ms | 0.61 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.69 ms | 4.38 ms | 0.61 |
| interpolate.CubicSpline 2000 eval 1e5 | 530 us | 853 us | 0.62 |
| special.stdtr(5) 1e5 | 7.3 ms | 11.7 ms | 0.62 |
| special.roots_laguerre 500 | 3.35 ms | 5.38 ms | 0.62 |
| sparse.csr tocsc 1e4 | 57.7 us | 92.2 us | 0.63 |
| special.roots_legendre 1000 | 13.7 ms | 21.9 ms | 0.63 |
| fftpack.shift 1e5 | 834 us | 1.32 ms | 0.63 |
| fft.dct type3 1e5 | 455 us | 716 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.87 ms | 9.15 ms | 0.64 |
| fftpack.dct 1e5 | 456 us | 711 us | 0.64 |
| fft.dct 1e5 | 459 us | 715 us | 0.64 |
| fft.idct type2 1e5 | 472 us | 715 us | 0.66 |
| fftpack.fft 1e5 | 450 us | 681 us | 0.66 |
| ndimage.maximum_filter 512x512 | 2.16 ms | 3.21 ms | 0.67 |
| differentiate.derivative sin 1e3 | 1.07 ms | 1.57 ms | 0.68 |
| sparse.csr transpose 1e4 | 63.2 us | 91.6 us | 0.69 |
| cluster.vq 1e5 | 1.95 ms | 2.83 ms | 0.69 |
| cluster.linkage centroid 1000 | 4.26 ms | 6.15 ms | 0.69 |
| spatial.pdist cosine 1000x10 | 838 us | 1.21 ms | 0.69 |
| signal.upfirdn 1e4 | 51.6 us | 73.5 us | 0.70 |
| ndimage.spline_filter 256x256 | 715 us | 1.02 ms | 0.70 |
| special.softmax 1e5 | 101 us | 143 us | 0.70 |
| special.dawsn 1e5 | 274 us | 388 us | 0.71 |
| ndimage.minimum_filter 512x512 | 2.28 ms | 3.21 ms | 0.71 |
| stats.t.cdf(5) 1e5 | 9.63 ms | 13.6 ms | 0.71 |
| fft.fft 1e5 | 453 us | 636 us | 0.71 |
| special.log_softmax 1e5 | 96.1 us | 134 us | 0.71 |
| special.erfinv 1e5 | 604 us | 842 us | 0.72 |
| integrate.trapezoid 1e6 | 535 us | 739 us | 0.72 |
| spatial.pdist correlation 1000x10 | 814 us | 1.12 ms | 0.72 |
| fft.dct type2 1e3 | 4.82 us | 6.57 us | 0.73 |
| optimize.nnls 200x100 | 14.1 us | 19 us | 0.74 |
| stats.gmean 1e5 | 142 us | 188 us | 0.75 |
| integrate.simpson 1e6 | 431 us | 570 us | 0.76 |
| signal.lfilter 1e6 | 3.73 ms | 4.92 ms | 0.76 |
| fftpack.cs_diff 1e5 | 825 us | 1.08 ms | 0.76 |
| signal.lfilter 1e5 | 375 us | 490 us | 0.76 |
| signal.filtfilt 1e5 | 796 us | 1.04 ms | 0.77 |
| ndimage.zoom order1 256x256 x2 | 2.31 ms | 3.01 ms | 0.77 |
| ndimage.white_tophat 256x256 | 927 us | 1.21 ms | 0.77 |
| special.roots_laguerre 100 | 160 us | 209 us | 0.77 |
| ndimage.grey_erosion 256x256 | 461 us | 591 us | 0.78 |
| ndimage.grey_opening 256x256 | 929 us | 1.19 ms | 0.78 |
| ndimage.affine_transform 256x256 | 3.21 ms | 4.01 ms | 0.80 |
| special.roots_legendre 100 | 174 us | 217 us | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.54 ms | 0.80 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 1.84 ms | 0.80 |
| fftpack.irfft 1e5 | 424 us | 524 us | 0.81 |
| sparse.csr matvec 1e4 | 16.8 us | 20.5 us | 0.82 |
| signal.hilbert 1e5 | 1.26 ms | 1.54 ms | 0.82 |
| special.expit 1e5 | 321 us | 390 us | 0.82 |
| ndimage.binary_fill_holes 256x256 | 532 us | 644 us | 0.83 |
| fftpack.diff 1e5 | 829 us | 1e+03 us | 0.83 |
| fftpack.tilbert 1e5 | 825 us | 994 us | 0.83 |
| signal.resample_poly 1e4 | 128 us | 153 us | 0.83 |
| ndimage.morphological_gradient 256x256 | 865 us | 1.03 ms | 0.84 |
| ndimage.rotate 128x128 | 893 us | 1.06 ms | 0.84 |
| ndimage.map_coordinates 128x128 2e4 | 877 us | 1.04 ms | 0.84 |
| linalg.sqrtm 100 | 2.04 ms | 2.42 ms | 0.84 |
| fftpack.rfft 1e6 | 4.9 ms | 5.82 ms | 0.84 |
| fftpack.rfft 1e5 | 410 us | 484 us | 0.85 |
| special.logit 1e5 | 351 us | 415 us | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.9 ms | 41.1 ms | 0.85 |
| integrate.cumulative_trapezoid 1e6 | 2.87 ms | 3.37 ms | 0.85 |
| special.airy 1e5 | 16.9 ms | 19.8 ms | 0.85 |
| special.yv(1.5) 1e5 | 9.77 ms | 11.4 ms | 0.86 |
| linalg.norm 500 | 120 us | 138 us | 0.87 |
| special.kv(2.5) 1e5 | 7.01 ms | 8.03 ms | 0.87 |
| special.roots_jacobi 200 | 850 us | 968 us | 0.88 |
| spatial.procrustes 1000x3 | 59.2 us | 67.2 us | 0.88 |
| fft.dct type4 1e5 | 447 us | 507 us | 0.88 |
| fftpack.hilbert 1e5 | 825 us | 932 us | 0.88 |
| cluster.kmeans 1e4 | 2.44 ms | 2.72 ms | 0.90 |
| cluster.kmeans2 1e4 | 1.33 ms | 1.48 ms | 0.90 |
| special.ndtri 1e5 | 583 us | 646 us | 0.90 |
| sparse.diags 1e5 | 414 us | 459 us | 0.90 |
| special.erfcinv 1e5 | 763 us | 822 us | 0.93 |
| integrate.trapezoid 1e5 | 60.9 us | 65 us | 0.94 |
| stats.ecdf 1e5 | 1.5 ms | 1.57 ms | 0.95 |
| stats.kendalltau 2000 | 154 us | 160 us | 0.96 |
| fft.fft 1e3 | 4.41 us | 4.56 us | 0.97 |
| fft.fht 1e4 | 538 us | 554 us | 0.97 |
| special.iv(2.5) 1e5 | 7.87 ms | 8.09 ms | 0.97 |
| special.erf 1e5 | 746 us | 763 us | 0.98 |
| special.erf 1e6 | 7.48 ms | 7.63 ms | 0.98 |
| fft.irfft 1e5 | 446 us | 454 us | 0.98 |
| signal.detrend 1e5 | 1.12 ms | 1.13 ms | 0.99 |
| special.expn(2) 1e5 | 11.4 ms | 11.5 ms | 1.00 |
| special.ndtr 1e5 | 775 us | 778 us | 1.00 |
| sparse.gmres 2d 100x100 | 106 ms | 106 ms | 1.00 |
| special.erfc 1e5 | 681 us | 677 us | 1.01 |
| special.erfi 1e5 | 596 us | 588 us | 1.01 |
| signal.fftconvolve 1e5x1e3 | 1.51 ms | 1.49 ms | 1.01 |
| special.k1 1e5 | 2.19 ms | 2.16 ms | 1.01 |
| special.k0 1e5 | 2.15 ms | 2.12 ms | 1.02 |
| linalg.pinv 200 | 10.8 ms | 10.6 ms | 1.02 |
| special.gammainc(2.5) 1e5 | 5.69 ms | 5.55 ms | 1.03 |
| special.gammaincc(2.5) 1e5 | 5.59 ms | 5.44 ms | 1.03 |
| special.i0e 1e5 | 1.98 ms | 1.92 ms | 1.03 |
| fft.rfft 1e6 | 5.19 ms | 5.03 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 57.2 ms | 55.4 ms | 1.03 |
| fft.rfft 1e5 | 432 us | 418 us | 1.03 |
| signal.sosfilt 1e5 | 433 us | 417 us | 1.04 |
| signal.resample 1e5 | 700 us | 673 us | 1.04 |
| special.i1 1e5 | 2.26 ms | 2.17 ms | 1.04 |
| linalg.svd 50 | 258 us | 245 us | 1.05 |
| integrate.cumulative_trapezoid 1e5 | 281 us | 266 us | 1.06 |
| special.erf 1e3 | 8.14 us | 7.61 us | 1.07 |
| special.roots_hermite 100 | 136 us | 126 us | 1.07 |
| ndimage.median_filter 128x128 k3 | 218 us | 202 us | 1.08 |
| sparse.bicgstab 2d 100x100 | 10.7 ms | 9.93 ms | 1.08 |
| linalg.solve_sylvester 100 | 4.46 ms | 4.12 ms | 1.08 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.9 ms | 1.08 |
| sparse.minres 2d 100x100 | 6.99 ms | 6.43 ms | 1.09 |
| special.i0 1e5 | 2.35 ms | 2.16 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.4 ms | 1.09 |
| stats.gamma.cdf(2.5) 1e5 | 6.08 ms | 5.58 ms | 1.09 |
| special.gammaincinv(2.5) 1e5 | 26.7 ms | 24.4 ms | 1.09 |
| ndimage.shift 256x256 | 2.68 ms | 2.45 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 27.1 ms | 24.5 ms | 1.11 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33 ms | 29.7 ms | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.15 ms | 2.81 ms | 1.12 |
| spatial.KDTree query_pairs 2000 | 402 us | 359 us | 1.12 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 462 us | 411 us | 1.12 |
| linalg.polar 200 | 11.7 ms | 10.4 ms | 1.13 |
| special.spence 1e5 | 1 ms | 887 us | 1.13 |
| fft.ifft 1e5 | 776 us | 687 us | 1.13 |
| ndimage.median_filter 512x512 k3 | 3.58 ms | 3.16 ms | 1.13 |
| special.ellipe 1e5 | 666 us | 587 us | 1.13 |
| special.j1 1e5 | 882 us | 777 us | 1.14 |
| stats.chi2.ppf(4) 1e5 | 20.9 ms | 18.2 ms | 1.14 |
| interpolate.pchip construct 1e5 | 903 us | 787 us | 1.15 |
| signal.sosfiltfilt 1e5 | 1.03 ms | 894 us | 1.15 |
| linalg.eigh 200 | 9.11 ms | 7.92 ms | 1.15 |
| signal.savgol_filter 1e5 | 486 us | 422 us | 1.15 |
| special.sici 1e5 | 1.19 ms | 1.03 ms | 1.15 |
| special.j0 1e5 | 900 us | 773 us | 1.17 |
| interpolate.akima construct 1e5 | 1.04 ms | 888 us | 1.17 |
| special.loggamma 1e5 | 711 us | 604 us | 1.18 |
| special.gammaln 1e6 | 6.9 ms | 5.86 ms | 1.18 |
| sparse.cg 2d 100x100 | 7.47 ms | 6.34 ms | 1.18 |
| special.gammaln 1e5 | 689 us | 582 us | 1.18 |
| linalg.solve_continuous_lyapunov 100 | 2.94 ms | 2.48 ms | 1.19 |
| linalg.norm 200 | 20.2 us | 16.9 us | 1.19 |
| special.log_ndtr 1e5 | 1.25 ms | 1.04 ms | 1.20 |
| special.y1 1e5 | 1.15 ms | 954 us | 1.21 |
| signal.lfilter 1e3 | 6.01 us | 4.97 us | 1.21 |
| linalg.sqrtm 200 | 17.3 ms | 14.3 ms | 1.21 |
| linalg.eig 50 | 239 us | 196 us | 1.22 |
| special.gamma 1e5 | 495 us | 406 us | 1.22 |
| linalg.eigvalsh 200 | 1.5 ms | 1.23 ms | 1.22 |
| spatial.KDTree query 300 of 3000 | 286 us | 232 us | 1.23 |
| sparse.coo tocsr 8e4 | 285 us | 228 us | 1.25 |
| stats.t.pdf(5) 1e5 | 2.49 ms | 1.99 ms | 1.25 |
| linalg.cholesky 200 | 341 us | 271 us | 1.26 |
| special.y0 1e5 | 1.16 ms | 915 us | 1.27 |
| fft.rfft 1e3 | 4.35 us | 3.39 us | 1.28 |
| special.gammaln 1e3 | 7.6 us | 5.9 us | 1.29 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 416 ms | 319 ms | 1.30 |
| stats.yeojohnson 1e4 | 2.36 ms | 1.8 ms | 1.31 |
| linalg.inv 50 | 41.8 us | 31.4 us | 1.33 |
| ndimage.zoom 128x128 x2 | 2.21 ms | 1.64 ms | 1.35 |
| spatial.KDTree query 1e4 of 1e4 | 8.26 ms | 6.09 ms | 1.36 |
| linalg.eigvals 200 | 7.26 ms | 5.35 ms | 1.36 |
| special.gamma 1e3 | 5.63 us | 4.12 us | 1.37 |
| linalg.eigh 500 | 88.9 ms | 64.3 ms | 1.38 |
| linalg.eigvalsh 500 | 18.6 ms | 13.4 ms | 1.39 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 16.1 ms | 1.39 |
| special.psi 1e5 | 683 us | 487 us | 1.40 |
| linalg.solve_toeplitz 1000 | 903 us | 636 us | 1.42 |
| signal.wiener 1e4 | 66.6 us | 46.7 us | 1.42 |
| sparse.kron 100 | 213 us | 150 us | 1.43 |
| linalg.cholesky 500 | 4.66 ms | 3.27 ms | 1.43 |
| signal.fftconvolve 1e3x1e2 | 26.2 us | 18.3 us | 1.43 |
| stats.energy_distance 1e5 | 17.7 ms | 12.3 ms | 1.44 |
| stats.wasserstein_distance 1e5 | 17.9 ms | 12.4 ms | 1.44 |
| stats.norm.ppf 1e5 | 1.07 ms | 738 us | 1.45 |
| special.jn_zeros 200 | 1.66 ms | 1.14 ms | 1.45 |
| stats.norm.sf 1e5 | 1.11 ms | 767 us | 1.45 |
| linalg.solve_discrete_lyapunov 100 | 4.55 ms | 3.11 ms | 1.47 |
| signal.decimate 1e5 | 1.32 ms | 900 us | 1.47 |
| cluster.whiten 1e5 | 2.32 ms | 1.58 ms | 1.47 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 8.23 ms | 1.49 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.92 ms | 3.98 ms | 1.49 |
| special.ellipk 1e5 | 693 us | 465 us | 1.49 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 8.16 ms | 1.51 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 1.12 ms | 1.52 |
| cluster.fcluster maxclust 500 | 58.9 us | 38.6 us | 1.53 |
| stats.norm.cdf 1e5 | 1.12 ms | 729 us | 1.54 |
| stats.sigmaclip 1e5 | 120 us | 77.6 us | 1.54 |
| stats.kruskal 1e4 | 1.63 ms | 1.06 ms | 1.55 |
| linalg.svdvals 200 | 3.73 ms | 2.41 ms | 1.55 |
| special.fresnel 1e5 | 2.56 ms | 1.65 ms | 1.56 |
| ndimage.distance_transform_edt 128x128 | 300 us | 192 us | 1.56 |
| special.exp1 1e5 | 16.8 ms | 10.7 ms | 1.57 |
| sparse.spsolve 2d 60x60 | 3.42 ms | 2.17 ms | 1.58 |
| stats.tukey_hsd 1e3 | 25.5 ms | 16.1 ms | 1.58 |
| linalg.eig 200 | 15.7 ms | 9.69 ms | 1.62 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 650 us | 1.65 |
| stats.mannwhitneyu 1e5 | 12.6 ms | 7.6 ms | 1.66 |
| special.expi 1e5 | 8.34 ms | 4.98 ms | 1.67 |
| linalg.logm 100 | 10.7 ms | 6.31 ms | 1.69 |
| stats.norm.pdf 1e5 | 527 us | 311 us | 1.69 |
| linalg.solve pos 200 | 455 us | 266 us | 1.71 |
| stats.iqr 1e5 | 445 us | 260 us | 1.72 |
| cluster.optimal_leaf_ordering 200 | 5.69 ms | 3.31 ms | 1.72 |
| special.logsumexp 1e5 | 218 us | 124 us | 1.75 |
| integrate.simpson 1e5 | 81.3 us | 46.3 us | 1.76 |
| linalg.schur 200 | 13.3 ms | 7.56 ms | 1.76 |
| stats.siegelslopes 1e3 | 5.87 ms | 3.33 ms | 1.76 |
| integrate.romb 65537 | 66.7 us | 37.7 us | 1.77 |
| linalg.svd 200 | 8.16 ms | 4.53 ms | 1.80 |
| sparse.csgraph.dijkstra all 1000 | 82.2 ms | 45.6 ms | 1.80 |
| spatial.KDTree build 1e4 | 1.35 ms | 748 us | 1.80 |
| linalg.null_space 200 | 8.25 ms | 4.51 ms | 1.83 |
| stats.norm.cdf 1e6 | 14.1 ms | 7.67 ms | 1.83 |
| ndimage.gaussian_filter 128x128 | 152 us | 82.8 us | 1.83 |
| linalg.lstsq 400x200 | 7.91 ms | 4.29 ms | 1.84 |
| stats.pearsonr 1e5 | 361 us | 195 us | 1.85 |
| optimize.least_squares exp 1000 | 494 us | 264 us | 1.87 |
| stats.laplace.pdf 1e5 | 513 us | 274 us | 1.87 |
| stats.expon.ppf 1e5 | 788 us | 414 us | 1.90 |
| linalg.hessenberg 200 | 4.57 ms | 2.36 ms | 1.93 |
| sparse.csgraph.johnson 300 | 7.43 ms | 3.83 ms | 1.94 |
| special.beta(2.5) 1e5 | 2.48 ms | 1.28 ms | 1.95 |
| linalg.expm 50 | 384 us | 193 us | 1.99 |
| linalg.solve 50 | 30.6 us | 15.3 us | 2.00 |
| optimize.root hybr 50 | 580 us | 287 us | 2.02 |
| linalg.solve pos 500 | 6.5 ms | 3.18 ms | 2.04 |
| linalg.qr 200 | 2.86 ms | 1.38 ms | 2.07 |
| special.zeta 1e5 | 1.25 ms | 602 us | 2.08 |
| linalg.svdvals 500 | 47.1 ms | 22.4 ms | 2.10 |
| linalg.svd 500 | 110 ms | 52 ms | 2.11 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.76 ms | 1.31 ms | 2.11 |
| special.zetac 1e5 | 1.23 ms | 575 us | 2.13 |
| stats.linregress 1e5 | 342 us | 154 us | 2.22 |
| stats.logistic.cdf 1e5 | 751 us | 336 us | 2.24 |
| signal.convolve2d 128x128 | 470 us | 210 us | 2.24 |
| linalg.sinm 100 | 11.3 ms | 5.01 ms | 2.25 |
| special.logsumexp 1e6 | 4.64 ms | 2.05 ms | 2.27 |
| signal.convolve2d 512x512 | 7.36 ms | 3.17 ms | 2.32 |
| stats.binned_statistic 1e5 | 967 us | 417 us | 2.32 |
| spatial.ConvexHull 1e5 | 7.14 ms | 3.05 ms | 2.34 |
| ndimage.correlate1d 512x512 | 596 us | 252 us | 2.37 |
| stats.rankdata 1e5 | 5.33 ms | 2.21 ms | 2.41 |
| stats.ks_2samp 1e5 | 20.9 ms | 8.66 ms | 2.42 |
| stats.ranksums 1e5 | 12 ms | 4.95 ms | 2.42 |
| linalg.det 200 | 683 us | 282 us | 2.42 |
| linalg.lu_factor 200 | 679 us | 279 us | 2.44 |
| linalg.expm 500 | 425 ms | 173 ms | 2.45 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.36 ms | 554 us | 2.46 |
| ndimage.gaussian_laplace 256x256 | 1.31 ms | 529 us | 2.47 |
| linalg.qr 500 | 45.6 ms | 18.4 ms | 2.48 |
| spatial.KDTree count_neighbors 2000 | 755 us | 299 us | 2.53 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 443 us | 2.54 |
| sparse.cg tridiagonal 2000 | 237 us | 91.4 us | 2.59 |
| signal.firwin 1001 | 60.9 us | 23.4 us | 2.60 |
| special.jv 1e5 | 32.3 ms | 12.3 ms | 2.63 |
| stats.spearmanr 1e5 | 12.3 ms | 4.64 ms | 2.65 |
| special.jv(2.5) 1e3 | 326 us | 121 us | 2.70 |
| spatial.Delaunay 200 | 237 us | 87.6 us | 2.70 |
| sparse.spsolve tridiagonal 2000 | 250 us | 91.2 us | 2.74 |
| ndimage.correlate 256x256 | 438 us | 158 us | 2.78 |
| linalg.expm 200 | 28.1 ms | 10 ms | 2.80 |
| stats.median_abs_deviation 1e5 | 886 us | 316 us | 2.80 |
| stats.shapiro 4000 | 147 us | 52.4 us | 2.80 |
| interpolate.BSpline eval 1e5 | 2.63 ms | 931 us | 2.82 |
| interpolate.splev 1e5 | 2.61 ms | 917 us | 2.84 |
| ndimage.convolve 256x256 | 444 us | 156 us | 2.84 |
| stats.zscore 1e6 | 1.65 ms | 575 us | 2.87 |
| linalg.solve 200 | 828 us | 281 us | 2.94 |
| linalg.inv 200 | 2.08 ms | 703 us | 2.96 |
| stats.mood 1e4 | 1.02 ms | 336 us | 3.04 |
| linalg.det 500 | 9.12 ms | 2.98 ms | 3.06 |
| stats.hmean 1e5 | 161 us | 52.5 us | 3.07 |
| interpolate.BarycentricInterpolator 200 | 6.46 ms | 2.1 ms | 3.08 |
| linalg.lu_factor 500 | 9.1 ms | 2.95 ms | 3.09 |
| signal.correlate 1e4x1e2 | 263 us | 84.1 us | 3.13 |
| sparse.splu 2d 30x30 | 715 us | 226 us | 3.17 |
| sparse.spsolve 2d 30x30 | 721 us | 225 us | 3.20 |
| signal.convolve 1e4x1e2 | 264 us | 81.4 us | 3.24 |
| stats.norm.cdf 1e3 | 25 us | 7.72 us | 3.24 |
| spatial.ConvexHull 1e4 | 744 us | 228 us | 3.26 |
| signal.welch 1e6 | 23.7 ms | 7.23 ms | 3.28 |
| linalg.solve 500 | 9.86 ms | 2.98 ms | 3.31 |
| stats.ks_1samp 1e5 | 5.3 ms | 1.59 ms | 3.33 |
| stats.zscore 1e5 | 199 us | 59.4 us | 3.35 |
| linalg.inv 500 | 27.6 ms | 8.22 ms | 3.36 |
| ndimage.gaussian_filter 512x512 | 3.31 ms | 919 us | 3.60 |
| stats.theilslopes 1e3 | 32.4 ms | 8.89 ms | 3.65 |
| signal.coherence 1e5 | 24 ms | 5.67 ms | 4.23 |
| stats.boxcox 1e4 | 5.8 ms | 1.32 ms | 4.38 |
| special.roots_hermite 500 | 1.11 ms | 250 us | 4.44 |
| stats.sem 1e5 | 138 us | 30.7 us | 4.48 |
| ndimage.gaussian_filter 1024x1024 | 14.7 ms | 3.26 ms | 4.49 |
| stats.variation 1e5 | 185 us | 40.6 us | 4.56 |
| stats.ttest_rel 1e5 | 267 us | 58.2 us | 4.59 |
| differentiate.hessian 4 | 7.54 ms | 1.63 ms | 4.61 |
| spatial.distance_matrix 500x400 | 3.06 ms | 640 us | 4.78 |
| stats.levene 1e4 | 326 us | 64.2 us | 5.08 |
| stats.ttest_ind welch 1e5 | 439 us | 83.1 us | 5.28 |
| stats.ttest_ind 1e5 | 446 us | 82.3 us | 5.41 |
| stats.f_oneway 1e4 | 198 us | 31.6 us | 6.27 |
| interpolate.make_smoothing_spline 300 | 1.48 ms | 236 us | 6.27 |
| signal.csd 1e5 | 12.1 ms | 1.92 ms | 6.33 |
| ndimage.laplace 512x512 | 2.43 ms | 384 us | 6.34 |
| stats.ttest_1samp 1e5 | 268 us | 40.5 us | 6.61 |
| ndimage.binary_dilation 512x512 | 658 us | 97.3 us | 6.76 |
| stats.norm.logpdf 1e5 | 523 us | 77.3 us | 6.77 |
| signal.welch 2e4 | 1.27 ms | 181 us | 7.05 |
| ndimage.uniform_filter 1024x1024 | 10.9 ms | 1.5 ms | 7.28 |
| ndimage.uniform_filter 512x512 | 2.39 ms | 325 us | 7.37 |
| stats.shapiro 1e3 | 90.7 us | 12.1 us | 7.51 |
| ndimage.binary_erosion 512x512 | 735 us | 97.5 us | 7.54 |
| ndimage.prewitt 512x512 | 1.91 ms | 250 us | 7.64 |
| optimize.direct rosen 2 | 3.99 ms | 497 us | 8.04 |
| ndimage.binary_opening 512x512 | 1.79 ms | 194 us | 9.19 |
| signal.periodogram 1e5 | 5.22 ms | 557 us | 9.37 |
| ndimage.sobel 512x512 | 2.45 ms | 244 us | 10.07 |
| stats.wilcoxon 1e3 | 206 us | 18.8 us | 10.93 |
| differentiate.jacobian 5 | 487 us | 43.4 us | 11.21 |
| integrate.fixed_quad 100 | 8.95 us | 788 ns | 11.35 |
| integrate.odeint 200 | 2.65 ms | 230 us | 11.54 |
| signal.firwin 101 | 30.5 us | 2.38 us | 12.79 |
| stats.skew 1e6 | 36.2 ms | 2.24 ms | 16.15 |
| optimize.root hybr 10 | 161 us | 9.14 us | 17.62 |
| integrate.quad oscillatory | 348 us | 15.4 us | 22.58 |
| integrate.quad sin | 281 us | 11.3 us | 24.80 |
| stats.bartlett 1e4 | 220 us | 8.39 us | 26.23 |
| stats.describe 1e5 | 7.51 ms | 280 us | 26.85 |
| optimize.BFGS rosen_der 10 | 1.51 ms | 53 us | 28.44 |
| integrate.dblquad exp | 150 us | 4.94 us | 30.35 |
| stats.normaltest 1e5 | 7.3 ms | 223 us | 32.74 |
| stats.skew 1e5 | 3.71 ms | 109 us | 34.07 |
| stats.kurtosis 1e5 | 3.67 ms | 108 us | 34.11 |
| integrate.tanhsinh exp | 508 us | 13.6 us | 37.31 |
| cluster.leaves_list 500 | 61.8 us | 1.58 us | 39.16 |
| stats.jarque_bera 1e5 | 7.26 ms | 128 us | 56.55 |
| optimize.linprog 100x200 | 5.83 ms | 88.9 us | 65.56 |
| integrate.solve_ivp Radau vdp | 44.2 ms | 671 us | 65.82 |
| optimize.brentq | 5.9 us | 84 ns | 70.29 |
| optimize.brenth | 5.84 us | 83 ns | 70.36 |
| optimize.bisect | 27.8 us | 374 ns | 74.25 |
| integrate.solve_ivp DOP853 | 23.5 ms | 301 us | 78.18 |
| signal.bessel sos order 8 | 731 us | 8.45 us | 86.55 |
| optimize.ridder | 8.4 us | 97 ns | 86.56 |
| integrate.solve_ivp RK45 | 24.4 ms | 282 us | 86.66 |
| integrate.solve_ivp RK23 | 53.1 ms | 612 us | 86.77 |
| optimize.BFGS rosen 10 | 5.76 ms | 61.1 us | 94.15 |
| special.struve(1.5) 1e5 | 394 ms | 3.79 ms | 103.88 |
| optimize.Nelder-Mead rosen 5 | 2.44 ms | 20.7 us | 117.67 |
| integrate.solve_ivp BDF vdp | 33.1 ms | 272 us | 121.82 |
| optimize.fminbound | 32.2 us | 245 ns | 131.48 |
| optimize.linprog 30x50 | 1.07 ms | 8.12 us | 132.44 |
| optimize.minimize_scalar brent | 22.8 us | 153 ns | 149.15 |
| signal.ellip sos order 8 | 288 us | 1.92 us | 149.79 |
| integrate.quad_vec 3 | 222 us | 1.46 us | 151.57 |
| signal.butter bandpass sos order 4 | 254 us | 1.52 us | 166.59 |
| optimize.L-BFGS-B rosen 10 | 3.75 ms | 19.2 us | 195.54 |
| signal.cheby1 sos order 8 | 238 us | 1.2 us | 198.84 |
| signal.butter sos order 8 | 234 us | 1.09 us | 214.45 |
| signal.cheby2 sos order 8 | 259 us | 1.19 us | 217.32 |
| differentiate.derivative sin 1 | 295 us | 1.34 us | 221.12 |
| signal.butter ba order 8 | 72.7 us | 302 ns | 240.64 |
| optimize.CG rosen 10 | 39.1 ms | 92.5 us | 422.40 |
| optimize.Powell rosen 5 | 8.04 ms | 17.7 us | 454.26 |
| optimize.newton | 27.3 us | 55 ns | 496.16 |
