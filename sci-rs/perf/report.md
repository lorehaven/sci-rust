447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.92**; sci-rs is faster in 288 cases, slower in 159.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 27 us | 109 us | 0.25 |
| fft.dctn 512x512 | 738 us | 2.83 ms | 0.26 |
| interpolate.interp1d linear eval 1e6 | 1.86 ms | 6.62 ms | 0.28 |
| optimize.isotonic_regression 1e5 | 169 us | 589 us | 0.29 |
| fft.dct type1 1e5 | 2.25 ms | 7.81 ms | 0.29 |
| sparse.eigsh 2d 30x30 | 5.1 ms | 16.4 ms | 0.31 |
| signal.remez 101 | 153 us | 475 us | 0.32 |
| interpolate.splrep 1000 | 68.3 us | 206 us | 0.33 |
| interpolate.make_interp_spline 1000 | 67.4 us | 201 us | 0.33 |
| linalg.solve_triangular 500 | 71.4 us | 208 us | 0.34 |
| spatial.Delaunay 2000 | 2.51 ms | 7.29 ms | 0.34 |
| ndimage.median_filter 256x256 k5 | 1.9 ms | 5.51 ms | 0.34 |
| ndimage.rank_filter 256x256 | 1.91 ms | 5.51 ms | 0.35 |
| ndimage.percentile_filter 256x256 | 1.79 ms | 5.13 ms | 0.35 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 438 us | 0.36 |
| signal.freqz 8192 | 151 us | 398 us | 0.38 |
| signal.oaconvolve 1e6x1e3 | 9.04 ms | 22.6 ms | 0.40 |
| spatial.Voronoi 1000 | 2.34 ms | 5.72 ms | 0.41 |
| signal.medfilt 1e5 | 715 us | 1.74 ms | 0.41 |
| stats.trim_mean 1e5 | 623 us | 1.51 ms | 0.41 |
| ndimage.label 512x512 | 638 us | 1.53 ms | 0.42 |
| sparse.svds 2d 30x30 | 7.31 ms | 17.3 ms | 0.42 |
| special.softmax 1e6 | 929 us | 2.2 ms | 0.42 |
| stats.t.ppf(5) 1e5 | 16.9 ms | 39.1 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.8 ms | 0.44 |
| fft.fft2 1024x1024 | 3.22 ms | 7.3 ms | 0.44 |
| special.betainc(2,3) 1e6 | 18.4 ms | 41.5 ms | 0.44 |
| signal.sosfreqz 8192 | 609 us | 1.37 ms | 0.45 |
| fft.fft2 512x512 | 647 us | 1.45 ms | 0.45 |
| special.betainc 1e5 | 1.87 ms | 4.16 ms | 0.45 |
| stats.gaussian_kde 1000 | 4.54 ms | 9.73 ms | 0.47 |
| fft.rfft2 256x256 | 131 us | 279 us | 0.47 |
| special.betainc(2,3) 1e3 | 19.1 us | 40.3 us | 0.48 |
| fft.fftn 64x64x64 | 797 us | 1.66 ms | 0.48 |
| optimize.curve_fit exp 1000 | 172 us | 355 us | 0.48 |
| cluster.linkage complete 1000 | 3.1 ms | 6.35 ms | 0.49 |
| interpolate.UnivariateSpline 500 | 1.37 ms | 2.8 ms | 0.49 |
| fft.fft 1e6 | 5.7 ms | 11.4 ms | 0.50 |
| fft.fft2 256x256 | 155 us | 307 us | 0.50 |
| cluster.linkage ward 1000 | 3.56 ms | 7.02 ms | 0.51 |
| cluster.linkage average 1000 | 3.21 ms | 6.24 ms | 0.51 |
| fft.rfft2 512x512 | 571 us | 1.09 ms | 0.52 |
| signal.medfilt2d 256x256 | 2.92 ms | 5.54 ms | 0.53 |
| interpolate.CubicSpline eval 1e6 | 4.34 ms | 8.23 ms | 0.53 |
| signal.spectrogram 1e5 | 525 us | 993 us | 0.53 |
| stats.beta.cdf(2,3) 1e5 | 2.23 ms | 4.21 ms | 0.53 |
| fft.fft 10007 | 295 us | 538 us | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 848 us | 1.52 ms | 0.56 |
| fft.rfft2 1024x1024 | 2.6 ms | 4.62 ms | 0.56 |
| fft.dst type2 1e5 | 472 us | 836 us | 0.56 |
| fftpack.dst 1e5 | 473 us | 839 us | 0.56 |
| stats.f.cdf(4,6) 1e5 | 2.31 ms | 4.08 ms | 0.57 |
| sparse.csgraph.floyd_warshall 300 | 8.11 ms | 14.3 ms | 0.57 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.65 ms | 9.85 ms | 0.57 |
| integrate.cumulative_trapezoid 1e6 | 2.88 ms | 5 ms | 0.58 |
| ndimage.grey_erosion 256x256 | 455 us | 780 us | 0.58 |
| special.erfcx 1e5 | 228 us | 385 us | 0.59 |
| signal.find_peaks 1e5 | 155 us | 259 us | 0.60 |
| linalg.solve_banded 1e5 | 969 us | 1.6 ms | 0.61 |
| cluster.cophenet 500 | 169 us | 278 us | 0.61 |
| interpolate.CubicSpline construct 1e5 | 1.55 ms | 2.54 ms | 0.61 |
| special.roots_laguerre 500 | 3.37 ms | 5.44 ms | 0.62 |
| spatial.squareform 1000 | 255 us | 408 us | 0.62 |
| special.roots_legendre 1000 | 13.8 ms | 22.1 ms | 0.62 |
| fftpack.shift 1e5 | 845 us | 1.35 ms | 0.63 |
| interpolate.CubicSpline 2000 eval 1e5 | 517 us | 818 us | 0.63 |
| spatial.pdist correlation 1000x10 | 813 us | 1.28 ms | 0.64 |
| fftpack.dct 1e5 | 454 us | 714 us | 0.64 |
| fft.dct 1e5 | 460 us | 720 us | 0.64 |
| fft.dct type2 1e6 | 6.26 ms | 9.79 ms | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.89 ms | 9.19 ms | 0.64 |
| cluster.linkage ward 300 | 373 us | 572 us | 0.65 |
| fft.dct type3 1e5 | 457 us | 701 us | 0.65 |
| special.betaincinv(2,3) 1e5 | 35.4 ms | 53.6 ms | 0.66 |
| ndimage.white_tophat 256x256 | 924 us | 1.39 ms | 0.66 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.92 ms | 4.41 ms | 0.66 |
| cluster.linkage centroid 1000 | 4.27 ms | 6.41 ms | 0.67 |
| spatial.pdist cosine 1000x10 | 810 us | 1.21 ms | 0.67 |
| ndimage.grey_opening 256x256 | 920 us | 1.38 ms | 0.67 |
| special.dawsn 1e5 | 259 us | 387 us | 0.67 |
| fft.idct type2 1e5 | 474 us | 706 us | 0.67 |
| stats.beta.ppf(2,3) 1e5 | 36.2 ms | 53.7 ms | 0.67 |
| ndimage.maximum_filter 512x512 | 2.28 ms | 3.33 ms | 0.68 |
| fft.fft 1e5 | 452 us | 659 us | 0.69 |
| fftpack.fft 1e5 | 450 us | 657 us | 0.69 |
| sparse.csr tocsc 1e4 | 59.7 us | 86.7 us | 0.69 |
| cluster.vq 1e5 | 1.99 ms | 2.85 ms | 0.70 |
| signal.upfirdn 1e4 | 51.7 us | 73.5 us | 0.70 |
| special.softmax 1e5 | 100 us | 142 us | 0.71 |
| special.erfinv 1e5 | 594 us | 839 us | 0.71 |
| ndimage.spline_filter 256x256 | 710 us | 1 ms | 0.71 |
| special.log_softmax 1e5 | 96.9 us | 135 us | 0.72 |
| fft.dct type2 1e3 | 4.77 us | 6.61 us | 0.72 |
| optimize.nnls 200x100 | 14.1 us | 19.5 us | 0.73 |
| differentiate.derivative sin 1e3 | 1.13 ms | 1.55 ms | 0.73 |
| integrate.trapezoid 1e6 | 527 us | 712 us | 0.74 |
| stats.gmean 1e5 | 143 us | 191 us | 0.75 |
| ndimage.affine_transform 256x256 | 3.05 ms | 4.06 ms | 0.75 |
| ndimage.zoom order1 256x256 x2 | 2.28 ms | 3.04 ms | 0.75 |
| signal.lfilter 1e6 | 3.73 ms | 4.97 ms | 0.75 |
| sparse.csr transpose 1e4 | 65.9 us | 87.6 us | 0.75 |
| fftpack.cs_diff 1e5 | 834 us | 1.1 ms | 0.76 |
| signal.lfilter 1e5 | 373 us | 491 us | 0.76 |
| signal.filtfilt 1e5 | 795 us | 1.04 ms | 0.76 |
| special.roots_laguerre 100 | 163 us | 211 us | 0.77 |
| integrate.simpson 1e6 | 434 us | 560 us | 0.77 |
| special.stdtr(5) 1e5 | 7.31 ms | 9.41 ms | 0.78 |
| ndimage.morphological_gradient 256x256 | 881 us | 1.11 ms | 0.79 |
| fftpack.rfft 1e6 | 4.9 ms | 6.17 ms | 0.79 |
| special.roots_legendre 100 | 174 us | 219 us | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.54 ms | 0.80 |
| fftpack.irfft 1e5 | 424 us | 522 us | 0.81 |
| ndimage.binary_fill_holes 256x256 | 531 us | 652 us | 0.81 |
| fftpack.tilbert 1e5 | 833 us | 1.01 ms | 0.82 |
| special.expit 1e5 | 322 us | 391 us | 0.82 |
| ndimage.minimum_filter 512x512 | 2.57 ms | 3.12 ms | 0.82 |
| fftpack.rfft 1e5 | 410 us | 492 us | 0.83 |
| ndimage.rotate 128x128 | 891 us | 1.07 ms | 0.83 |
| signal.resample_poly 1e4 | 128 us | 153 us | 0.83 |
| signal.hilbert 1e5 | 1.27 ms | 1.51 ms | 0.84 |
| stats.t.cdf(5) 1e5 | 9.67 ms | 11.6 ms | 0.84 |
| fftpack.diff 1e5 | 837 us | 1 ms | 0.84 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 236 us | 0.84 |
| sparse.csr matmul 1e4 | 411 us | 489 us | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.9 ms | 41.3 ms | 0.85 |
| special.logit 1e5 | 352 us | 416 us | 0.85 |
| linalg.sqrtm 100 | 2.06 ms | 2.42 ms | 0.85 |
| fft.dct type4 1e5 | 450 us | 523 us | 0.86 |
| special.yv(1.5) 1e5 | 9.8 ms | 11.4 ms | 0.86 |
| special.airy 1e5 | 16.9 ms | 19.7 ms | 0.86 |
| sparse.csr matvec 1e4 | 16.9 us | 19.5 us | 0.87 |
| special.roots_jacobi 200 | 858 us | 978 us | 0.88 |
| special.kv(2.5) 1e5 | 7.06 ms | 8.03 ms | 0.88 |
| ndimage.map_coordinates 128x128 2e4 | 921 us | 1.05 ms | 0.88 |
| cluster.kmeans 1e4 | 2.42 ms | 2.73 ms | 0.89 |
| fftpack.hilbert 1e5 | 825 us | 928 us | 0.89 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.48 ms | 0.89 |
| spatial.procrustes 1000x3 | 58.8 us | 65.6 us | 0.90 |
| ndimage.median_filter 128x128 k3 | 219 us | 236 us | 0.93 |
| sparse.diags 1e5 | 412 us | 441 us | 0.94 |
| integrate.trapezoid 1e5 | 61.1 us | 65.2 us | 0.94 |
| special.ndtri 1e5 | 604 us | 645 us | 0.94 |
| cluster.linkage single 1000 | 1.09 ms | 1.16 ms | 0.94 |
| special.erfcinv 1e5 | 783 us | 824 us | 0.95 |
| sparse.csgraph.breadth_first_order 1e4 | 30.9 us | 32.3 us | 0.96 |
| special.erf 1e5 | 743 us | 771 us | 0.96 |
| ndimage.median_filter 512x512 k3 | 3.6 ms | 3.73 ms | 0.96 |
| fft.fft 1e3 | 4.37 us | 4.53 us | 0.96 |
| linalg.norm 500 | 121 us | 125 us | 0.96 |
| fft.fht 1e4 | 537 us | 556 us | 0.97 |
| special.erf 1e6 | 7.42 ms | 7.67 ms | 0.97 |
| special.iv(2.5) 1e5 | 7.87 ms | 8.08 ms | 0.97 |
| stats.ecdf 1e5 | 1.51 ms | 1.55 ms | 0.98 |
| special.ndtr 1e5 | 772 us | 786 us | 0.98 |
| signal.fftconvolve 1e5x1e3 | 1.5 ms | 1.51 ms | 0.99 |
| sparse.gmres 2d 100x100 | 106 ms | 106 ms | 0.99 |
| fft.irfft 1e5 | 443 us | 446 us | 0.99 |
| special.erfc 1e5 | 677 us | 680 us | 1.00 |
| signal.detrend 1e5 | 1.11 ms | 1.11 ms | 1.00 |
| special.expn(2) 1e5 | 11.5 ms | 11.5 ms | 1.00 |
| linalg.pinv 200 | 10.7 ms | 10.7 ms | 1.01 |
| stats.kendalltau 2000 | 156 us | 154 us | 1.01 |
| special.erfi 1e5 | 593 us | 588 us | 1.01 |
| fft.rfft 1e5 | 431 us | 424 us | 1.02 |
| special.k1 1e5 | 2.19 ms | 2.15 ms | 1.02 |
| special.k0 1e5 | 2.16 ms | 2.13 ms | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.58 ms | 5.45 ms | 1.02 |
| signal.resample 1e5 | 698 us | 681 us | 1.02 |
| special.gammainc(2.5) 1e5 | 5.71 ms | 5.56 ms | 1.03 |
| signal.sosfilt 1e5 | 432 us | 419 us | 1.03 |
| fft.rfft 1e6 | 5.21 ms | 5.06 ms | 1.03 |
| special.i0e 1e5 | 1.98 ms | 1.92 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 57.4 ms | 55.4 ms | 1.03 |
| integrate.cumulative_trapezoid 1e5 | 279 us | 269 us | 1.04 |
| special.i1 1e5 | 2.26 ms | 2.17 ms | 1.04 |
| linalg.svd 50 | 258 us | 244 us | 1.06 |
| special.erf 1e3 | 8.09 us | 7.67 us | 1.06 |
| special.roots_hermite 100 | 137 us | 127 us | 1.08 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.9 ms | 1.08 |
| ndimage.shift 256x256 | 2.61 ms | 2.41 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.12 ms | 5.64 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.5 ms | 1.09 |
| special.i0 1e5 | 2.36 ms | 2.15 ms | 1.10 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 1.11 ms | 1.10 |
| special.gammaincinv(2.5) 1e5 | 26.8 ms | 24.4 ms | 1.10 |
| fft.ifft 1e5 | 774 us | 703 us | 1.10 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 448 us | 405 us | 1.10 |
| spatial.KDTree query_pairs 2000 | 403 us | 363 us | 1.11 |
| stats.gamma.ppf(2.5) 1e5 | 27.2 ms | 24.5 ms | 1.11 |
| linalg.solve_sylvester 100 | 4.57 ms | 4.11 ms | 1.11 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 9.8 ms | 1.12 |
| stats.chi2.cdf(4) 1e5 | 3.16 ms | 2.83 ms | 1.12 |
| spatial.pdist cityblock 1000x10 | 775 us | 692 us | 1.12 |
| optimize.linear_sum_assignment 500 | 695 us | 619 us | 1.12 |
| special.j1 1e5 | 880 us | 779 us | 1.13 |
| special.ellipe 1e5 | 671 us | 592 us | 1.13 |
| spatial.pdist sqeuclidean 1000x10 | 779 us | 687 us | 1.13 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.7 ms | 29.6 ms | 1.14 |
| sparse.minres 2d 100x100 | 7.14 ms | 6.26 ms | 1.14 |
| special.spence 1e5 | 1 ms | 876 us | 1.14 |
| stats.chi2.ppf(4) 1e5 | 21.1 ms | 18.4 ms | 1.15 |
| interpolate.pchip construct 1e5 | 895 us | 777 us | 1.15 |
| linalg.solve_continuous_lyapunov 100 | 2.94 ms | 2.54 ms | 1.15 |
| special.sici 1e5 | 1.19 ms | 1.03 ms | 1.16 |
| special.j0 1e5 | 899 us | 776 us | 1.16 |
| special.loggamma 1e5 | 708 us | 609 us | 1.16 |
| linalg.eigh 200 | 9.19 ms | 7.89 ms | 1.16 |
| linalg.solve_banded 1e3 | 18.5 us | 15.9 us | 1.17 |
| special.gammaln 1e6 | 6.89 ms | 5.86 ms | 1.18 |
| special.gammaln 1e5 | 695 us | 587 us | 1.18 |
| linalg.polar 200 | 12.1 ms | 10.2 ms | 1.19 |
| signal.lfilter 1e3 | 5.95 us | 4.97 us | 1.20 |
| sparse.coo tocsr 8e4 | 284 us | 237 us | 1.20 |
| linalg.sqrtm 200 | 17.3 ms | 14.4 ms | 1.20 |
| sparse.cg 2d 100x100 | 7.57 ms | 6.27 ms | 1.21 |
| special.log_ndtr 1e5 | 1.26 ms | 1.04 ms | 1.21 |
| special.y1 1e5 | 1.16 ms | 955 us | 1.21 |
| interpolate.akima construct 1e5 | 1.02 ms | 835 us | 1.22 |
| linalg.eig 50 | 241 us | 197 us | 1.22 |
| signal.sosfiltfilt 1e5 | 1.1 ms | 896 us | 1.23 |
| linalg.eigvalsh 200 | 1.5 ms | 1.22 ms | 1.23 |
| special.gamma 1e5 | 499 us | 402 us | 1.24 |
| stats.t.pdf(5) 1e5 | 2.5 ms | 2 ms | 1.25 |
| spatial.KDTree query 300 of 3000 | 289 us | 231 us | 1.25 |
| linalg.cholesky 200 | 339 us | 269 us | 1.26 |
| optimize.linear_sum_assignment 100 | 34.8 us | 27.4 us | 1.27 |
| special.y0 1e5 | 1.17 ms | 915 us | 1.28 |
| special.gammaln 1e3 | 7.59 us | 5.92 us | 1.28 |
| linalg.norm 200 | 20.2 us | 15.6 us | 1.29 |
| fft.rfft 1e3 | 4.37 us | 3.37 us | 1.30 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 414 ms | 314 ms | 1.32 |
| linalg.inv 50 | 41.6 us | 31.2 us | 1.33 |
| stats.yeojohnson 1e4 | 2.4 ms | 1.8 ms | 1.34 |
| spatial.KDTree query 1e4 of 1e4 | 8.22 ms | 6.13 ms | 1.34 |
| special.gamma 1e3 | 5.65 us | 4.16 us | 1.36 |
| stats.energy_distance 1e5 | 17.8 ms | 13 ms | 1.37 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 1.6 ms | 1.38 |
| linalg.eigh 500 | 89.4 ms | 64.5 ms | 1.39 |
| special.psi 1e5 | 682 us | 492 us | 1.39 |
| linalg.eigvals 200 | 7.47 ms | 5.37 ms | 1.39 |
| linalg.solve_toeplitz 5000 | 22.4 ms | 16.1 ms | 1.39 |
| linalg.eigvalsh 500 | 18.7 ms | 13.3 ms | 1.40 |
| linalg.solve_toeplitz 1000 | 903 us | 640 us | 1.41 |
| stats.norm.ppf 1e5 | 1.05 ms | 742 us | 1.42 |
| cluster.whiten 1e5 | 2.27 ms | 1.59 ms | 1.42 |
| stats.wasserstein_distance 1e5 | 17.6 ms | 12.3 ms | 1.43 |
| signal.fftconvolve 1e3x1e2 | 26.3 us | 18.3 us | 1.43 |
| sparse.kron 100 | 213 us | 148 us | 1.44 |
| special.jn_zeros 200 | 1.65 ms | 1.14 ms | 1.44 |
| signal.wiener 1e4 | 67 us | 46.4 us | 1.44 |
| linalg.solve_discrete_lyapunov 100 | 4.53 ms | 3.14 ms | 1.45 |
| linalg.cholesky 500 | 4.74 ms | 3.27 ms | 1.45 |
| stats.norm.sf 1e5 | 1.12 ms | 771 us | 1.46 |
| optimize.lsq_linear 200x100 | 973 us | 655 us | 1.49 |
| special.ellipk 1e5 | 693 us | 465 us | 1.49 |
| signal.decimate 1e5 | 1.33 ms | 885 us | 1.50 |
| cluster.fcluster maxclust 500 | 58.6 us | 39 us | 1.50 |
| stats.norm.cdf 1e5 | 1.11 ms | 734 us | 1.52 |
| stats.gamma.pdf(2.5) 1e5 | 1.73 ms | 1.13 ms | 1.52 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.6 ms | 8.25 ms | 1.52 |
| sparse.spsolve 2d 60x60 | 3.42 ms | 2.24 ms | 1.53 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 964 us | 1.53 |
| interpolate.griddata linear 2000 eval 1e4 | 12.6 ms | 8.15 ms | 1.55 |
| stats.kruskal 1e4 | 1.64 ms | 1.06 ms | 1.55 |
| special.hyp1f1(1.5,2.5) 1e5 | 6.01 ms | 3.88 ms | 1.55 |
| special.exp1 1e5 | 16.8 ms | 10.9 ms | 1.55 |
| special.fresnel 1e5 | 2.56 ms | 1.65 ms | 1.55 |
| linalg.svdvals 200 | 3.74 ms | 2.39 ms | 1.57 |
| ndimage.distance_transform_edt 128x128 | 301 us | 191 us | 1.57 |
| signal.savgol_filter 1e5 | 489 us | 310 us | 1.58 |
| stats.tukey_hsd 1e3 | 26 ms | 16.1 ms | 1.61 |
| stats.sigmaclip 1e5 | 121 us | 74.4 us | 1.62 |
| linalg.eig 200 | 15.9 ms | 9.7 ms | 1.64 |
| special.expi 1e5 | 8.33 ms | 5.07 ms | 1.64 |
| linalg.logm 100 | 10.5 ms | 6.31 ms | 1.66 |
| stats.mannwhitneyu 1e5 | 12.7 ms | 7.61 ms | 1.67 |
| stats.norm.pdf 1e5 | 525 us | 314 us | 1.67 |
| signal.convolve2d 512x512 | 7.2 ms | 4.26 ms | 1.69 |
| stats.iqr 1e5 | 452 us | 262 us | 1.73 |
| cluster.optimal_leaf_ordering 200 | 5.69 ms | 3.26 ms | 1.75 |
| linalg.schur 200 | 13.3 ms | 7.57 ms | 1.75 |
| special.logsumexp 1e5 | 217 us | 124 us | 1.75 |
| linalg.solve pos 200 | 457 us | 261 us | 1.75 |
| ndimage.gaussian_filter 128x128 | 149 us | 84.9 us | 1.76 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 605 us | 1.77 |
| stats.norm.cdf 1e6 | 13.7 ms | 7.71 ms | 1.77 |
| sparse.csgraph.dijkstra all 1000 | 81.2 ms | 45.7 ms | 1.78 |
| integrate.romb 65537 | 67.2 us | 37.7 us | 1.78 |
| stats.laplace.pdf 1e5 | 493 us | 277 us | 1.78 |
| integrate.simpson 1e5 | 82.1 us | 46 us | 1.78 |
| signal.convolve2d 128x128 | 476 us | 267 us | 1.79 |
| linalg.svd 200 | 8.38 ms | 4.57 ms | 1.83 |
| linalg.null_space 200 | 8.41 ms | 4.58 ms | 1.84 |
| stats.expon.ppf 1e5 | 771 us | 418 us | 1.84 |
| stats.pearsonr 1e5 | 360 us | 193 us | 1.87 |
| spatial.KDTree build 1e4 | 1.36 ms | 725 us | 1.87 |
| optimize.least_squares exp 1000 | 492 us | 262 us | 1.88 |
| stats.siegelslopes 1e3 | 6.4 ms | 3.37 ms | 1.90 |
| sparse.csgraph.johnson 300 | 7.42 ms | 3.84 ms | 1.93 |
| linalg.qr 200 | 2.75 ms | 1.42 ms | 1.93 |
| ndimage.sum_labels 256x256 | 195 us | 99.7 us | 1.96 |
| special.beta(2.5) 1e5 | 2.5 ms | 1.27 ms | 1.96 |
| linalg.lstsq 400x200 | 8.36 ms | 4.25 ms | 1.97 |
| special.logsumexp 1e6 | 4.78 ms | 2.43 ms | 1.97 |
| linalg.expm 50 | 380 us | 193 us | 1.97 |
| linalg.solve 50 | 30.5 us | 15.3 us | 1.99 |
| linalg.hessenberg 200 | 4.61 ms | 2.3 ms | 2.00 |
| optimize.root hybr 50 | 577 us | 283 us | 2.04 |
| linalg.solve pos 500 | 6.51 ms | 3.17 ms | 2.05 |
| special.zeta 1e5 | 1.25 ms | 598 us | 2.09 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.78 ms | 1.32 ms | 2.11 |
| linalg.svdvals 500 | 48 ms | 22.4 ms | 2.14 |
| special.zetac 1e5 | 1.23 ms | 572 us | 2.15 |
| stats.logistic.cdf 1e5 | 732 us | 339 us | 2.16 |
| linalg.svd 500 | 112 ms | 51.4 ms | 2.17 |
| linalg.sinm 100 | 11.2 ms | 5.02 ms | 2.24 |
| stats.linregress 1e5 | 343 us | 152 us | 2.26 |
| linalg.det 200 | 637 us | 277 us | 2.30 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.34 ms | 578 us | 2.32 |
| linalg.lu_factor 200 | 636 us | 274 us | 2.32 |
| stats.binned_statistic 1e5 | 972 us | 418 us | 2.32 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 548 us | 2.35 |
| stats.rankdata 1e5 | 5.32 ms | 2.24 ms | 2.37 |
| spatial.cdist euclidean 500x400 | 287 us | 119 us | 2.41 |
| stats.ks_2samp 1e5 | 20.9 ms | 8.62 ms | 2.43 |
| linalg.expm 500 | 423 ms | 174 ms | 2.44 |
| stats.ranksums 1e5 | 12 ms | 4.94 ms | 2.44 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.21 ms | 1.31 ms | 2.44 |
| spatial.ConvexHull 1e5 | 7.15 ms | 2.88 ms | 2.48 |
| linalg.qr 500 | 45.8 ms | 18.4 ms | 2.49 |
| spatial.KDTree count_neighbors 2000 | 757 us | 300 us | 2.52 |
| stats.zscore 1e6 | 1.51 ms | 595 us | 2.53 |
| spatial.pdist euclidean 2000x3 | 2.83 ms | 1.12 ms | 2.53 |
| sparse.cg tridiagonal 2000 | 236 us | 91.7 us | 2.58 |
| spatial.pdist 500x3 | 186 us | 72.2 us | 2.58 |
| signal.firwin 1001 | 60.9 us | 23.6 us | 2.58 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 430 us | 2.62 |
| special.jv 1e5 | 32.6 ms | 12.4 ms | 2.62 |
| spatial.Delaunay 200 | 237 us | 88.4 us | 2.68 |
| ndimage.correlate1d 512x512 | 595 us | 221 us | 2.69 |
| stats.spearmanr 1e5 | 12.4 ms | 4.58 ms | 2.70 |
| special.jv(2.5) 1e3 | 330 us | 121 us | 2.73 |
| stats.median_abs_deviation 1e5 | 888 us | 323 us | 2.75 |
| stats.shapiro 4000 | 147 us | 52.5 us | 2.80 |
| linalg.expm 200 | 28 ms | 10 ms | 2.80 |
| interpolate.BSpline eval 1e5 | 2.65 ms | 924 us | 2.87 |
| ndimage.convolve 256x256 | 445 us | 155 us | 2.87 |
| ndimage.correlate 256x256 | 452 us | 156 us | 2.91 |
| linalg.solve 200 | 834 us | 279 us | 2.99 |
| interpolate.splev 1e5 | 2.82 ms | 924 us | 3.05 |
| stats.mood 1e4 | 1.03 ms | 338 us | 3.06 |
| interpolate.BarycentricInterpolator 200 | 6.54 ms | 2.11 ms | 3.10 |
| linalg.det 500 | 9.17 ms | 2.94 ms | 3.11 |
| stats.hmean 1e5 | 167 us | 53.5 us | 3.12 |
| linalg.lu_factor 500 | 9.18 ms | 2.92 ms | 3.14 |
| signal.welch 1e6 | 23.6 ms | 7.47 ms | 3.16 |
| sparse.splu 2d 30x30 | 722 us | 228 us | 3.17 |
| sparse.spsolve 2d 30x30 | 721 us | 227 us | 3.18 |
| signal.convolve 1e4x1e2 | 262 us | 82.1 us | 3.19 |
| linalg.inv 200 | 2.08 ms | 648 us | 3.21 |
| stats.norm.cdf 1e3 | 25.1 us | 7.74 us | 3.25 |
| linalg.solve 500 | 9.85 ms | 3 ms | 3.29 |
| stats.zscore 1e5 | 198 us | 59 us | 3.35 |
| stats.ks_1samp 1e5 | 5.32 ms | 1.58 ms | 3.36 |
| linalg.inv 500 | 27.9 ms | 8.32 ms | 3.36 |
| signal.correlate 1e4x1e2 | 263 us | 72.6 us | 3.62 |
| ndimage.gaussian_filter 1024x1024 | 14.5 ms | 4 ms | 3.63 |
| ndimage.gaussian_filter 512x512 | 3.27 ms | 894 us | 3.66 |
| stats.theilslopes 1e3 | 32.8 ms | 8.8 ms | 3.72 |
| spatial.ConvexHull 1e4 | 745 us | 184 us | 4.05 |
| signal.coherence 1e5 | 24.2 ms | 5.69 ms | 4.26 |
| stats.boxcox 1e4 | 5.91 ms | 1.33 ms | 4.46 |
| special.roots_hermite 500 | 1.12 ms | 250 us | 4.48 |
| differentiate.hessian 4 | 7.58 ms | 1.65 ms | 4.60 |
| stats.sem 1e5 | 142 us | 30.8 us | 4.61 |
| spatial.distance_matrix 500x400 | 3.03 ms | 646 us | 4.68 |
| stats.variation 1e5 | 192 us | 40 us | 4.79 |
| stats.ttest_rel 1e5 | 269 us | 55.8 us | 4.81 |
| stats.levene 1e4 | 329 us | 65.3 us | 5.04 |
| stats.ttest_ind welch 1e5 | 432 us | 83.3 us | 5.19 |
| stats.ttest_ind 1e5 | 442 us | 83.1 us | 5.32 |
| stats.f_oneway 1e4 | 199 us | 32.7 us | 6.09 |
| signal.csd 1e5 | 12 ms | 1.91 ms | 6.30 |
| ndimage.uniform_filter 1024x1024 | 10.5 ms | 1.65 ms | 6.33 |
| sparse.spsolve tridiagonal 2000 | 247 us | 38.3 us | 6.46 |
| interpolate.make_smoothing_spline 300 | 1.57 ms | 240 us | 6.57 |
| stats.ttest_1samp 1e5 | 266 us | 40 us | 6.65 |
| stats.norm.logpdf 1e5 | 522 us | 77.6 us | 6.73 |
| signal.welch 2e4 | 1.27 ms | 184 us | 6.92 |
| ndimage.uniform_filter 512x512 | 2.34 ms | 333 us | 7.02 |
| ndimage.binary_dilation 512x512 | 672 us | 93.7 us | 7.17 |
| stats.shapiro 1e3 | 91 us | 12.1 us | 7.49 |
| ndimage.laplace 512x512 | 2.66 ms | 340 us | 7.81 |
| optimize.direct rosen 2 | 3.93 ms | 502 us | 7.82 |
| ndimage.binary_erosion 512x512 | 743 us | 94.7 us | 7.84 |
| ndimage.prewitt 512x512 | 1.93 ms | 235 us | 8.20 |
| signal.periodogram 1e5 | 5.09 ms | 573 us | 8.89 |
| ndimage.binary_opening 512x512 | 1.7 ms | 190 us | 8.95 |
| ndimage.sobel 512x512 | 2.45 ms | 226 us | 10.80 |
| stats.wilcoxon 1e3 | 211 us | 19 us | 11.12 |
| integrate.fixed_quad 100 | 8.91 us | 782 ns | 11.39 |
| differentiate.jacobian 5 | 506 us | 43.9 us | 11.52 |
| integrate.odeint 200 | 2.72 ms | 232 us | 11.72 |
| signal.firwin 101 | 30.6 us | 2.4 us | 12.74 |
| stats.skew 1e6 | 36.3 ms | 2.62 ms | 13.90 |
| optimize.root hybr 10 | 158 us | 8.98 us | 17.62 |
| integrate.quad oscillatory | 348 us | 15.4 us | 22.58 |
| integrate.quad sin | 280 us | 11.5 us | 24.44 |
| stats.bartlett 1e4 | 225 us | 8.4 us | 26.78 |
| stats.describe 1e5 | 7.52 ms | 277 us | 27.15 |
| optimize.BFGS rosen_der 10 | 1.52 ms | 53.1 us | 28.62 |
| integrate.dblquad exp | 153 us | 4.88 us | 31.27 |
| stats.skew 1e5 | 3.68 ms | 116 us | 31.62 |
| stats.normaltest 1e5 | 7.32 ms | 217 us | 33.74 |
| stats.kurtosis 1e5 | 3.68 ms | 105 us | 35.07 |
| integrate.tanhsinh exp | 512 us | 13.6 us | 37.55 |
| cluster.leaves_list 500 | 62.6 us | 1.57 us | 40.01 |
| stats.jarque_bera 1e5 | 7.26 ms | 129 us | 56.43 |
| optimize.linprog 100x200 | 5.77 ms | 89.1 us | 64.78 |
| integrate.solve_ivp Radau vdp | 45.3 ms | 671 us | 67.60 |
| optimize.brenth | 5.77 us | 83 ns | 69.51 |
| optimize.brentq | 5.92 us | 84 ns | 70.45 |
| optimize.bisect | 27.2 us | 374 ns | 72.78 |
| integrate.solve_ivp DOP853 | 24 ms | 285 us | 84.13 |
| optimize.ridder | 8.31 us | 98 ns | 84.83 |
| signal.bessel sos order 8 | 729 us | 8.44 us | 86.38 |
| integrate.solve_ivp RK45 | 24.7 ms | 277 us | 89.18 |
| integrate.solve_ivp RK23 | 53.5 ms | 597 us | 89.65 |
| optimize.BFGS rosen 10 | 5.8 ms | 60.8 us | 95.43 |
| special.struve(1.5) 1e5 | 394 ms | 3.8 ms | 103.76 |
| optimize.Nelder-Mead rosen 5 | 2.43 ms | 20.1 us | 121.22 |
| integrate.solve_ivp BDF vdp | 33.5 ms | 276 us | 121.41 |
| optimize.linprog 30x50 | 1.07 ms | 8.42 us | 127.24 |
| optimize.fminbound | 32.2 us | 246 ns | 131.09 |
| signal.ellip sos order 8 | 283 us | 1.91 us | 148.40 |
| integrate.quad_vec 3 | 222 us | 1.49 us | 149.69 |
| optimize.minimize_scalar brent | 23.4 us | 154 ns | 151.77 |
| signal.butter bandpass sos order 4 | 253 us | 1.5 us | 168.46 |
| optimize.L-BFGS-B rosen 10 | 3.76 ms | 19.1 us | 197.16 |
| signal.cheby1 sos order 8 | 240 us | 1.17 us | 204.63 |
| signal.cheby2 sos order 8 | 256 us | 1.21 us | 211.74 |
| signal.butter sos order 8 | 237 us | 1.06 us | 223.03 |
| differentiate.derivative sin 1 | 308 us | 1.35 us | 228.34 |
| signal.butter ba order 8 | 73 us | 308 ns | 236.97 |
| optimize.CG rosen 10 | 39.2 ms | 110 us | 356.20 |
| optimize.Powell rosen 5 | 8.1 ms | 18.4 us | 439.46 |
| optimize.newton | 27.4 us | 56 ns | 488.73 |
