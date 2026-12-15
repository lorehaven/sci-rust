447 cases compared. The ratio is sci-rs's time over SciPy's: below 1 sci-rs is faster.

Geometric mean of the ratio: **0.39**; sci-rs is faster in 371 cases, slower in 76.

| case | SciPy | sci-rs | ratio |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 26.8 us | 63 us | 2.35 |
| fft.dctn 512x512 | 735 us | 1.4 ms | 1.90 |
| special.erfcx 1e5 | 225 us | 386 us | 1.72 |
| fft.dct type1 1e5 | 2.23 ms | 3.7 ms | 1.66 |
| special.voigt_profile(1,0.5) 1e5 | 5.8 ms | 9.28 ms | 1.60 |
| fft.dct type2 1e6 | 5.88 ms | 8.57 ms | 1.46 |
| fftpack.shift 1e5 | 823 us | 1.19 ms | 1.45 |
| sparse.csr tocsc 1e4 | 56.8 us | 82 us | 1.44 |
| fft.dst type2 1e5 | 463 us | 668 us | 1.44 |
| special.dawsn 1e5 | 270 us | 389 us | 1.44 |
| fftpack.dst 1e5 | 467 us | 665 us | 1.42 |
| special.erfinv 1e5 | 587 us | 830 us | 1.41 |
| fft.fftn 64x64x64 | 775 us | 1.06 ms | 1.37 |
| spatial.squareform 1000 | 253 us | 344 us | 1.36 |
| linalg.solve_banded 1e5 | 961 us | 1.3 ms | 1.35 |
| sparse.csr matmul 1e4 | 405 us | 542 us | 1.34 |
| special.kv(2.5) 1e5 | 6.91 ms | 9.16 ms | 1.32 |
| sparse.csr transpose 1e4 | 62.3 us | 82.2 us | 1.32 |
| stats.gmean 1e5 | 141 us | 184 us | 1.31 |
| fftpack.rfft 1e6 | 4.7 ms | 6.12 ms | 1.30 |
| fft.fft2 1024x1024 | 2.93 ms | 3.77 ms | 1.29 |
| special.expit 1e5 | 317 us | 391 us | 1.23 |
| fft.dct 1e5 | 451 us | 554 us | 1.23 |
| special.logit 1e5 | 346 us | 420 us | 1.21 |
| fftpack.dct 1e5 | 454 us | 549 us | 1.21 |
| stats.lognorm.cdf(0.5) 1e5 | 1.24 ms | 1.5 ms | 1.21 |
| special.airy 1e5 | 16.7 ms | 20.1 ms | 1.20 |
| signal.find_peaks 1e5 | 161 us | 191 us | 1.19 |
| spatial.pdist minkowski3 1000x10 | 34.4 ms | 40.9 ms | 1.19 |
| special.iv(2.5) 1e5 | 7.73 ms | 9.18 ms | 1.19 |
| fftpack.cs_diff 1e5 | 813 us | 954 us | 1.17 |
| sparse.eigsh 2d 30x30 | 4.91 ms | 5.73 ms | 1.17 |
| fft.idct type2 1e5 | 468 us | 538 us | 1.15 |
| fft.dct type3 1e5 | 452 us | 515 us | 1.14 |
| spatial.pdist cosine 1000x10 | 808 us | 920 us | 1.14 |
| fftpack.irfft 1e5 | 414 us | 469 us | 1.13 |
| special.softmax 1e6 | 897 us | 1.01 ms | 1.13 |
| interpolate.CubicSpline construct 1e5 | 1.5 ms | 1.69 ms | 1.13 |
| spatial.procrustes 1000x3 | 58.5 us | 65.6 us | 1.12 |
| fft.rfft2 512x512 | 560 us | 627 us | 1.12 |
| cluster.linkage complete 1000 | 3.09 ms | 3.44 ms | 1.11 |
| fft.fft2 512x512 | 635 us | 706 us | 1.11 |
| fft.rfft2 256x256 | 127 us | 141 us | 1.11 |
| fft.rfft2 1024x1024 | 2.44 ms | 2.7 ms | 1.11 |
| fft.fft 1e6 | 5.33 ms | 5.85 ms | 1.10 |
| special.betainc(2,3) 1e6 | 17.9 ms | 19.5 ms | 1.09 |
| cluster.linkage ward 1000 | 3.61 ms | 3.91 ms | 1.08 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 2.88 ms | 1.08 |
| fftpack.diff 1e5 | 806 us | 873 us | 1.08 |
| sparse.diags 1e5 | 409 us | 442 us | 1.08 |
| fft.fft2 256x256 | 156 us | 168 us | 1.08 |
| interpolate.interp1d linear eval 1e6 | 1.78 ms | 1.92 ms | 1.08 |
| fftpack.tilbert 1e5 | 808 us | 869 us | 1.08 |
| special.yv(1.5) 1e5 | 9.63 ms | 10.3 ms | 1.07 |
| linalg.sqrtm 100 | 2.02 ms | 2.14 ms | 1.06 |
| special.betainc 1e5 | 1.85 ms | 1.97 ms | 1.06 |
| stats.ecdf 1e5 | 1.47 ms | 1.56 ms | 1.06 |
| special.erfi 1e5 | 587 us | 616 us | 1.05 |
| cluster.linkage average 1000 | 3.23 ms | 3.39 ms | 1.05 |
| sparse.csr matvec 1e4 | 16.5 us | 17.3 us | 1.05 |
| special.betainc(2,3) 1e3 | 18.7 us | 19.6 us | 1.05 |
| special.ndtri 1e5 | 615 us | 644 us | 1.05 |
| signal.lfilter 1e5 | 368 us | 383 us | 1.04 |
| signal.lfilter 1e6 | 3.67 ms | 3.82 ms | 1.04 |
| sparse.csgraph.breadth_first_order 1e4 | 32.2 us | 33.3 us | 1.04 |
| fftpack.rfft 1e5 | 400 us | 412 us | 1.03 |
| ndimage.label 512x512 | 623 us | 640 us | 1.03 |
| fft.fht 1e4 | 530 us | 543 us | 1.02 |
| special.erfcinv 1e5 | 793 us | 809 us | 1.02 |
| special.k0 1e5 | 2.12 ms | 2.16 ms | 1.02 |
| stats.kendalltau 2000 | 153 us | 155 us | 1.02 |
| fft.rfft 1e6 | 4.92 ms | 4.99 ms | 1.01 |
| special.k1 1e5 | 2.15 ms | 2.18 ms | 1.01 |
| special.i0e 1e5 | 1.95 ms | 1.97 ms | 1.01 |
| special.expn(2) 1e5 | 11.5 ms | 11.5 ms | 1.00 |
| ndimage.affine_transform 256x256 | 3 ms | 3.01 ms | 1.00 |
| signal.detrend 1e5 | 1.07 ms | 1.07 ms | 1.00 |
| special.i1 1e5 | 2.23 ms | 2.23 ms | 1.00 |
| fftpack.hilbert 1e5 | 809 us | 806 us | 1.00 |
| sparse.gmres 2d 100x100 | 104 ms | 103 ms | 0.99 |
| linalg.pinv 200 | 10.2 ms | 10.1 ms | 0.98 |
| special.sici 1e5 | 1.18 ms | 1.16 ms | 0.98 |
| special.softmax 1e5 | 97.3 us | 95.4 us | 0.98 |
| signal.filtfilt 1e5 | 784 us | 767 us | 0.98 |
| special.gammainc(2.5) 1e5 | 5.57 ms | 5.45 ms | 0.98 |
| fft.dct type4 1e5 | 443 us | 432 us | 0.98 |
| signal.sosfilt 1e5 | 427 us | 417 us | 0.98 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 195 us | 190 us | 0.97 |
| special.gammainc(2.5) 1e6 | 56.2 ms | 54.5 ms | 0.97 |
| special.gammaincc(2.5) 1e5 | 5.51 ms | 5.33 ms | 0.97 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.02 ms | 0.97 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 2.18 ms | 0.96 |
| signal.hilbert 1e5 | 1.24 ms | 1.19 ms | 0.96 |
| fft.ifft 1e5 | 758 us | 728 us | 0.96 |
| cluster.linkage single 1000 | 1.08 ms | 1.03 ms | 0.95 |
| linalg.solve_triangular 500 | 71.5 us | 68 us | 0.95 |
| stats.t.ppf(5) 1e5 | 16.6 ms | 15.8 ms | 0.95 |
| fft.irfft 1e5 | 436 us | 412 us | 0.94 |
| fft.dct type2 1e3 | 4.72 us | 4.46 us | 0.94 |
| special.gammaincinv(2.5) 1e5 | 26.3 ms | 24.6 ms | 0.94 |
| ndimage.map_coordinates 128x128 2e4 | 915 us | 858 us | 0.94 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.7 ms | 11.9 ms | 0.94 |
| spatial.KDTree query_pairs 2000 | 399 us | 374 us | 0.94 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 2.07 ms | 0.94 |
| special.i0 1e5 | 2.33 ms | 2.17 ms | 0.93 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.5 ms | 0.92 |
| stats.chi2.ppf(4) 1e5 | 20.6 ms | 18.9 ms | 0.92 |
| signal.oaconvolve 1e6x1e3 | 8.19 ms | 7.52 ms | 0.92 |
| stats.gamma.ppf(2.5) 1e5 | 26.7 ms | 24.5 ms | 0.92 |
| optimize.linear_sum_assignment 500 | 691 us | 633 us | 0.92 |
| stats.chi2.cdf(4) 1e5 | 3.13 ms | 2.87 ms | 0.92 |
| signal.fftconvolve 1e5x1e3 | 1.48 ms | 1.35 ms | 0.91 |
| stats.gamma.cdf(2.5) 1e5 | 6.03 ms | 5.5 ms | 0.91 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 1.2 ms | 0.91 |
| ndimage.rotate 128x128 | 912 us | 829 us | 0.91 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 439 us | 397 us | 0.91 |
| fft.fft 1e5 | 448 us | 405 us | 0.90 |
| optimize.nnls 200x100 | 13.7 us | 12.4 us | 0.90 |
| fftpack.fft 1e5 | 441 us | 397 us | 0.90 |
| cluster.linkage centroid 1000 | 4.19 ms | 3.77 ms | 0.90 |
| stats.trim_mean 1e5 | 613 us | 550 us | 0.90 |
| stats.weibull_min.cdf(1.5) 1e5 | 851 us | 759 us | 0.89 |
| special.roots_jacobi 200 | 840 us | 747 us | 0.89 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.29 ms | 4.7 ms | 0.89 |
| special.spence 1e5 | 1.02 ms | 901 us | 0.88 |
| optimize.curve_fit exp 1000 | 170 us | 149 us | 0.88 |
| optimize.isotonic_regression 1e5 | 165 us | 145 us | 0.88 |
| special.j1 1e5 | 887 us | 776 us | 0.88 |
| ndimage.binary_fill_holes 256x256 | 551 us | 482 us | 0.87 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 885 us | 0.87 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.4 ms | 28.1 ms | 0.87 |
| special.j0 1e5 | 888 us | 767 us | 0.86 |
| linalg.polar 200 | 11.4 ms | 9.86 ms | 0.86 |
| sparse.bicgstab 2d 100x100 | 10.6 ms | 9.11 ms | 0.86 |
| special.betaincinv(2,3) 1e5 | 34.8 ms | 29.9 ms | 0.86 |
| special.loggamma 1e5 | 701 us | 602 us | 0.86 |
| special.gammaln 1e6 | 6.8 ms | 5.82 ms | 0.86 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.12 ms | 0.86 |
| special.gammaln 1e5 | 678 us | 580 us | 0.86 |
| cluster.linkage ward 300 | 374 us | 319 us | 0.85 |
| interpolate.pchip construct 1e5 | 896 us | 763 us | 0.85 |
| fft.fft 10007 | 329 us | 280 us | 0.85 |
| signal.spectrogram 1e5 | 524 us | 445 us | 0.85 |
| cluster.kmeans 1e4 | 2.4 ms | 2.04 ms | 0.85 |
| linalg.eig 50 | 236 us | 201 us | 0.85 |
| special.log_softmax 1e5 | 91.8 us | 77.8 us | 0.85 |
| fft.rfft 1e5 | 427 us | 361 us | 0.85 |
| sparse.coo tocsr 8e4 | 281 us | 237 us | 0.84 |
| stats.beta.ppf(2,3) 1e5 | 35.4 ms | 29.9 ms | 0.84 |
| special.gamma 1e5 | 492 us | 414 us | 0.84 |
| special.ndtr 1e5 | 765 us | 642 us | 0.84 |
| signal.resample 1e5 | 685 us | 574 us | 0.84 |
| linalg.eigh 200 | 9.06 ms | 7.55 ms | 0.83 |
| special.erf 1e5 | 737 us | 615 us | 0.83 |
| special.erf 1e6 | 7.35 ms | 6.13 ms | 0.83 |
| sparse.svds 2d 30x30 | 7.4 ms | 6.17 ms | 0.83 |
| linalg.svd 50 | 250 us | 208 us | 0.83 |
| ndimage.median_filter 128x128 k3 | 215 us | 179 us | 0.83 |
| sparse.minres 2d 100x100 | 6.98 ms | 5.76 ms | 0.82 |
| special.ellipe 1e5 | 717 us | 591 us | 0.82 |
| linalg.eigvalsh 200 | 1.49 ms | 1.22 ms | 0.82 |
| special.y1 1e5 | 1.16 ms | 951 us | 0.82 |
| signal.remez 101 | 151 us | 122 us | 0.81 |
| stats.t.pdf(5) 1e5 | 2.47 ms | 2 ms | 0.81 |
| interpolate.akima construct 1e5 | 1.02 ms | 826 us | 0.81 |
| linalg.solve_toeplitz 5000 | 22.1 ms | 17.8 ms | 0.81 |
| linalg.norm 500 | 119 us | 95.4 us | 0.80 |
| special.erfc 1e5 | 691 us | 552 us | 0.80 |
| linalg.solve_toeplitz 1000 | 894 us | 707 us | 0.79 |
| optimize.linear_sum_assignment 100 | 34.6 us | 27.2 us | 0.79 |
| sparse.cg 2d 100x100 | 7.31 ms | 5.74 ms | 0.79 |
| special.y0 1e5 | 1.18 ms | 923 us | 0.78 |
| special.gammaln 1e3 | 7.5 us | 5.87 us | 0.78 |
| special.roots_hermite 100 | 135 us | 105 us | 0.78 |
| linalg.solve_sylvester 100 | 4.42 ms | 3.39 ms | 0.77 |
| stats.yeojohnson 1e4 | 2.33 ms | 1.78 ms | 0.77 |
| special.erf 1e3 | 7.99 us | 6.1 us | 0.76 |
| special.gamma 1e3 | 5.59 us | 4.24 us | 0.76 |
| signal.wiener 1e4 | 64.8 us | 49.1 us | 0.76 |
| special.psi 1e5 | 676 us | 512 us | 0.76 |
| signal.medfilt 1e5 | 710 us | 537 us | 0.76 |
| special.ellipk 1e5 | 801 us | 601 us | 0.75 |
| linalg.sqrtm 200 | 16.8 ms | 12.5 ms | 0.74 |
| spatial.pdist correlation 1000x10 | 826 us | 613 us | 0.74 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 1.31 ms | 0.74 |
| ndimage.median_filter 256x256 k5 | 1.86 ms | 1.38 ms | 0.74 |
| signal.fftconvolve 1e3x1e2 | 25.9 us | 19.2 us | 0.74 |
| spatial.KDTree query 1e4 of 1e4 | 8.12 ms | 5.98 ms | 0.74 |
| sparse.kron 100 | 209 us | 154 us | 0.74 |
| ndimage.rank_filter 256x256 | 1.87 ms | 1.38 ms | 0.73 |
| linalg.eigvalsh 500 | 18.3 ms | 13.4 ms | 0.73 |
| linalg.inv 50 | 41.3 us | 30 us | 0.73 |
| cluster.cophenet 500 | 166 us | 120 us | 0.72 |
| special.log_ndtr 1e5 | 1.24 ms | 891 us | 0.72 |
| linalg.eigh 500 | 86.4 ms | 61.8 ms | 0.72 |
| ndimage.median_filter 512x512 k3 | 3.53 ms | 2.52 ms | 0.71 |
| linalg.solve_continuous_lyapunov 100 | 2.9 ms | 2.06 ms | 0.71 |
| spatial.KDTree query 300 of 3000 | 287 us | 204 us | 0.71 |
| linalg.solve_banded 1e3 | 18.2 us | 12.9 us | 0.71 |
| optimize.lsq_linear 200x100 | 962 us | 675 us | 0.70 |
| linalg.cholesky 200 | 333 us | 233 us | 0.70 |
| stats.energy_distance 1e5 | 17.9 ms | 12.5 ms | 0.70 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.4 ms | 0.70 |
| special.jn_zeros 200 | 1.62 ms | 1.12 ms | 0.69 |
| cluster.whiten 1e5 | 2.27 ms | 1.57 ms | 0.69 |
| signal.decimate 1e5 | 1.3 ms | 897 us | 0.69 |
| ndimage.distance_transform_edt 128x128 | 286 us | 194 us | 0.68 |
| cluster.fcluster maxclust 500 | 58.1 us | 39.2 us | 0.67 |
| fft.fft 1e3 | 4.37 us | 2.94 us | 0.67 |
| stats.norm.ppf 1e5 | 1.07 ms | 719 us | 0.67 |
| signal.lfilter 1e3 | 5.87 us | 3.93 us | 0.67 |
| linalg.svdvals 200 | 3.67 ms | 2.44 ms | 0.66 |
| special.fresnel 1e5 | 2.52 ms | 1.67 ms | 0.66 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.93 ms | 3.92 ms | 0.66 |
| special.exp1 1e5 | 16.6 ms | 10.8 ms | 0.66 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.12 ms | 0.66 |
| special.roots_legendre 1000 | 13.6 ms | 8.91 ms | 0.66 |
| ndimage.shift 256x256 | 2.6 ms | 1.7 ms | 0.66 |
| special.roots_laguerre 500 | 3.31 ms | 2.16 ms | 0.65 |
| stats.norm.sf 1e5 | 1.11 ms | 700 us | 0.63 |
| special.roots_legendre 100 | 171 us | 107 us | 0.63 |
| fft.rfft 1e3 | 4.34 us | 2.69 us | 0.62 |
| stats.mannwhitneyu 1e5 | 12.3 ms | 7.55 ms | 0.62 |
| special.roots_laguerre 100 | 159 us | 97.7 us | 0.62 |
| signal.resample_poly 1e4 | 126 us | 76.8 us | 0.61 |
| linalg.eigvals 200 | 7.02 ms | 4.27 ms | 0.61 |
| sparse.spsolve 2d 60x60 | 3.41 ms | 2.07 ms | 0.61 |
| special.expi 1e5 | 8.25 ms | 5.01 ms | 0.61 |
| stats.norm.pdf 1e5 | 525 us | 316 us | 0.60 |
| linalg.logm 100 | 10.5 ms | 6.2 ms | 0.59 |
| signal.convolve2d 512x512 | 7.19 ms | 4.22 ms | 0.59 |
| stats.tukey_hsd 1e3 | 25 ms | 14.6 ms | 0.58 |
| stats.iqr 1e5 | 446 us | 259 us | 0.58 |
| integrate.simpson 1e6 | 437 us | 254 us | 0.58 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 413 ms | 239 ms | 0.58 |
| stats.siegelslopes 1e3 | 5.77 ms | 3.29 ms | 0.57 |
| sparse.csgraph.dijkstra all 1000 | 81 ms | 45.5 ms | 0.56 |
| stats.laplace.pdf 1e5 | 493 us | 276 us | 0.56 |
| linalg.solve_discrete_lyapunov 100 | 4.5 ms | 2.51 ms | 0.56 |
| signal.upfirdn 1e4 | 51 us | 28.2 us | 0.55 |
| signal.convolve2d 128x128 | 467 us | 258 us | 0.55 |
| cluster.vq 1e5 | 1.97 ms | 1.08 ms | 0.54 |
| stats.norm.cdf 1e5 | 1.11 ms | 604 us | 0.54 |
| linalg.norm 200 | 20 us | 10.8 us | 0.54 |
| stats.sigmaclip 1e5 | 118 us | 63.6 us | 0.54 |
| stats.expon.ppf 1e5 | 766 us | 413 us | 0.54 |
| ndimage.sum_labels 256x256 | 193 us | 104 us | 0.54 |
| stats.pearsonr 1e5 | 351 us | 187 us | 0.53 |
| special.zetac 1e5 | 1.21 ms | 640 us | 0.53 |
| special.zeta 1e5 | 1.23 ms | 646 us | 0.52 |
| interpolate.splrep 1000 | 66.3 us | 34.8 us | 0.52 |
| special.beta(2.5) 1e5 | 2.45 ms | 1.28 ms | 0.52 |
| sparse.csgraph.johnson 300 | 7.31 ms | 3.82 ms | 0.52 |
| ndimage.gaussian_filter 128x128 | 147 us | 76.8 us | 0.52 |
| interpolate.make_interp_spline 1000 | 66.8 us | 34.8 us | 0.52 |
| stats.norm.cdf 1e6 | 13.8 ms | 7.01 ms | 0.51 |
| linalg.eig 200 | 15.1 ms | 7.61 ms | 0.50 |
| signal.medfilt2d 256x256 | 2.87 ms | 1.43 ms | 0.50 |
| linalg.lstsq 400x200 | 7.74 ms | 3.85 ms | 0.50 |
| signal.freqz 8192 | 147 us | 73.2 us | 0.50 |
| linalg.solve pos 200 | 448 us | 221 us | 0.49 |
| linalg.expm 50 | 384 us | 189 us | 0.49 |
| signal.sosfreqz 8192 | 597 us | 293 us | 0.49 |
| linalg.null_space 200 | 8.02 ms | 3.94 ms | 0.49 |
| linalg.svd 200 | 7.96 ms | 3.89 ms | 0.49 |
| linalg.svdvals 500 | 45.9 ms | 22.2 ms | 0.48 |
| linalg.solve 50 | 30.2 us | 14.6 us | 0.48 |
| integrate.trapezoid 1e6 | 507 us | 245 us | 0.48 |
| spatial.KDTree build 1e4 | 1.33 ms | 640 us | 0.48 |
| interpolate.CubicSpline eval 1e6 | 4.06 ms | 1.94 ms | 0.48 |
| cluster.optimal_leaf_ordering 200 | 5.61 ms | 2.65 ms | 0.47 |
| sparse.reverse_cuthill_mckee 1e4 | 155 us | 72.2 us | 0.47 |
| interpolate.CubicSpline 2000 eval 1e5 | 513 us | 236 us | 0.46 |
| linalg.sinm 100 | 11.1 ms | 5.03 ms | 0.45 |
| stats.kruskal 1e4 | 1.61 ms | 727 us | 0.45 |
| stats.logistic.cdf 1e5 | 745 us | 335 us | 0.45 |
| integrate.romb 65537 | 67.4 us | 30 us | 0.45 |
| special.stdtr(5) 1e5 | 7.33 ms | 3.26 ms | 0.44 |
| linalg.schur 200 | 12.8 ms | 5.68 ms | 0.44 |
| stats.binned_statistic 1e5 | 954 us | 417 us | 0.44 |
| linalg.cholesky 500 | 4.54 ms | 1.98 ms | 0.44 |
| linalg.svd 500 | 107 ms | 46.6 ms | 0.43 |
| stats.linregress 1e5 | 339 us | 147 us | 0.43 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.04 ms | 1.3 ms | 0.43 |
| stats.ks_2samp 1e5 | 20.4 ms | 8.7 ms | 0.43 |
| ndimage.gaussian_filter1d 512x512 | 1.06 ms | 448 us | 0.42 |
| linalg.expm 500 | 419 ms | 177 ms | 0.42 |
| linalg.hessenberg 200 | 4.5 ms | 1.88 ms | 0.42 |
| stats.ranksums 1e5 | 11.6 ms | 4.86 ms | 0.42 |
| stats.rankdata 1e5 | 5.27 ms | 2.2 ms | 0.42 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.71 ms | 1.11 ms | 0.41 |
| spatial.KDTree count_neighbors 2000 | 742 us | 298 us | 0.40 |
| spatial.ConvexHull 1e5 | 7.12 ms | 2.81 ms | 0.40 |
| stats.t.cdf(5) 1e5 | 9.79 ms | 3.86 ms | 0.39 |
| signal.firwin 1001 | 59.3 us | 23.4 us | 0.39 |
| integrate.trapezoid 1e5 | 59.6 us | 23.4 us | 0.39 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 428 us | 0.38 |
| spatial.cdist cityblock 1000x800 | 1.2 ms | 458 us | 0.38 |
| sparse.csgraph.floyd_warshall 300 | 9.49 ms | 3.61 ms | 0.38 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.32 ms | 502 us | 0.38 |
| stats.spearmanr 1e5 | 12.1 ms | 4.6 ms | 0.38 |
| ndimage.gaussian_laplace 256x256 | 1.28 ms | 479 us | 0.37 |
| spatial.pdist sqeuclidean 1000x10 | 772 us | 289 us | 0.37 |
| spatial.pdist cityblock 1000x10 | 764 us | 286 us | 0.37 |
| linalg.qr 200 | 2.69 ms | 998 us | 0.37 |
| stats.gaussian_kde 500x2 | 1.21 ms | 443 us | 0.36 |
| interpolate.BarycentricInterpolator 200 | 5.82 ms | 2.1 ms | 0.36 |
| linalg.expm 200 | 27.3 ms | 9.88 ms | 0.36 |
| stats.median_abs_deviation 1e5 | 890 us | 322 us | 0.36 |
| sparse.cg tridiagonal 2000 | 235 us | 83.8 us | 0.36 |
| special.jv 1e5 | 31.8 ms | 11.2 ms | 0.35 |
| interpolate.BSpline eval 1e5 | 2.59 ms | 914 us | 0.35 |
| ndimage.correlate 256x256 | 433 us | 152 us | 0.35 |
| ndimage.convolve 256x256 | 437 us | 152 us | 0.35 |
| interpolate.splev 1e5 | 2.57 ms | 887 us | 0.35 |
| special.jv(2.5) 1e3 | 321 us | 111 us | 0.35 |
| stats.mood 1e4 | 1.01 ms | 330 us | 0.33 |
| linalg.det 200 | 661 us | 215 us | 0.33 |
| special.logsumexp 1e5 | 210 us | 67.9 us | 0.32 |
| linalg.qr 500 | 44.7 ms | 14.4 ms | 0.32 |
| linalg.lu_factor 200 | 661 us | 212 us | 0.32 |
| stats.shapiro 4000 | 168 us | 52.6 us | 0.31 |
| stats.ks_1samp 1e5 | 5.34 ms | 1.6 ms | 0.30 |
| integrate.simpson 1e5 | 79.9 us | 24 us | 0.30 |
| linalg.solve pos 500 | 6.45 ms | 1.93 ms | 0.30 |
| stats.hmean 1e5 | 163 us | 48.8 us | 0.30 |
| integrate.cumulative_trapezoid 1e6 | 2.71 ms | 802 us | 0.30 |
| stats.zscore 1e6 | 1.55 ms | 452 us | 0.29 |
| signal.correlate 1e4x1e2 | 257 us | 74.2 us | 0.29 |
| stats.norm.cdf 1e3 | 24.5 us | 7.03 us | 0.29 |
| ndimage.white_tophat 256x256 | 913 us | 260 us | 0.29 |
| stats.gaussian_kde 1000 | 4.49 ms | 1.28 ms | 0.28 |
| spatial.cdist euclidean 500x400 | 283 us | 80.1 us | 0.28 |
| spatial.Delaunay 2000 | 2.49 ms | 696 us | 0.28 |
| signal.convolve 1e4x1e2 | 257 us | 71.4 us | 0.28 |
| spatial.pdist chebyshev 1000x10 | 1.46 ms | 396 us | 0.27 |
| spatial.pdist euclidean 2000x3 | 2.78 ms | 754 us | 0.27 |
| stats.theilslopes 1e3 | 32.6 ms | 8.81 ms | 0.27 |
| ndimage.correlate1d 512x512 | 585 us | 158 us | 0.27 |
| ndimage.grey_opening 256x256 | 903 us | 240 us | 0.27 |
| signal.welch 1e6 | 23.1 ms | 6.13 ms | 0.27 |
| ndimage.grey_erosion 256x256 | 454 us | 120 us | 0.26 |
| spatial.pdist 500x3 | 184 us | 48.2 us | 0.26 |
| linalg.inv 200 | 2.07 ms | 535 us | 0.26 |
| linalg.solve 200 | 834 us | 215 us | 0.26 |
| signal.savgol_filter 1e5 | 482 us | 122 us | 0.25 |
| spatial.ConvexHull 1e4 | 741 us | 186 us | 0.25 |
| sparse.spsolve 2d 30x30 | 711 us | 178 us | 0.25 |
| spatial.Voronoi 1000 | 2.31 ms | 576 us | 0.25 |
| sparse.splu 2d 30x30 | 717 us | 177 us | 0.25 |
| ndimage.morphological_gradient 256x256 | 872 us | 211 us | 0.24 |
| linalg.inv 500 | 27.3 ms | 6.41 ms | 0.23 |
| integrate.cumulative_trapezoid 1e5 | 276 us | 64.5 us | 0.23 |
| ndimage.spline_filter 256x256 | 688 us | 159 us | 0.23 |
| special.roots_hermite 500 | 1.08 ms | 248 us | 0.23 |
| stats.boxcox 1e4 | 5.69 ms | 1.31 ms | 0.23 |
| stats.zscore 1e5 | 199 us | 45.6 us | 0.23 |
| ndimage.gaussian_filter 1024x1024 | 14.1 ms | 3.16 ms | 0.22 |
| linalg.det 500 | 8.97 ms | 2.01 ms | 0.22 |
| ndimage.gaussian_filter 512x512 | 3.58 ms | 797 us | 0.22 |
| linalg.lu_factor 500 | 8.97 ms | 1.99 ms | 0.22 |
| ndimage.maximum_filter 512x512 | 2.12 ms | 464 us | 0.22 |
| spatial.distance_matrix 500x400 | 3.01 ms | 648 us | 0.22 |
| optimize.least_squares exp 1000 | 489 us | 104 us | 0.21 |
| linalg.solve 500 | 9.64 ms | 2.01 ms | 0.21 |
| ndimage.minimum_filter 512x512 | 2.22 ms | 448 us | 0.20 |
| stats.levene 1e4 | 320 us | 62.2 us | 0.19 |
| optimize.root hybr 50 | 573 us | 104 us | 0.18 |
| stats.ttest_rel 1e5 | 266 us | 45.7 us | 0.17 |
| stats.sem 1e5 | 136 us | 21.8 us | 0.16 |
| special.logsumexp 1e6 | 4.45 ms | 707 us | 0.16 |
| differentiate.hessian 4 | 7.49 ms | 1.14 ms | 0.15 |
| stats.norm.logpdf 1e5 | 519 us | 77.3 us | 0.15 |
| ndimage.laplace 512x512 | 2.25 ms | 335 us | 0.15 |
| ndimage.binary_dilation 512x512 | 646 us | 95.4 us | 0.15 |
| stats.variation 1e5 | 186 us | 26.4 us | 0.14 |
| interpolate.make_smoothing_spline 300 | 1.46 ms | 204 us | 0.14 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 1.67 ms | 0.14 |
| stats.ttest_ind welch 1e5 | 433 us | 59.4 us | 0.14 |
| stats.ttest_ind 1e5 | 431 us | 59.1 us | 0.14 |
| spatial.Delaunay 200 | 236 us | 32.3 us | 0.14 |
| sparse.spsolve tridiagonal 2000 | 246 us | 32.6 us | 0.13 |
| interpolate.griddata linear 2000 eval 1e4 | 12.1 ms | 1.59 ms | 0.13 |
| optimize.direct rosen 2 | 3.73 ms | 488 us | 0.13 |
| stats.shapiro 1e3 | 93 us | 12.1 us | 0.13 |
| ndimage.binary_erosion 512x512 | 729 us | 94.6 us | 0.13 |
| stats.f_oneway 1e4 | 196 us | 25.2 us | 0.13 |
| signal.welch 2e4 | 1.27 ms | 161 us | 0.13 |
| ndimage.uniform_filter 1024x1024 | 10.6 ms | 1.34 ms | 0.13 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 270 us | 0.12 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 246 us | 0.11 |
| ndimage.binary_opening 512x512 | 1.78 ms | 191 us | 0.11 |
| ndimage.prewitt 512x512 | 1.87 ms | 193 us | 0.10 |
| ndimage.uniform_filter 512x512 | 2.66 ms | 273 us | 0.10 |
| signal.coherence 1e5 | 24.2 ms | 2.44 ms | 0.10 |
| stats.ttest_1samp 1e5 | 265 us | 26.5 us | 0.10 |
| signal.periodogram 1e5 | 5.01 ms | 494 us | 0.10 |
| stats.wilcoxon 1e3 | 208 us | 19.4 us | 0.09 |
| ndimage.sobel 512x512 | 2.01 ms | 186 us | 0.09 |
| integrate.odeint 200 | 2.57 ms | 230 us | 0.09 |
| integrate.fixed_quad 100 | 8.84 us | 784 ns | 0.09 |
| signal.firwin 101 | 29.5 us | 2.39 us | 0.08 |
| stats.skew 1e6 | 35.2 ms | 2.47 ms | 0.07 |
| signal.csd 1e5 | 12.1 ms | 814 us | 0.07 |
| differentiate.jacobian 5 | 486 us | 30.6 us | 0.06 |
| integrate.quad oscillatory | 332 us | 15.3 us | 0.05 |
| integrate.quad sin | 248 us | 11.3 us | 0.05 |
| optimize.root hybr 10 | 157 us | 6.59 us | 0.04 |
| optimize.BFGS rosen_der 10 | 1.47 ms | 52.5 us | 0.04 |
| integrate.dblquad exp | 143 us | 4.8 us | 0.03 |
| stats.describe 1e5 | 7.44 ms | 222 us | 0.03 |
| integrate.tanhsinh exp | 493 us | 14 us | 0.03 |
| stats.skew 1e5 | 3.64 ms | 99.4 us | 0.03 |
| stats.normaltest 1e5 | 7.24 ms | 187 us | 0.03 |
| cluster.leaves_list 500 | 62.2 us | 1.58 us | 0.03 |
| stats.bartlett 1e4 | 221 us | 4.94 us | 0.02 |
| stats.kurtosis 1e5 | 3.64 ms | 75.3 us | 0.02 |
| stats.jarque_bera 1e5 | 7.2 ms | 126 us | 0.02 |
| integrate.solve_ivp Radau vdp | 43.5 ms | 692 us | 0.02 |
| optimize.brenth | 5.52 us | 85 ns | 0.02 |
| optimize.linprog 100x200 | 5.69 ms | 84.5 us | 0.01 |
| optimize.brentq | 5.66 us | 84 ns | 0.01 |
| optimize.bisect | 26.1 us | 380 ns | 0.01 |
| signal.bessel sos order 8 | 716 us | 9.16 us | 0.01 |
| integrate.solve_ivp DOP853 | 22.7 ms | 289 us | 0.01 |
| optimize.ridder | 8.11 us | 98 ns | 0.01 |
| integrate.solve_ivp RK45 | 23.6 ms | 283 us | 0.01 |
| integrate.solve_ivp RK23 | 50.9 ms | 594 us | 0.01 |
| optimize.BFGS rosen 10 | 5.59 ms | 60.3 us | 0.01 |
| special.struve(1.5) 1e5 | 391 ms | 3.55 ms | 0.01 |
| optimize.Nelder-Mead rosen 5 | 2.35 ms | 19.8 us | 0.01 |
| integrate.solve_ivp BDF vdp | 32.6 ms | 266 us | 0.01 |
| optimize.fminbound | 31.6 us | 245 ns | 0.01 |
| optimize.linprog 30x50 | 1.04 ms | 7.8 us | 0.01 |
| integrate.quad_vec 3 | 212 us | 1.47 us | 0.01 |
| signal.ellip sos order 8 | 287 us | 1.95 us | 0.01 |
| optimize.minimize_scalar brent | 22.7 us | 153 ns | 0.01 |
| signal.butter bandpass sos order 4 | 247 us | 1.51 us | 0.01 |
| optimize.L-BFGS-B rosen 10 | 3.71 ms | 19.2 us | 0.01 |
| signal.cheby1 sos order 8 | 240 us | 1.19 us | 0.00 |
| signal.cheby2 sos order 8 | 258 us | 1.23 us | 0.00 |
| signal.butter sos order 8 | 235 us | 1.06 us | 0.00 |
| signal.butter ba order 8 | 71.5 us | 292 ns | 0.00 |
| differentiate.derivative sin 1 | 294 us | 826 ns | 0.00 |
| optimize.CG rosen 10 | 38.7 ms | 95.9 us | 0.00 |
| optimize.Powell rosen 5 | 7.74 ms | 17.6 us | 0.00 |
| optimize.newton | 26.3 us | 55 ns | 0.00 |
