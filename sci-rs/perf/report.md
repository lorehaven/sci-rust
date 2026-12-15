447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **2.59**; sci-rs is faster in 371 cases, slower in 76.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 26.8 us | 63 us | 0.43 |
| fft.dctn 512x512 | 735 us | 1.4 ms | 0.53 |
| special.erfcx 1e5 | 225 us | 386 us | 0.58 |
| fft.dct type1 1e5 | 2.23 ms | 3.7 ms | 0.60 |
| special.voigt_profile(1,0.5) 1e5 | 5.8 ms | 9.28 ms | 0.63 |
| fft.dct type2 1e6 | 5.88 ms | 8.57 ms | 0.69 |
| fftpack.shift 1e5 | 823 us | 1.19 ms | 0.69 |
| sparse.csr tocsc 1e4 | 56.8 us | 82 us | 0.69 |
| fft.dst type2 1e5 | 463 us | 668 us | 0.69 |
| special.dawsn 1e5 | 270 us | 389 us | 0.70 |
| fftpack.dst 1e5 | 467 us | 665 us | 0.70 |
| special.erfinv 1e5 | 587 us | 830 us | 0.71 |
| fft.fftn 64x64x64 | 775 us | 1.06 ms | 0.73 |
| spatial.squareform 1000 | 253 us | 344 us | 0.73 |
| linalg.solve_banded 1e5 | 961 us | 1.3 ms | 0.74 |
| sparse.csr matmul 1e4 | 405 us | 542 us | 0.75 |
| special.kv(2.5) 1e5 | 6.91 ms | 9.16 ms | 0.75 |
| sparse.csr transpose 1e4 | 62.3 us | 82.2 us | 0.76 |
| stats.gmean 1e5 | 141 us | 184 us | 0.77 |
| fftpack.rfft 1e6 | 4.7 ms | 6.12 ms | 0.77 |
| fft.fft2 1024x1024 | 2.93 ms | 3.77 ms | 0.78 |
| special.expit 1e5 | 317 us | 391 us | 0.81 |
| fft.dct 1e5 | 451 us | 554 us | 0.81 |
| special.logit 1e5 | 346 us | 420 us | 0.82 |
| fftpack.dct 1e5 | 454 us | 549 us | 0.83 |
| stats.lognorm.cdf(0.5) 1e5 | 1.24 ms | 1.5 ms | 0.83 |
| special.airy 1e5 | 16.7 ms | 20.1 ms | 0.83 |
| signal.find_peaks 1e5 | 161 us | 191 us | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.4 ms | 40.9 ms | 0.84 |
| special.iv(2.5) 1e5 | 7.73 ms | 9.18 ms | 0.84 |
| fftpack.cs_diff 1e5 | 813 us | 954 us | 0.85 |
| sparse.eigsh 2d 30x30 | 4.91 ms | 5.73 ms | 0.86 |
| fft.idct type2 1e5 | 468 us | 538 us | 0.87 |
| fft.dct type3 1e5 | 452 us | 515 us | 0.88 |
| spatial.pdist cosine 1000x10 | 808 us | 920 us | 0.88 |
| fftpack.irfft 1e5 | 414 us | 469 us | 0.88 |
| special.softmax 1e6 | 897 us | 1.01 ms | 0.88 |
| interpolate.CubicSpline construct 1e5 | 1.5 ms | 1.69 ms | 0.89 |
| spatial.procrustes 1000x3 | 58.5 us | 65.6 us | 0.89 |
| fft.rfft2 512x512 | 560 us | 627 us | 0.89 |
| cluster.linkage complete 1000 | 3.09 ms | 3.44 ms | 0.90 |
| fft.fft2 512x512 | 635 us | 706 us | 0.90 |
| fft.rfft2 256x256 | 127 us | 141 us | 0.90 |
| fft.rfft2 1024x1024 | 2.44 ms | 2.7 ms | 0.90 |
| fft.fft 1e6 | 5.33 ms | 5.85 ms | 0.91 |
| special.betainc(2,3) 1e6 | 17.9 ms | 19.5 ms | 0.92 |
| cluster.linkage ward 1000 | 3.61 ms | 3.91 ms | 0.92 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 2.88 ms | 0.92 |
| fftpack.diff 1e5 | 806 us | 873 us | 0.92 |
| sparse.diags 1e5 | 409 us | 442 us | 0.93 |
| fft.fft2 256x256 | 156 us | 168 us | 0.93 |
| interpolate.interp1d linear eval 1e6 | 1.78 ms | 1.92 ms | 0.93 |
| fftpack.tilbert 1e5 | 808 us | 869 us | 0.93 |
| special.yv(1.5) 1e5 | 9.63 ms | 10.3 ms | 0.93 |
| linalg.sqrtm 100 | 2.02 ms | 2.14 ms | 0.94 |
| special.betainc 1e5 | 1.85 ms | 1.97 ms | 0.94 |
| stats.ecdf 1e5 | 1.47 ms | 1.56 ms | 0.94 |
| special.erfi 1e5 | 587 us | 616 us | 0.95 |
| cluster.linkage average 1000 | 3.23 ms | 3.39 ms | 0.95 |
| sparse.csr matvec 1e4 | 16.5 us | 17.3 us | 0.95 |
| special.betainc(2,3) 1e3 | 18.7 us | 19.6 us | 0.95 |
| special.ndtri 1e5 | 615 us | 644 us | 0.95 |
| signal.lfilter 1e5 | 368 us | 383 us | 0.96 |
| signal.lfilter 1e6 | 3.67 ms | 3.82 ms | 0.96 |
| sparse.csgraph.breadth_first_order 1e4 | 32.2 us | 33.3 us | 0.96 |
| fftpack.rfft 1e5 | 400 us | 412 us | 0.97 |
| ndimage.label 512x512 | 623 us | 640 us | 0.97 |
| fft.fht 1e4 | 530 us | 543 us | 0.98 |
| special.erfcinv 1e5 | 793 us | 809 us | 0.98 |
| special.k0 1e5 | 2.12 ms | 2.16 ms | 0.98 |
| stats.kendalltau 2000 | 153 us | 155 us | 0.99 |
| fft.rfft 1e6 | 4.92 ms | 4.99 ms | 0.99 |
| special.k1 1e5 | 2.15 ms | 2.18 ms | 0.99 |
| special.i0e 1e5 | 1.95 ms | 1.97 ms | 0.99 |
| special.expn(2) 1e5 | 11.5 ms | 11.5 ms | 1.00 |
| ndimage.affine_transform 256x256 | 3 ms | 3.01 ms | 1.00 |
| signal.detrend 1e5 | 1.07 ms | 1.07 ms | 1.00 |
| special.i1 1e5 | 2.23 ms | 2.23 ms | 1.00 |
| fftpack.hilbert 1e5 | 809 us | 806 us | 1.00 |
| sparse.gmres 2d 100x100 | 104 ms | 103 ms | 1.01 |
| linalg.pinv 200 | 10.2 ms | 10.1 ms | 1.02 |
| special.sici 1e5 | 1.18 ms | 1.16 ms | 1.02 |
| special.softmax 1e5 | 97.3 us | 95.4 us | 1.02 |
| signal.filtfilt 1e5 | 784 us | 767 us | 1.02 |
| special.gammainc(2.5) 1e5 | 5.57 ms | 5.45 ms | 1.02 |
| fft.dct type4 1e5 | 443 us | 432 us | 1.02 |
| signal.sosfilt 1e5 | 427 us | 417 us | 1.03 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 195 us | 190 us | 1.03 |
| special.gammainc(2.5) 1e6 | 56.2 ms | 54.5 ms | 1.03 |
| special.gammaincc(2.5) 1e5 | 5.51 ms | 5.33 ms | 1.03 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.02 ms | 1.03 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 2.18 ms | 1.04 |
| signal.hilbert 1e5 | 1.24 ms | 1.19 ms | 1.04 |
| fft.ifft 1e5 | 758 us | 728 us | 1.04 |
| cluster.linkage single 1000 | 1.08 ms | 1.03 ms | 1.05 |
| linalg.solve_triangular 500 | 71.5 us | 68 us | 1.05 |
| stats.t.ppf(5) 1e5 | 16.6 ms | 15.8 ms | 1.05 |
| fft.irfft 1e5 | 436 us | 412 us | 1.06 |
| fft.dct type2 1e3 | 4.72 us | 4.46 us | 1.06 |
| special.gammaincinv(2.5) 1e5 | 26.3 ms | 24.6 ms | 1.07 |
| ndimage.map_coordinates 128x128 2e4 | 915 us | 858 us | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.7 ms | 11.9 ms | 1.07 |
| spatial.KDTree query_pairs 2000 | 399 us | 374 us | 1.07 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 2.07 ms | 1.07 |
| special.i0 1e5 | 2.33 ms | 2.17 ms | 1.07 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.5 ms | 1.08 |
| stats.chi2.ppf(4) 1e5 | 20.6 ms | 18.9 ms | 1.09 |
| signal.oaconvolve 1e6x1e3 | 8.19 ms | 7.52 ms | 1.09 |
| stats.gamma.ppf(2.5) 1e5 | 26.7 ms | 24.5 ms | 1.09 |
| optimize.linear_sum_assignment 500 | 691 us | 633 us | 1.09 |
| stats.chi2.cdf(4) 1e5 | 3.13 ms | 2.87 ms | 1.09 |
| signal.fftconvolve 1e5x1e3 | 1.48 ms | 1.35 ms | 1.09 |
| stats.gamma.cdf(2.5) 1e5 | 6.03 ms | 5.5 ms | 1.10 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 1.2 ms | 1.10 |
| ndimage.rotate 128x128 | 912 us | 829 us | 1.10 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 439 us | 397 us | 1.10 |
| fft.fft 1e5 | 448 us | 405 us | 1.11 |
| optimize.nnls 200x100 | 13.7 us | 12.4 us | 1.11 |
| fftpack.fft 1e5 | 441 us | 397 us | 1.11 |
| cluster.linkage centroid 1000 | 4.19 ms | 3.77 ms | 1.11 |
| stats.trim_mean 1e5 | 613 us | 550 us | 1.12 |
| stats.weibull_min.cdf(1.5) 1e5 | 851 us | 759 us | 1.12 |
| special.roots_jacobi 200 | 840 us | 747 us | 1.12 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.29 ms | 4.7 ms | 1.13 |
| special.spence 1e5 | 1.02 ms | 901 us | 1.13 |
| optimize.curve_fit exp 1000 | 170 us | 149 us | 1.14 |
| optimize.isotonic_regression 1e5 | 165 us | 145 us | 1.14 |
| special.j1 1e5 | 887 us | 776 us | 1.14 |
| ndimage.binary_fill_holes 256x256 | 551 us | 482 us | 1.14 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 885 us | 1.15 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.4 ms | 28.1 ms | 1.15 |
| special.j0 1e5 | 888 us | 767 us | 1.16 |
| linalg.polar 200 | 11.4 ms | 9.86 ms | 1.16 |
| sparse.bicgstab 2d 100x100 | 10.6 ms | 9.11 ms | 1.16 |
| special.betaincinv(2,3) 1e5 | 34.8 ms | 29.9 ms | 1.16 |
| special.loggamma 1e5 | 701 us | 602 us | 1.17 |
| special.gammaln 1e6 | 6.8 ms | 5.82 ms | 1.17 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.12 ms | 1.17 |
| special.gammaln 1e5 | 678 us | 580 us | 1.17 |
| cluster.linkage ward 300 | 374 us | 319 us | 1.17 |
| interpolate.pchip construct 1e5 | 896 us | 763 us | 1.17 |
| fft.fft 10007 | 329 us | 280 us | 1.17 |
| signal.spectrogram 1e5 | 524 us | 445 us | 1.18 |
| cluster.kmeans 1e4 | 2.4 ms | 2.04 ms | 1.18 |
| linalg.eig 50 | 236 us | 201 us | 1.18 |
| special.log_softmax 1e5 | 91.8 us | 77.8 us | 1.18 |
| fft.rfft 1e5 | 427 us | 361 us | 1.18 |
| sparse.coo tocsr 8e4 | 281 us | 237 us | 1.18 |
| stats.beta.ppf(2,3) 1e5 | 35.4 ms | 29.9 ms | 1.19 |
| special.gamma 1e5 | 492 us | 414 us | 1.19 |
| special.ndtr 1e5 | 765 us | 642 us | 1.19 |
| signal.resample 1e5 | 685 us | 574 us | 1.20 |
| linalg.eigh 200 | 9.06 ms | 7.55 ms | 1.20 |
| special.erf 1e5 | 737 us | 615 us | 1.20 |
| special.erf 1e6 | 7.35 ms | 6.13 ms | 1.20 |
| sparse.svds 2d 30x30 | 7.4 ms | 6.17 ms | 1.20 |
| linalg.svd 50 | 250 us | 208 us | 1.20 |
| ndimage.median_filter 128x128 k3 | 215 us | 179 us | 1.20 |
| sparse.minres 2d 100x100 | 6.98 ms | 5.76 ms | 1.21 |
| special.ellipe 1e5 | 717 us | 591 us | 1.21 |
| linalg.eigvalsh 200 | 1.49 ms | 1.22 ms | 1.22 |
| special.y1 1e5 | 1.16 ms | 951 us | 1.22 |
| signal.remez 101 | 151 us | 122 us | 1.23 |
| stats.t.pdf(5) 1e5 | 2.47 ms | 2 ms | 1.24 |
| interpolate.akima construct 1e5 | 1.02 ms | 826 us | 1.24 |
| linalg.solve_toeplitz 5000 | 22.1 ms | 17.8 ms | 1.24 |
| linalg.norm 500 | 119 us | 95.4 us | 1.24 |
| special.erfc 1e5 | 691 us | 552 us | 1.25 |
| linalg.solve_toeplitz 1000 | 894 us | 707 us | 1.26 |
| optimize.linear_sum_assignment 100 | 34.6 us | 27.2 us | 1.27 |
| sparse.cg 2d 100x100 | 7.31 ms | 5.74 ms | 1.27 |
| special.y0 1e5 | 1.18 ms | 923 us | 1.28 |
| special.gammaln 1e3 | 7.5 us | 5.87 us | 1.28 |
| special.roots_hermite 100 | 135 us | 105 us | 1.28 |
| linalg.solve_sylvester 100 | 4.42 ms | 3.39 ms | 1.30 |
| stats.yeojohnson 1e4 | 2.33 ms | 1.78 ms | 1.31 |
| special.erf 1e3 | 7.99 us | 6.1 us | 1.31 |
| special.gamma 1e3 | 5.59 us | 4.24 us | 1.32 |
| signal.wiener 1e4 | 64.8 us | 49.1 us | 1.32 |
| special.psi 1e5 | 676 us | 512 us | 1.32 |
| signal.medfilt 1e5 | 710 us | 537 us | 1.32 |
| special.ellipk 1e5 | 801 us | 601 us | 1.33 |
| linalg.sqrtm 200 | 16.8 ms | 12.5 ms | 1.34 |
| spatial.pdist correlation 1000x10 | 826 us | 613 us | 1.35 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 1.31 ms | 1.35 |
| ndimage.median_filter 256x256 k5 | 1.86 ms | 1.38 ms | 1.35 |
| signal.fftconvolve 1e3x1e2 | 25.9 us | 19.2 us | 1.35 |
| spatial.KDTree query 1e4 of 1e4 | 8.12 ms | 5.98 ms | 1.36 |
| sparse.kron 100 | 209 us | 154 us | 1.36 |
| ndimage.rank_filter 256x256 | 1.87 ms | 1.38 ms | 1.36 |
| linalg.eigvalsh 500 | 18.3 ms | 13.4 ms | 1.36 |
| linalg.inv 50 | 41.3 us | 30 us | 1.37 |
| cluster.cophenet 500 | 166 us | 120 us | 1.38 |
| special.log_ndtr 1e5 | 1.24 ms | 891 us | 1.39 |
| linalg.eigh 500 | 86.4 ms | 61.8 ms | 1.40 |
| ndimage.median_filter 512x512 k3 | 3.53 ms | 2.52 ms | 1.40 |
| linalg.solve_continuous_lyapunov 100 | 2.9 ms | 2.06 ms | 1.41 |
| spatial.KDTree query 300 of 3000 | 287 us | 204 us | 1.41 |
| linalg.solve_banded 1e3 | 18.2 us | 12.9 us | 1.42 |
| optimize.lsq_linear 200x100 | 962 us | 675 us | 1.43 |
| linalg.cholesky 200 | 333 us | 233 us | 1.43 |
| stats.energy_distance 1e5 | 17.9 ms | 12.5 ms | 1.43 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.4 ms | 1.44 |
| special.jn_zeros 200 | 1.62 ms | 1.12 ms | 1.44 |
| cluster.whiten 1e5 | 2.27 ms | 1.57 ms | 1.45 |
| signal.decimate 1e5 | 1.3 ms | 897 us | 1.45 |
| ndimage.distance_transform_edt 128x128 | 286 us | 194 us | 1.47 |
| cluster.fcluster maxclust 500 | 58.1 us | 39.2 us | 1.48 |
| fft.fft 1e3 | 4.37 us | 2.94 us | 1.49 |
| stats.norm.ppf 1e5 | 1.07 ms | 719 us | 1.49 |
| signal.lfilter 1e3 | 5.87 us | 3.93 us | 1.49 |
| linalg.svdvals 200 | 3.67 ms | 2.44 ms | 1.50 |
| special.fresnel 1e5 | 2.52 ms | 1.67 ms | 1.51 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.93 ms | 3.92 ms | 1.51 |
| special.exp1 1e5 | 16.6 ms | 10.8 ms | 1.53 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.12 ms | 1.53 |
| special.roots_legendre 1000 | 13.6 ms | 8.91 ms | 1.53 |
| ndimage.shift 256x256 | 2.6 ms | 1.7 ms | 1.53 |
| special.roots_laguerre 500 | 3.31 ms | 2.16 ms | 1.53 |
| stats.norm.sf 1e5 | 1.11 ms | 700 us | 1.58 |
| special.roots_legendre 100 | 171 us | 107 us | 1.59 |
| fft.rfft 1e3 | 4.34 us | 2.69 us | 1.61 |
| stats.mannwhitneyu 1e5 | 12.3 ms | 7.55 ms | 1.62 |
| special.roots_laguerre 100 | 159 us | 97.7 us | 1.63 |
| signal.resample_poly 1e4 | 126 us | 76.8 us | 1.64 |
| linalg.eigvals 200 | 7.02 ms | 4.27 ms | 1.64 |
| sparse.spsolve 2d 60x60 | 3.41 ms | 2.07 ms | 1.64 |
| special.expi 1e5 | 8.25 ms | 5.01 ms | 1.65 |
| stats.norm.pdf 1e5 | 525 us | 316 us | 1.66 |
| linalg.logm 100 | 10.5 ms | 6.2 ms | 1.68 |
| signal.convolve2d 512x512 | 7.19 ms | 4.22 ms | 1.71 |
| stats.tukey_hsd 1e3 | 25 ms | 14.6 ms | 1.72 |
| stats.iqr 1e5 | 446 us | 259 us | 1.72 |
| integrate.simpson 1e6 | 437 us | 254 us | 1.72 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 413 ms | 239 ms | 1.73 |
| stats.siegelslopes 1e3 | 5.77 ms | 3.29 ms | 1.75 |
| sparse.csgraph.dijkstra all 1000 | 81 ms | 45.5 ms | 1.78 |
| stats.laplace.pdf 1e5 | 493 us | 276 us | 1.79 |
| linalg.solve_discrete_lyapunov 100 | 4.5 ms | 2.51 ms | 1.79 |
| signal.upfirdn 1e4 | 51 us | 28.2 us | 1.81 |
| signal.convolve2d 128x128 | 467 us | 258 us | 1.81 |
| cluster.vq 1e5 | 1.97 ms | 1.08 ms | 1.84 |
| stats.norm.cdf 1e5 | 1.11 ms | 604 us | 1.84 |
| linalg.norm 200 | 20 us | 10.8 us | 1.84 |
| stats.sigmaclip 1e5 | 118 us | 63.6 us | 1.85 |
| stats.expon.ppf 1e5 | 766 us | 413 us | 1.85 |
| ndimage.sum_labels 256x256 | 193 us | 104 us | 1.86 |
| stats.pearsonr 1e5 | 351 us | 187 us | 1.87 |
| special.zetac 1e5 | 1.21 ms | 640 us | 1.89 |
| special.zeta 1e5 | 1.23 ms | 646 us | 1.90 |
| interpolate.splrep 1000 | 66.3 us | 34.8 us | 1.91 |
| special.beta(2.5) 1e5 | 2.45 ms | 1.28 ms | 1.91 |
| sparse.csgraph.johnson 300 | 7.31 ms | 3.82 ms | 1.91 |
| ndimage.gaussian_filter 128x128 | 147 us | 76.8 us | 1.92 |
| interpolate.make_interp_spline 1000 | 66.8 us | 34.8 us | 1.92 |
| stats.norm.cdf 1e6 | 13.8 ms | 7.01 ms | 1.97 |
| linalg.eig 200 | 15.1 ms | 7.61 ms | 1.98 |
| signal.medfilt2d 256x256 | 2.87 ms | 1.43 ms | 2.00 |
| linalg.lstsq 400x200 | 7.74 ms | 3.85 ms | 2.01 |
| signal.freqz 8192 | 147 us | 73.2 us | 2.01 |
| linalg.solve pos 200 | 448 us | 221 us | 2.03 |
| linalg.expm 50 | 384 us | 189 us | 2.03 |
| signal.sosfreqz 8192 | 597 us | 293 us | 2.04 |
| linalg.null_space 200 | 8.02 ms | 3.94 ms | 2.04 |
| linalg.svd 200 | 7.96 ms | 3.89 ms | 2.05 |
| linalg.svdvals 500 | 45.9 ms | 22.2 ms | 2.06 |
| linalg.solve 50 | 30.2 us | 14.6 us | 2.07 |
| integrate.trapezoid 1e6 | 507 us | 245 us | 2.07 |
| spatial.KDTree build 1e4 | 1.33 ms | 640 us | 2.08 |
| interpolate.CubicSpline eval 1e6 | 4.06 ms | 1.94 ms | 2.09 |
| cluster.optimal_leaf_ordering 200 | 5.61 ms | 2.65 ms | 2.11 |
| sparse.reverse_cuthill_mckee 1e4 | 155 us | 72.2 us | 2.15 |
| interpolate.CubicSpline 2000 eval 1e5 | 513 us | 236 us | 2.18 |
| linalg.sinm 100 | 11.1 ms | 5.03 ms | 2.22 |
| stats.kruskal 1e4 | 1.61 ms | 727 us | 2.22 |
| stats.logistic.cdf 1e5 | 745 us | 335 us | 2.22 |
| integrate.romb 65537 | 67.4 us | 30 us | 2.25 |
| special.stdtr(5) 1e5 | 7.33 ms | 3.26 ms | 2.25 |
| linalg.schur 200 | 12.8 ms | 5.68 ms | 2.26 |
| stats.binned_statistic 1e5 | 954 us | 417 us | 2.29 |
| linalg.cholesky 500 | 4.54 ms | 1.98 ms | 2.30 |
| linalg.svd 500 | 107 ms | 46.6 ms | 2.30 |
| stats.linregress 1e5 | 339 us | 147 us | 2.30 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.04 ms | 1.3 ms | 2.33 |
| stats.ks_2samp 1e5 | 20.4 ms | 8.7 ms | 2.34 |
| ndimage.gaussian_filter1d 512x512 | 1.06 ms | 448 us | 2.36 |
| linalg.expm 500 | 419 ms | 177 ms | 2.36 |
| linalg.hessenberg 200 | 4.5 ms | 1.88 ms | 2.40 |
| stats.ranksums 1e5 | 11.6 ms | 4.86 ms | 2.40 |
| stats.rankdata 1e5 | 5.27 ms | 2.2 ms | 2.40 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.71 ms | 1.11 ms | 2.45 |
| spatial.KDTree count_neighbors 2000 | 742 us | 298 us | 2.49 |
| spatial.ConvexHull 1e5 | 7.12 ms | 2.81 ms | 2.53 |
| stats.t.cdf(5) 1e5 | 9.79 ms | 3.86 ms | 2.54 |
| signal.firwin 1001 | 59.3 us | 23.4 us | 2.54 |
| integrate.trapezoid 1e5 | 59.6 us | 23.4 us | 2.54 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 428 us | 2.61 |
| spatial.cdist cityblock 1000x800 | 1.2 ms | 458 us | 2.62 |
| sparse.csgraph.floyd_warshall 300 | 9.49 ms | 3.61 ms | 2.63 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.32 ms | 502 us | 2.64 |
| stats.spearmanr 1e5 | 12.1 ms | 4.6 ms | 2.64 |
| ndimage.gaussian_laplace 256x256 | 1.28 ms | 479 us | 2.67 |
| spatial.pdist sqeuclidean 1000x10 | 772 us | 289 us | 2.67 |
| spatial.pdist cityblock 1000x10 | 764 us | 286 us | 2.67 |
| linalg.qr 200 | 2.69 ms | 998 us | 2.69 |
| stats.gaussian_kde 500x2 | 1.21 ms | 443 us | 2.74 |
| interpolate.BarycentricInterpolator 200 | 5.82 ms | 2.1 ms | 2.77 |
| linalg.expm 200 | 27.3 ms | 9.88 ms | 2.77 |
| stats.median_abs_deviation 1e5 | 890 us | 322 us | 2.77 |
| sparse.cg tridiagonal 2000 | 235 us | 83.8 us | 2.80 |
| special.jv 1e5 | 31.8 ms | 11.2 ms | 2.83 |
| interpolate.BSpline eval 1e5 | 2.59 ms | 914 us | 2.83 |
| ndimage.correlate 256x256 | 433 us | 152 us | 2.84 |
| ndimage.convolve 256x256 | 437 us | 152 us | 2.88 |
| interpolate.splev 1e5 | 2.57 ms | 887 us | 2.89 |
| special.jv(2.5) 1e3 | 321 us | 111 us | 2.89 |
| stats.mood 1e4 | 1.01 ms | 330 us | 3.05 |
| linalg.det 200 | 661 us | 215 us | 3.07 |
| special.logsumexp 1e5 | 210 us | 67.9 us | 3.10 |
| linalg.qr 500 | 44.7 ms | 14.4 ms | 3.10 |
| linalg.lu_factor 200 | 661 us | 212 us | 3.11 |
| stats.shapiro 4000 | 168 us | 52.6 us | 3.20 |
| stats.ks_1samp 1e5 | 5.34 ms | 1.6 ms | 3.33 |
| integrate.simpson 1e5 | 79.9 us | 24 us | 3.33 |
| linalg.solve pos 500 | 6.45 ms | 1.93 ms | 3.33 |
| stats.hmean 1e5 | 163 us | 48.8 us | 3.35 |
| integrate.cumulative_trapezoid 1e6 | 2.71 ms | 802 us | 3.38 |
| stats.zscore 1e6 | 1.55 ms | 452 us | 3.43 |
| signal.correlate 1e4x1e2 | 257 us | 74.2 us | 3.47 |
| stats.norm.cdf 1e3 | 24.5 us | 7.03 us | 3.48 |
| ndimage.white_tophat 256x256 | 913 us | 260 us | 3.51 |
| stats.gaussian_kde 1000 | 4.49 ms | 1.28 ms | 3.51 |
| spatial.cdist euclidean 500x400 | 283 us | 80.1 us | 3.53 |
| spatial.Delaunay 2000 | 2.49 ms | 696 us | 3.58 |
| signal.convolve 1e4x1e2 | 257 us | 71.4 us | 3.61 |
| spatial.pdist chebyshev 1000x10 | 1.46 ms | 396 us | 3.68 |
| spatial.pdist euclidean 2000x3 | 2.78 ms | 754 us | 3.69 |
| stats.theilslopes 1e3 | 32.6 ms | 8.81 ms | 3.70 |
| ndimage.correlate1d 512x512 | 585 us | 158 us | 3.71 |
| ndimage.grey_opening 256x256 | 903 us | 240 us | 3.76 |
| signal.welch 1e6 | 23.1 ms | 6.13 ms | 3.76 |
| ndimage.grey_erosion 256x256 | 454 us | 120 us | 3.78 |
| spatial.pdist 500x3 | 184 us | 48.2 us | 3.82 |
| linalg.inv 200 | 2.07 ms | 535 us | 3.87 |
| linalg.solve 200 | 834 us | 215 us | 3.89 |
| signal.savgol_filter 1e5 | 482 us | 122 us | 3.95 |
| spatial.ConvexHull 1e4 | 741 us | 186 us | 3.99 |
| sparse.spsolve 2d 30x30 | 711 us | 178 us | 4.00 |
| spatial.Voronoi 1000 | 2.31 ms | 576 us | 4.00 |
| sparse.splu 2d 30x30 | 717 us | 177 us | 4.05 |
| ndimage.morphological_gradient 256x256 | 872 us | 211 us | 4.13 |
| linalg.inv 500 | 27.3 ms | 6.41 ms | 4.26 |
| integrate.cumulative_trapezoid 1e5 | 276 us | 64.5 us | 4.28 |
| ndimage.spline_filter 256x256 | 688 us | 159 us | 4.33 |
| special.roots_hermite 500 | 1.08 ms | 248 us | 4.34 |
| stats.boxcox 1e4 | 5.69 ms | 1.31 ms | 4.35 |
| stats.zscore 1e5 | 199 us | 45.6 us | 4.36 |
| ndimage.gaussian_filter 1024x1024 | 14.1 ms | 3.16 ms | 4.45 |
| linalg.det 500 | 8.97 ms | 2.01 ms | 4.46 |
| ndimage.gaussian_filter 512x512 | 3.58 ms | 797 us | 4.49 |
| linalg.lu_factor 500 | 8.97 ms | 1.99 ms | 4.51 |
| ndimage.maximum_filter 512x512 | 2.12 ms | 464 us | 4.58 |
| spatial.distance_matrix 500x400 | 3.01 ms | 648 us | 4.65 |
| optimize.least_squares exp 1000 | 489 us | 104 us | 4.72 |
| linalg.solve 500 | 9.64 ms | 2.01 ms | 4.80 |
| ndimage.minimum_filter 512x512 | 2.22 ms | 448 us | 4.96 |
| stats.levene 1e4 | 320 us | 62.2 us | 5.15 |
| optimize.root hybr 50 | 573 us | 104 us | 5.53 |
| stats.ttest_rel 1e5 | 266 us | 45.7 us | 5.83 |
| stats.sem 1e5 | 136 us | 21.8 us | 6.27 |
| special.logsumexp 1e6 | 4.45 ms | 707 us | 6.29 |
| differentiate.hessian 4 | 7.49 ms | 1.14 ms | 6.55 |
| stats.norm.logpdf 1e5 | 519 us | 77.3 us | 6.72 |
| ndimage.laplace 512x512 | 2.25 ms | 335 us | 6.73 |
| ndimage.binary_dilation 512x512 | 646 us | 95.4 us | 6.77 |
| stats.variation 1e5 | 186 us | 26.4 us | 7.07 |
| interpolate.make_smoothing_spline 300 | 1.46 ms | 204 us | 7.15 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 1.67 ms | 7.23 |
| stats.ttest_ind welch 1e5 | 433 us | 59.4 us | 7.30 |
| stats.ttest_ind 1e5 | 431 us | 59.1 us | 7.30 |
| spatial.Delaunay 200 | 236 us | 32.3 us | 7.31 |
| sparse.spsolve tridiagonal 2000 | 246 us | 32.6 us | 7.57 |
| interpolate.griddata linear 2000 eval 1e4 | 12.1 ms | 1.59 ms | 7.59 |
| optimize.direct rosen 2 | 3.73 ms | 488 us | 7.64 |
| stats.shapiro 1e3 | 93 us | 12.1 us | 7.68 |
| ndimage.binary_erosion 512x512 | 729 us | 94.6 us | 7.71 |
| stats.f_oneway 1e4 | 196 us | 25.2 us | 7.79 |
| signal.welch 2e4 | 1.27 ms | 161 us | 7.91 |
| ndimage.uniform_filter 1024x1024 | 10.6 ms | 1.34 ms | 7.92 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 270 us | 8.51 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 246 us | 8.94 |
| ndimage.binary_opening 512x512 | 1.78 ms | 191 us | 9.32 |
| ndimage.prewitt 512x512 | 1.87 ms | 193 us | 9.70 |
| ndimage.uniform_filter 512x512 | 2.66 ms | 273 us | 9.72 |
| signal.coherence 1e5 | 24.2 ms | 2.44 ms | 9.90 |
| stats.ttest_1samp 1e5 | 265 us | 26.5 us | 9.99 |
| signal.periodogram 1e5 | 5.01 ms | 494 us | 10.15 |
| stats.wilcoxon 1e3 | 208 us | 19.4 us | 10.72 |
| ndimage.sobel 512x512 | 2.01 ms | 186 us | 10.81 |
| integrate.odeint 200 | 2.57 ms | 230 us | 11.17 |
| integrate.fixed_quad 100 | 8.84 us | 784 ns | 11.28 |
| signal.firwin 101 | 29.5 us | 2.39 us | 12.34 |
| stats.skew 1e6 | 35.2 ms | 2.47 ms | 14.28 |
| signal.csd 1e5 | 12.1 ms | 814 us | 14.86 |
| differentiate.jacobian 5 | 486 us | 30.6 us | 15.90 |
| integrate.quad oscillatory | 332 us | 15.3 us | 21.74 |
| integrate.quad sin | 248 us | 11.3 us | 22.02 |
| optimize.root hybr 10 | 157 us | 6.59 us | 23.78 |
| optimize.BFGS rosen_der 10 | 1.47 ms | 52.5 us | 28.08 |
| integrate.dblquad exp | 143 us | 4.8 us | 29.70 |
| stats.describe 1e5 | 7.44 ms | 222 us | 33.56 |
| integrate.tanhsinh exp | 493 us | 14 us | 35.25 |
| stats.skew 1e5 | 3.64 ms | 99.4 us | 36.61 |
| stats.normaltest 1e5 | 7.24 ms | 187 us | 38.69 |
| cluster.leaves_list 500 | 62.2 us | 1.58 us | 39.40 |
| stats.bartlett 1e4 | 221 us | 4.94 us | 44.75 |
| stats.kurtosis 1e5 | 3.64 ms | 75.3 us | 48.34 |
| stats.jarque_bera 1e5 | 7.2 ms | 126 us | 57.08 |
| integrate.solve_ivp Radau vdp | 43.5 ms | 692 us | 62.86 |
| optimize.brenth | 5.52 us | 85 ns | 64.99 |
| optimize.linprog 100x200 | 5.69 ms | 84.5 us | 67.35 |
| optimize.brentq | 5.66 us | 84 ns | 67.40 |
| optimize.bisect | 26.1 us | 380 ns | 68.73 |
| signal.bessel sos order 8 | 716 us | 9.16 us | 78.18 |
| integrate.solve_ivp DOP853 | 22.7 ms | 289 us | 78.71 |
| optimize.ridder | 8.11 us | 98 ns | 82.76 |
| integrate.solve_ivp RK45 | 23.6 ms | 283 us | 83.43 |
| integrate.solve_ivp RK23 | 50.9 ms | 594 us | 85.56 |
| optimize.BFGS rosen 10 | 5.59 ms | 60.3 us | 92.75 |
| special.struve(1.5) 1e5 | 391 ms | 3.55 ms | 110.16 |
| optimize.Nelder-Mead rosen 5 | 2.35 ms | 19.8 us | 118.65 |
| integrate.solve_ivp BDF vdp | 32.6 ms | 266 us | 122.44 |
| optimize.fminbound | 31.6 us | 245 ns | 128.87 |
| optimize.linprog 30x50 | 1.04 ms | 7.8 us | 133.79 |
| integrate.quad_vec 3 | 212 us | 1.47 us | 144.81 |
| signal.ellip sos order 8 | 287 us | 1.95 us | 147.35 |
| optimize.minimize_scalar brent | 22.7 us | 153 ns | 148.22 |
| signal.butter bandpass sos order 4 | 247 us | 1.51 us | 164.09 |
| optimize.L-BFGS-B rosen 10 | 3.71 ms | 19.2 us | 192.71 |
| signal.cheby1 sos order 8 | 240 us | 1.19 us | 202.15 |
| signal.cheby2 sos order 8 | 258 us | 1.23 us | 210.41 |
| signal.butter sos order 8 | 235 us | 1.06 us | 220.95 |
| signal.butter ba order 8 | 71.5 us | 292 ns | 244.82 |
| differentiate.derivative sin 1 | 294 us | 826 ns | 356.10 |
| optimize.CG rosen 10 | 38.7 ms | 95.9 us | 403.19 |
| optimize.Powell rosen 5 | 7.74 ms | 17.6 us | 440.42 |
| optimize.newton | 26.3 us | 55 ns | 477.53 |
