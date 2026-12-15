447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **2.60**; sci-rs is faster in 369 cases, slower in 78.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 26.8 us | 63.7 us | 0.42 |
| fft.dctn 512x512 | 735 us | 1.57 ms | 0.47 |
| special.erfcx 1e5 | 225 us | 378 us | 0.59 |
| fftpack.shift 1e5 | 823 us | 1.29 ms | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.8 ms | 9.06 ms | 0.64 |
| fft.dct type1 1e5 | 2.23 ms | 3.46 ms | 0.65 |
| fft.fftn 64x64x64 | 775 us | 1.19 ms | 0.65 |
| signal.find_peaks 1e5 | 161 us | 238 us | 0.68 |
| fft.dst type2 1e5 | 463 us | 667 us | 0.69 |
| sparse.csr tocsc 1e4 | 56.8 us | 81.5 us | 0.70 |
| fftpack.dst 1e5 | 467 us | 664 us | 0.70 |
| special.dawsn 1e5 | 270 us | 384 us | 0.70 |
| special.erfinv 1e5 | 587 us | 810 us | 0.73 |
| linalg.solve_banded 1e5 | 961 us | 1.27 ms | 0.75 |
| spatial.squareform 1000 | 253 us | 332 us | 0.76 |
| fft.dct type2 1e6 | 5.88 ms | 7.66 ms | 0.77 |
| sparse.csr matmul 1e4 | 405 us | 527 us | 0.77 |
| special.kv(2.5) 1e5 | 6.91 ms | 8.98 ms | 0.77 |
| sparse.csr transpose 1e4 | 62.3 us | 80.8 us | 0.77 |
| stats.gmean 1e5 | 141 us | 182 us | 0.77 |
| fftpack.cs_diff 1e5 | 813 us | 1.05 ms | 0.78 |
| stats.norm.ppf 1e5 | 1.07 ms | 1.38 ms | 0.78 |
| fftpack.rfft 1e5 | 400 us | 490 us | 0.82 |
| fftpack.dct 1e5 | 454 us | 555 us | 0.82 |
| fft.dct 1e5 | 451 us | 551 us | 0.82 |
| fftpack.rfft 1e6 | 4.7 ms | 5.74 ms | 0.82 |
| special.expit 1e5 | 317 us | 385 us | 0.82 |
| sparse.eigsh 2d 30x30 | 4.91 ms | 5.96 ms | 0.82 |
| fft.dct type3 1e5 | 452 us | 545 us | 0.83 |
| fftpack.diff 1e5 | 806 us | 969 us | 0.83 |
| fft.idct type2 1e5 | 468 us | 560 us | 0.84 |
| special.logit 1e5 | 346 us | 412 us | 0.84 |
| stats.lognorm.cdf(0.5) 1e5 | 1.24 ms | 1.47 ms | 0.84 |
| fftpack.tilbert 1e5 | 808 us | 958 us | 0.84 |
| fft.fft2 1024x1024 | 2.93 ms | 3.45 ms | 0.85 |
| special.airy 1e5 | 16.7 ms | 19.6 ms | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.4 ms | 40.3 ms | 0.85 |
| special.iv(2.5) 1e5 | 7.73 ms | 9 ms | 0.86 |
| fftpack.irfft 1e5 | 414 us | 479 us | 0.86 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.47 ms | 0.89 |
| interpolate.CubicSpline construct 1e5 | 1.5 ms | 1.69 ms | 0.89 |
| fft.rfft2 512x512 | 560 us | 628 us | 0.89 |
| spatial.pdist cosine 1000x10 | 808 us | 904 us | 0.89 |
| spatial.procrustes 1000x3 | 58.5 us | 65.4 us | 0.89 |
| fftpack.hilbert 1e5 | 809 us | 903 us | 0.90 |
| special.softmax 1e6 | 897 us | 1e+03 us | 0.90 |
| fft.fft 1e6 | 5.33 ms | 5.92 ms | 0.90 |
| fft.fft2 512x512 | 635 us | 705 us | 0.90 |
| cluster.linkage complete 1000 | 3.09 ms | 3.39 ms | 0.91 |
| fft.rfft2 256x256 | 127 us | 139 us | 0.92 |
| linalg.sqrtm 100 | 2.02 ms | 2.18 ms | 0.92 |
| special.betainc(2,3) 1e6 | 17.9 ms | 19.3 ms | 0.92 |
| fft.rfft2 1024x1024 | 2.44 ms | 2.63 ms | 0.93 |
| sparse.csr matvec 1e4 | 16.5 us | 17.6 us | 0.93 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 2.84 ms | 0.93 |
| cluster.linkage ward 1000 | 3.61 ms | 3.85 ms | 0.94 |
| ndimage.label 512x512 | 623 us | 661 us | 0.94 |
| sparse.diags 1e5 | 409 us | 433 us | 0.94 |
| special.betainc 1e5 | 1.85 ms | 1.95 ms | 0.95 |
| fft.fft2 256x256 | 156 us | 163 us | 0.95 |
| fftpack.fft 1e5 | 441 us | 462 us | 0.95 |
| special.yv(1.5) 1e5 | 9.63 ms | 10.1 ms | 0.95 |
| stats.ecdf 1e5 | 1.47 ms | 1.53 ms | 0.96 |
| fft.fft 1e5 | 448 us | 465 us | 0.96 |
| cluster.kmeans 1e4 | 2.4 ms | 2.49 ms | 0.97 |
| sparse.csgraph.breadth_first_order 1e4 | 32.2 us | 33.3 us | 0.97 |
| special.betainc(2,3) 1e3 | 18.7 us | 19.3 us | 0.97 |
| signal.hilbert 1e5 | 1.24 ms | 1.28 ms | 0.97 |
| special.ndtri 1e5 | 615 us | 634 us | 0.97 |
| interpolate.interp1d linear eval 1e6 | 1.78 ms | 1.83 ms | 0.97 |
| cluster.linkage average 1000 | 3.23 ms | 3.33 ms | 0.97 |
| fft.fht 1e4 | 530 us | 544 us | 0.98 |
| fft.dct type4 1e5 | 443 us | 451 us | 0.98 |
| signal.fftconvolve 1e5x1e3 | 1.48 ms | 1.5 ms | 0.98 |
| fft.rfft 1e6 | 4.92 ms | 4.98 ms | 0.99 |
| signal.oaconvolve 1e6x1e3 | 8.19 ms | 8.28 ms | 0.99 |
| stats.kendalltau 2000 | 153 us | 155 us | 0.99 |
| special.erfcinv 1e5 | 793 us | 794 us | 1.00 |
| fft.rfft 1e5 | 427 us | 426 us | 1.00 |
| special.erfi 1e5 | 587 us | 582 us | 1.01 |
| sparse.gmres 2d 100x100 | 104 ms | 103 ms | 1.01 |
| special.k0 1e5 | 2.12 ms | 2.1 ms | 1.01 |
| special.k1 1e5 | 2.15 ms | 2.12 ms | 1.01 |
| special.expn(2) 1e5 | 11.5 ms | 11.3 ms | 1.01 |
| ndimage.affine_transform 256x256 | 3 ms | 2.95 ms | 1.02 |
| fft.irfft 1e5 | 436 us | 428 us | 1.02 |
| special.gammainc(2.5) 1e5 | 5.57 ms | 5.42 ms | 1.03 |
| special.i0e 1e5 | 1.95 ms | 1.9 ms | 1.03 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 195 us | 190 us | 1.03 |
| special.softmax 1e5 | 97.3 us | 94.4 us | 1.03 |
| special.sici 1e5 | 1.18 ms | 1.14 ms | 1.03 |
| signal.resample 1e5 | 685 us | 661 us | 1.04 |
| special.i1 1e5 | 2.23 ms | 2.15 ms | 1.04 |
| signal.lfilter 1e6 | 3.67 ms | 3.53 ms | 1.04 |
| fft.dct type2 1e3 | 4.72 us | 4.55 us | 1.04 |
| signal.sosfilt 1e5 | 427 us | 411 us | 1.04 |
| linalg.pinv 200 | 10.2 ms | 9.8 ms | 1.04 |
| signal.lfilter 1e5 | 368 us | 353 us | 1.04 |
| special.gammainc(2.5) 1e6 | 56.2 ms | 53.9 ms | 1.04 |
| signal.filtfilt 1e5 | 784 us | 751 us | 1.04 |
| special.gammaincc(2.5) 1e5 | 5.51 ms | 5.27 ms | 1.05 |
| differentiate.derivative sin 1e3 | 1.06 ms | 1.01 ms | 1.05 |
| stats.f.cdf(4,6) 1e5 | 2.27 ms | 2.16 ms | 1.05 |
| cluster.linkage single 1000 | 1.08 ms | 1.02 ms | 1.06 |
| signal.detrend 1e5 | 1.07 ms | 1.01 ms | 1.06 |
| linalg.solve_triangular 500 | 71.5 us | 67.1 us | 1.07 |
| ndimage.map_coordinates 128x128 2e4 | 915 us | 858 us | 1.07 |
| stats.t.ppf(5) 1e5 | 16.6 ms | 15.5 ms | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.7 ms | 11.8 ms | 1.08 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 2.05 ms | 1.08 |
| fft.ifft 1e5 | 758 us | 701 us | 1.08 |
| special.gammaincinv(2.5) 1e5 | 26.3 ms | 24.1 ms | 1.09 |
| special.i0 1e5 | 2.33 ms | 2.12 ms | 1.10 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.3 ms | 1.10 |
| stats.chi2.cdf(4) 1e5 | 3.13 ms | 2.85 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 26.7 ms | 24.3 ms | 1.10 |
| stats.chi2.ppf(4) 1e5 | 20.6 ms | 18.6 ms | 1.11 |
| stats.gamma.cdf(2.5) 1e5 | 6.03 ms | 5.44 ms | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 439 us | 395 us | 1.11 |
| ndimage.rotate 128x128 | 912 us | 818 us | 1.11 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 1.18 ms | 1.11 |
| optimize.linear_sum_assignment 500 | 691 us | 620 us | 1.12 |
| stats.trim_mean 1e5 | 613 us | 548 us | 1.12 |
| optimize.nnls 200x100 | 13.7 us | 12.2 us | 1.13 |
| special.roots_jacobi 200 | 840 us | 739 us | 1.14 |
| special.spence 1e5 | 1.02 ms | 890 us | 1.14 |
| spatial.KDTree query_pairs 2000 | 399 us | 348 us | 1.15 |
| stats.weibull_min.cdf(1.5) 1e5 | 851 us | 742 us | 1.15 |
| cluster.linkage centroid 1000 | 4.19 ms | 3.65 ms | 1.15 |
| sparse.svds 2d 30x30 | 7.4 ms | 6.44 ms | 1.15 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 883 us | 1.15 |
| sparse.bicgstab 2d 100x100 | 10.6 ms | 9.2 ms | 1.15 |
| special.j1 1e5 | 887 us | 767 us | 1.16 |
| optimize.isotonic_regression 1e5 | 165 us | 143 us | 1.16 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.29 ms | 4.56 ms | 1.16 |
| special.loggamma 1e5 | 701 us | 603 us | 1.16 |
| optimize.curve_fit exp 1000 | 170 us | 147 us | 1.16 |
| special.j0 1e5 | 888 us | 760 us | 1.17 |
| signal.spectrogram 1e5 | 524 us | 448 us | 1.17 |
| interpolate.pchip construct 1e5 | 896 us | 765 us | 1.17 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.4 ms | 27.7 ms | 1.17 |
| cluster.linkage ward 300 | 374 us | 320 us | 1.17 |
| sparse.coo tocsr 8e4 | 281 us | 239 us | 1.17 |
| special.betaincinv(2,3) 1e5 | 34.8 ms | 29.5 ms | 1.18 |
| special.gammaln 1e6 | 6.8 ms | 5.76 ms | 1.18 |
| special.gammaln 1e5 | 678 us | 574 us | 1.18 |
| ndimage.binary_fill_holes 256x256 | 551 us | 462 us | 1.19 |
| special.log_softmax 1e5 | 91.8 us | 76.8 us | 1.19 |
| fft.fft 10007 | 329 us | 275 us | 1.20 |
| linalg.eig 50 | 236 us | 198 us | 1.20 |
| special.gamma 1e5 | 492 us | 411 us | 1.20 |
| sparse.minres 2d 100x100 | 6.98 ms | 5.82 ms | 1.20 |
| special.ndtr 1e5 | 765 us | 636 us | 1.20 |
| stats.beta.ppf(2,3) 1e5 | 35.4 ms | 29.4 ms | 1.20 |
| fft.fft 1e3 | 4.37 us | 3.62 us | 1.21 |
| linalg.svd 50 | 250 us | 207 us | 1.21 |
| special.erf 1e6 | 7.35 ms | 6.07 ms | 1.21 |
| ndimage.median_filter 128x128 k3 | 215 us | 177 us | 1.22 |
| linalg.polar 200 | 11.4 ms | 9.4 ms | 1.22 |
| special.erf 1e5 | 737 us | 606 us | 1.22 |
| linalg.eigh 200 | 9.06 ms | 7.42 ms | 1.22 |
| special.ellipe 1e5 | 717 us | 581 us | 1.23 |
| interpolate.akima construct 1e5 | 1.02 ms | 829 us | 1.24 |
| special.y1 1e5 | 1.16 ms | 941 us | 1.24 |
| signal.remez 101 | 151 us | 121 us | 1.24 |
| stats.t.pdf(5) 1e5 | 2.47 ms | 1.99 ms | 1.24 |
| sparse.cg 2d 100x100 | 7.31 ms | 5.87 ms | 1.25 |
| linalg.eigvalsh 200 | 1.49 ms | 1.19 ms | 1.25 |
| linalg.solve_toeplitz 5000 | 22.1 ms | 17.5 ms | 1.26 |
| special.erfc 1e5 | 691 us | 548 us | 1.26 |
| linalg.solve_toeplitz 1000 | 894 us | 703 us | 1.27 |
| optimize.linear_sum_assignment 100 | 34.6 us | 27.1 us | 1.27 |
| linalg.norm 500 | 119 us | 93 us | 1.28 |
| special.y0 1e5 | 1.18 ms | 918 us | 1.28 |
| fft.rfft 1e3 | 4.34 us | 3.38 us | 1.28 |
| special.gammaln 1e3 | 7.5 us | 5.82 us | 1.29 |
| linalg.solve_sylvester 100 | 4.42 ms | 3.37 ms | 1.31 |
| cluster.vq 1e5 | 1.97 ms | 1.49 ms | 1.32 |
| stats.yeojohnson 1e4 | 2.33 ms | 1.76 ms | 1.32 |
| special.erf 1e3 | 7.99 us | 6.02 us | 1.33 |
| signal.medfilt 1e5 | 710 us | 534 us | 1.33 |
| special.psi 1e5 | 676 us | 508 us | 1.33 |
| special.gamma 1e3 | 5.59 us | 4.16 us | 1.35 |
| sparse.kron 100 | 209 us | 156 us | 1.35 |
| special.roots_hermite 100 | 135 us | 99.4 us | 1.35 |
| linalg.sqrtm 200 | 16.8 ms | 12.4 ms | 1.36 |
| signal.fftconvolve 1e3x1e2 | 25.9 us | 19.1 us | 1.36 |
| spatial.pdist correlation 1000x10 | 826 us | 606 us | 1.36 |
| special.ellipk 1e5 | 801 us | 588 us | 1.36 |
| spatial.KDTree query 1e4 of 1e4 | 8.12 ms | 5.95 ms | 1.37 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 1.29 ms | 1.37 |
| signal.wiener 1e4 | 64.8 us | 47.3 us | 1.37 |
| cluster.whiten 1e5 | 2.27 ms | 1.65 ms | 1.38 |
| linalg.inv 50 | 41.3 us | 29.8 us | 1.39 |
| ndimage.median_filter 256x256 k5 | 1.86 ms | 1.34 ms | 1.39 |
| cluster.cophenet 500 | 166 us | 119 us | 1.40 |
| ndimage.rank_filter 256x256 | 1.87 ms | 1.34 ms | 1.40 |
| linalg.eigvalsh 500 | 18.3 ms | 13 ms | 1.40 |
| linalg.solve_continuous_lyapunov 100 | 2.9 ms | 2.07 ms | 1.40 |
| spatial.KDTree query 300 of 3000 | 287 us | 205 us | 1.40 |
| special.log_ndtr 1e5 | 1.24 ms | 878 us | 1.41 |
| linalg.eigh 500 | 86.4 ms | 60.4 ms | 1.43 |
| optimize.lsq_linear 200x100 | 962 us | 669 us | 1.44 |
| linalg.solve_banded 1e3 | 18.2 us | 12.6 us | 1.44 |
| ndimage.median_filter 512x512 k3 | 3.53 ms | 2.44 ms | 1.44 |
| linalg.cholesky 200 | 333 us | 229 us | 1.45 |
| stats.energy_distance 1e5 | 17.9 ms | 12.3 ms | 1.46 |
| special.jn_zeros 200 | 1.62 ms | 1.11 ms | 1.46 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.2 ms | 1.47 |
| signal.decimate 1e5 | 1.3 ms | 883 us | 1.48 |
| cluster.fcluster maxclust 500 | 58.1 us | 39 us | 1.49 |
| ndimage.distance_transform_edt 128x128 | 286 us | 190 us | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.93 ms | 3.89 ms | 1.52 |
| special.fresnel 1e5 | 2.52 ms | 1.65 ms | 1.53 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.1 ms | 1.55 |
| linalg.svdvals 200 | 3.67 ms | 2.36 ms | 1.56 |
| special.exp1 1e5 | 16.6 ms | 10.6 ms | 1.56 |
| ndimage.shift 256x256 | 2.6 ms | 1.67 ms | 1.56 |
| special.roots_legendre 1000 | 13.6 ms | 8.66 ms | 1.57 |
| special.roots_laguerre 500 | 3.31 ms | 2.1 ms | 1.58 |
| stats.norm.sf 1e5 | 1.11 ms | 692 us | 1.60 |
| signal.lfilter 1e3 | 5.87 us | 3.6 us | 1.63 |
| special.roots_legendre 100 | 171 us | 105 us | 1.63 |
| stats.mannwhitneyu 1e5 | 12.3 ms | 7.5 ms | 1.63 |
| signal.resample_poly 1e4 | 126 us | 75.8 us | 1.66 |
| special.roots_laguerre 100 | 159 us | 95.1 us | 1.67 |
| linalg.eigvals 200 | 7.02 ms | 4.2 ms | 1.67 |
| special.expi 1e5 | 8.25 ms | 4.92 ms | 1.68 |
| stats.norm.pdf 1e5 | 525 us | 311 us | 1.69 |
| sparse.spsolve 2d 60x60 | 3.41 ms | 2.02 ms | 1.69 |
| stats.tukey_hsd 1e3 | 25 ms | 14.5 ms | 1.73 |
| integrate.simpson 1e6 | 437 us | 252 us | 1.73 |
| stats.iqr 1e5 | 446 us | 256 us | 1.74 |
| stats.siegelslopes 1e3 | 5.77 ms | 3.28 ms | 1.76 |
| linalg.logm 100 | 10.5 ms | 5.92 ms | 1.77 |
| linalg.solve_discrete_lyapunov 100 | 4.5 ms | 2.54 ms | 1.77 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 413 ms | 233 ms | 1.78 |
| stats.laplace.pdf 1e5 | 493 us | 270 us | 1.83 |
| sparse.csgraph.dijkstra all 1000 | 81 ms | 44.4 ms | 1.83 |
| stats.expon.ppf 1e5 | 766 us | 417 us | 1.84 |
| signal.upfirdn 1e4 | 51 us | 27.4 us | 1.86 |
| stats.norm.cdf 1e5 | 1.11 ms | 593 us | 1.88 |
| stats.sigmaclip 1e5 | 118 us | 61.9 us | 1.90 |
| stats.pearsonr 1e5 | 351 us | 184 us | 1.91 |
| special.beta(2.5) 1e5 | 2.45 ms | 1.27 ms | 1.93 |
| interpolate.splrep 1000 | 66.3 us | 34.4 us | 1.93 |
| ndimage.gaussian_filter 128x128 | 147 us | 76.1 us | 1.93 |
| special.zeta 1e5 | 1.23 ms | 636 us | 1.94 |
| sparse.csgraph.johnson 300 | 7.31 ms | 3.77 ms | 1.94 |
| interpolate.make_interp_spline 1000 | 66.8 us | 34.2 us | 1.95 |
| special.zetac 1e5 | 1.21 ms | 612 us | 1.97 |
| stats.norm.cdf 1e6 | 13.8 ms | 6.94 ms | 1.99 |
| ndimage.sum_labels 256x256 | 193 us | 97 us | 1.99 |
| linalg.solve pos 200 | 448 us | 223 us | 2.00 |
| linalg.eig 200 | 15.1 ms | 7.47 ms | 2.02 |
| linalg.lstsq 400x200 | 7.74 ms | 3.8 ms | 2.04 |
| signal.medfilt2d 256x256 | 2.87 ms | 1.41 ms | 2.04 |
| signal.freqz 8192 | 147 us | 71.8 us | 2.05 |
| signal.sosfreqz 8192 | 597 us | 290 us | 2.06 |
| linalg.expm 50 | 384 us | 186 us | 2.06 |
| linalg.norm 200 | 20 us | 9.66 us | 2.06 |
| signal.convolve2d 512x512 | 7.19 ms | 3.48 ms | 2.07 |
| linalg.solve 50 | 30.2 us | 14.6 us | 2.07 |
| signal.convolve2d 128x128 | 467 us | 225 us | 2.08 |
| integrate.trapezoid 1e6 | 507 us | 244 us | 2.08 |
| interpolate.CubicSpline eval 1e6 | 4.06 ms | 1.95 ms | 2.08 |
| linalg.svd 200 | 7.96 ms | 3.83 ms | 2.08 |
| linalg.null_space 200 | 8.02 ms | 3.83 ms | 2.09 |
| linalg.svdvals 500 | 45.9 ms | 21.9 ms | 2.09 |
| cluster.optimal_leaf_ordering 200 | 5.61 ms | 2.67 ms | 2.10 |
| spatial.KDTree build 1e4 | 1.33 ms | 636 us | 2.10 |
| sparse.reverse_cuthill_mckee 1e4 | 155 us | 72.8 us | 2.13 |
| interpolate.CubicSpline 2000 eval 1e5 | 513 us | 233 us | 2.20 |
| stats.kruskal 1e4 | 1.61 ms | 723 us | 2.23 |
| linalg.sinm 100 | 11.1 ms | 4.99 ms | 2.23 |
| ndimage.gaussian_filter1d 512x512 | 1.06 ms | 472 us | 2.24 |
| stats.logistic.cdf 1e5 | 745 us | 332 us | 2.24 |
| linalg.schur 200 | 12.8 ms | 5.67 ms | 2.26 |
| special.stdtr(5) 1e5 | 7.33 ms | 3.21 ms | 2.28 |
| linalg.cholesky 500 | 4.54 ms | 1.96 ms | 2.31 |
| integrate.romb 65537 | 67.4 us | 29.1 us | 2.32 |
| stats.linregress 1e5 | 339 us | 144 us | 2.35 |
| stats.ranksums 1e5 | 11.6 ms | 4.92 ms | 2.37 |
| stats.rankdata 1e5 | 5.27 ms | 2.22 ms | 2.37 |
| linalg.svd 500 | 107 ms | 44.9 ms | 2.39 |
| linalg.hessenberg 200 | 4.5 ms | 1.88 ms | 2.39 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.04 ms | 1.27 ms | 2.40 |
| interpolate.BarycentricInterpolator 200 | 5.82 ms | 2.42 ms | 2.40 |
| stats.ks_2samp 1e5 | 20.4 ms | 8.48 ms | 2.41 |
| stats.binned_statistic 1e5 | 954 us | 395 us | 2.41 |
| spatial.ConvexHull 1e5 | 7.12 ms | 2.9 ms | 2.45 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.71 ms | 1.1 ms | 2.47 |
| linalg.expm 500 | 419 ms | 168 ms | 2.49 |
| spatial.KDTree count_neighbors 2000 | 742 us | 295 us | 2.51 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.32 ms | 519 us | 2.55 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 437 us | 2.56 |
| stats.t.cdf(5) 1e5 | 9.79 ms | 3.83 ms | 2.56 |
| integrate.trapezoid 1e5 | 59.6 us | 23.2 us | 2.56 |
| signal.firwin 1001 | 59.3 us | 23.1 us | 2.57 |
| ndimage.gaussian_laplace 256x256 | 1.28 ms | 495 us | 2.58 |
| spatial.cdist cityblock 1000x800 | 1.2 ms | 455 us | 2.64 |
| stats.spearmanr 1e5 | 12.1 ms | 4.59 ms | 2.65 |
| linalg.expm 200 | 27.3 ms | 10.1 ms | 2.70 |
| spatial.pdist sqeuclidean 1000x10 | 772 us | 286 us | 2.70 |
| spatial.pdist cityblock 1000x10 | 764 us | 282 us | 2.71 |
| sparse.cg tridiagonal 2000 | 235 us | 86.5 us | 2.71 |
| ndimage.correlate 256x256 | 433 us | 157 us | 2.76 |
| linalg.qr 200 | 2.69 ms | 971 us | 2.77 |
| stats.gaussian_kde 500x2 | 1.21 ms | 436 us | 2.79 |
| ndimage.convolve 256x256 | 437 us | 156 us | 2.81 |
| interpolate.splev 1e5 | 2.57 ms | 904 us | 2.84 |
| stats.median_abs_deviation 1e5 | 890 us | 312 us | 2.85 |
| interpolate.BSpline eval 1e5 | 2.59 ms | 908 us | 2.85 |
| special.jv 1e5 | 31.8 ms | 11 ms | 2.88 |
| special.jv(2.5) 1e3 | 321 us | 108 us | 2.96 |
| sparse.csgraph.floyd_warshall 300 | 9.49 ms | 3.12 ms | 3.05 |
| signal.welch 1e6 | 23.1 ms | 7.44 ms | 3.10 |
| linalg.qr 500 | 44.7 ms | 14.2 ms | 3.14 |
| linalg.det 200 | 661 us | 209 us | 3.16 |
| special.logsumexp 1e5 | 210 us | 66.2 us | 3.17 |
| stats.mood 1e4 | 1.01 ms | 317 us | 3.18 |
| linalg.lu_factor 200 | 661 us | 208 us | 3.18 |
| stats.shapiro 4000 | 168 us | 51.4 us | 3.27 |
| stats.zscore 1e6 | 1.55 ms | 463 us | 3.35 |
| linalg.solve pos 500 | 6.45 ms | 1.93 ms | 3.35 |
| integrate.simpson 1e5 | 79.9 us | 23.7 us | 3.37 |
| stats.ks_1samp 1e5 | 5.34 ms | 1.58 ms | 3.39 |
| spatial.ConvexHull 1e4 | 741 us | 219 us | 3.39 |
| ndimage.white_tophat 256x256 | 913 us | 269 us | 3.39 |
| ndimage.correlate1d 512x512 | 585 us | 172 us | 3.41 |
| stats.hmean 1e5 | 163 us | 47.6 us | 3.43 |
| stats.gaussian_kde 1000 | 4.49 ms | 1.29 ms | 3.48 |
| stats.norm.cdf 1e3 | 24.5 us | 6.99 us | 3.50 |
| signal.correlate 1e4x1e2 | 257 us | 72.7 us | 3.54 |
| spatial.cdist euclidean 500x400 | 283 us | 80 us | 3.54 |
| spatial.Delaunay 2000 | 2.49 ms | 694 us | 3.59 |
| ndimage.grey_opening 256x256 | 903 us | 249 us | 3.63 |
| signal.convolve 1e4x1e2 | 257 us | 71 us | 3.63 |
| spatial.pdist chebyshev 1000x10 | 1.46 ms | 394 us | 3.70 |
| stats.theilslopes 1e3 | 32.6 ms | 8.62 ms | 3.78 |
| ndimage.grey_erosion 256x256 | 454 us | 120 us | 3.79 |
| spatial.pdist euclidean 2000x3 | 2.78 ms | 733 us | 3.79 |
| ndimage.morphological_gradient 256x256 | 872 us | 227 us | 3.84 |
| linalg.inv 200 | 2.07 ms | 531 us | 3.90 |
| linalg.solve 200 | 834 us | 213 us | 3.91 |
| spatial.pdist 500x3 | 184 us | 46.9 us | 3.92 |
| signal.savgol_filter 1e5 | 482 us | 121 us | 4.00 |
| spatial.Voronoi 1000 | 2.31 ms | 572 us | 4.04 |
| integrate.cumulative_trapezoid 1e6 | 2.71 ms | 667 us | 4.07 |
| sparse.spsolve 2d 30x30 | 711 us | 173 us | 4.11 |
| sparse.splu 2d 30x30 | 717 us | 173 us | 4.14 |
| integrate.cumulative_trapezoid 1e5 | 276 us | 63.5 us | 4.35 |
| ndimage.spline_filter 256x256 | 688 us | 158 us | 4.37 |
| stats.zscore 1e5 | 199 us | 45.5 us | 4.38 |
| stats.boxcox 1e4 | 5.69 ms | 1.29 ms | 4.41 |
| special.roots_hermite 500 | 1.08 ms | 239 us | 4.51 |
| linalg.det 500 | 8.97 ms | 1.98 ms | 4.52 |
| linalg.lu_factor 500 | 8.97 ms | 1.96 ms | 4.57 |
| ndimage.gaussian_filter 512x512 | 3.58 ms | 780 us | 4.59 |
| spatial.distance_matrix 500x400 | 3.01 ms | 641 us | 4.70 |
| optimize.least_squares exp 1000 | 489 us | 104 us | 4.72 |
| ndimage.maximum_filter 512x512 | 2.12 ms | 449 us | 4.73 |
| linalg.inv 500 | 27.3 ms | 5.74 ms | 4.75 |
| linalg.solve 500 | 9.64 ms | 1.99 ms | 4.84 |
| ndimage.minimum_filter 512x512 | 2.22 ms | 442 us | 5.03 |
| ndimage.gaussian_filter 1024x1024 | 14.1 ms | 2.7 ms | 5.20 |
| stats.levene 1e4 | 320 us | 61.2 us | 5.23 |
| optimize.root hybr 50 | 573 us | 102 us | 5.59 |
| stats.ttest_rel 1e5 | 266 us | 43.1 us | 6.18 |
| stats.sem 1e5 | 136 us | 21.8 us | 6.26 |
| special.logsumexp 1e6 | 4.45 ms | 707 us | 6.30 |
| differentiate.hessian 4 | 7.49 ms | 1.14 ms | 6.59 |
| signal.welch 2e4 | 1.27 ms | 187 us | 6.77 |
| stats.norm.logpdf 1e5 | 519 us | 76.4 us | 6.80 |
| ndimage.binary_dilation 512x512 | 646 us | 93.6 us | 6.90 |
| ndimage.laplace 512x512 | 2.25 ms | 326 us | 6.92 |
| stats.f_oneway 1e4 | 196 us | 28 us | 7.01 |
| interpolate.make_smoothing_spline 300 | 1.46 ms | 207 us | 7.02 |
| stats.variation 1e5 | 186 us | 26 us | 7.16 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 1.65 ms | 7.33 |
| spatial.Delaunay 200 | 236 us | 31.4 us | 7.52 |
| stats.ttest_ind welch 1e5 | 433 us | 57.4 us | 7.55 |
| stats.ttest_ind 1e5 | 431 us | 57 us | 7.57 |
| optimize.direct rosen 2 | 3.73 ms | 490 us | 7.62 |
| interpolate.griddata linear 2000 eval 1e4 | 12.1 ms | 1.58 ms | 7.67 |
| sparse.spsolve tridiagonal 2000 | 246 us | 32.1 us | 7.69 |
| stats.shapiro 1e3 | 93 us | 11.9 us | 7.84 |
| ndimage.binary_erosion 512x512 | 729 us | 90.7 us | 8.04 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 253 us | 8.69 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 264 us | 8.70 |
| signal.periodogram 1e5 | 5.01 ms | 556 us | 9.01 |
| ndimage.uniform_filter 1024x1024 | 10.6 ms | 1.17 ms | 9.04 |
| ndimage.uniform_filter 512x512 | 2.66 ms | 292 us | 9.10 |
| ndimage.prewitt 512x512 | 1.87 ms | 196 us | 9.53 |
| ndimage.binary_opening 512x512 | 1.78 ms | 187 us | 9.53 |
| signal.coherence 1e5 | 24.2 ms | 2.4 ms | 10.04 |
| stats.ttest_1samp 1e5 | 265 us | 26.4 us | 10.05 |
| ndimage.sobel 512x512 | 2.01 ms | 197 us | 10.21 |
| stats.wilcoxon 1e3 | 208 us | 19.3 us | 10.75 |
| integrate.fixed_quad 100 | 8.84 us | 779 ns | 11.35 |
| integrate.odeint 200 | 2.57 ms | 223 us | 11.50 |
| signal.firwin 101 | 29.5 us | 2.37 us | 12.45 |
| signal.csd 1e5 | 12.1 ms | 811 us | 14.92 |
| differentiate.jacobian 5 | 486 us | 30.1 us | 16.15 |
| stats.skew 1e6 | 35.2 ms | 1.96 ms | 17.92 |
| integrate.quad oscillatory | 332 us | 15.1 us | 21.98 |
| integrate.quad sin | 248 us | 11.1 us | 22.28 |
| optimize.root hybr 10 | 157 us | 6.73 us | 23.28 |
| optimize.BFGS rosen_der 10 | 1.47 ms | 51.9 us | 28.41 |
| integrate.dblquad exp | 143 us | 4.81 us | 29.64 |
| integrate.tanhsinh exp | 493 us | 13.9 us | 35.55 |
| stats.describe 1e5 | 7.44 ms | 194 us | 38.28 |
| stats.normaltest 1e5 | 7.24 ms | 180 us | 40.22 |
| cluster.leaves_list 500 | 62.2 us | 1.54 us | 40.34 |
| stats.skew 1e5 | 3.64 ms | 85.2 us | 42.71 |
| stats.kurtosis 1e5 | 3.64 ms | 85.2 us | 42.73 |
| stats.bartlett 1e4 | 221 us | 4.93 us | 44.83 |
| stats.jarque_bera 1e5 | 7.2 ms | 125 us | 57.80 |
| integrate.solve_ivp Radau vdp | 43.5 ms | 680 us | 63.97 |
| optimize.brenth | 5.52 us | 84 ns | 65.76 |
| optimize.brentq | 5.66 us | 84 ns | 67.40 |
| optimize.bisect | 26.1 us | 379 ns | 68.91 |
| optimize.linprog 100x200 | 5.69 ms | 80.7 us | 70.49 |
| integrate.solve_ivp DOP853 | 22.7 ms | 284 us | 79.94 |
| signal.bessel sos order 8 | 716 us | 8.75 us | 81.82 |
| integrate.solve_ivp RK23 | 50.9 ms | 606 us | 83.96 |
| optimize.ridder | 8.11 us | 96 ns | 84.48 |
| integrate.solve_ivp RK45 | 23.6 ms | 278 us | 84.82 |
| optimize.BFGS rosen 10 | 5.59 ms | 59.8 us | 93.46 |
| special.struve(1.5) 1e5 | 391 ms | 3.48 ms | 112.19 |
| optimize.Nelder-Mead rosen 5 | 2.35 ms | 20 us | 117.33 |
| integrate.solve_ivp BDF vdp | 32.6 ms | 266 us | 122.61 |
| optimize.fminbound | 31.6 us | 244 ns | 129.40 |
| optimize.linprog 30x50 | 1.04 ms | 7.47 us | 139.70 |
| integrate.quad_vec 3 | 212 us | 1.45 us | 146.72 |
| optimize.minimize_scalar brent | 22.7 us | 152 ns | 149.19 |
| signal.ellip sos order 8 | 287 us | 1.86 us | 153.83 |
| signal.butter bandpass sos order 4 | 247 us | 1.49 us | 166.08 |
| optimize.L-BFGS-B rosen 10 | 3.71 ms | 19.5 us | 190.56 |
| signal.cheby1 sos order 8 | 240 us | 1.2 us | 199.95 |
| signal.cheby2 sos order 8 | 258 us | 1.19 us | 217.69 |
| signal.butter sos order 8 | 235 us | 1.05 us | 223.69 |
| signal.butter ba order 8 | 71.5 us | 289 ns | 247.36 |
| differentiate.derivative sin 1 | 294 us | 848 ns | 346.86 |
| optimize.CG rosen 10 | 38.7 ms | 98.7 us | 391.79 |
| optimize.Powell rosen 5 | 7.74 ms | 17.7 us | 437.72 |
| optimize.newton | 26.3 us | 56 ns | 469.00 |
