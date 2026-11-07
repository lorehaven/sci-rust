447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **2.01**; sci-rs is faster in 298 cases, slower in 149.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 27.2 us | 97.5 us | 0.28 |
| sparse.eigsh 2d 30x30 | 4.92 ms | 16.1 ms | 0.31 |
| linalg.solve_triangular 500 | 71.9 us | 218 us | 0.33 |
| interpolate.splrep 1000 | 66.3 us | 197 us | 0.34 |
| interpolate.make_interp_spline 1000 | 66.8 us | 195 us | 0.34 |
| sparse.reverse_cuthill_mckee 1e4 | 154 us | 434 us | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.85 ms | 5.01 ms | 0.37 |
| ndimage.rank_filter 256x256 | 1.86 ms | 5 ms | 0.37 |
| ndimage.percentile_filter 256x256 | 1.77 ms | 4.67 ms | 0.38 |
| signal.freqz 8192 | 147 us | 387 us | 0.38 |
| signal.oaconvolve 1e6x1e3 | 8.27 ms | 20.9 ms | 0.40 |
| fft.dctn 512x512 | 734 us | 1.83 ms | 0.40 |
| stats.trim_mean 1e5 | 610 us | 1.5 ms | 0.41 |
| signal.medfilt 1e5 | 703 us | 1.71 ms | 0.41 |
| signal.remez 101 | 151 us | 363 us | 0.41 |
| stats.t.ppf(5) 1e5 | 16.5 ms | 38.4 ms | 0.43 |
| sparse.svds 2d 30x30 | 7.43 ms | 17.1 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.21 ms | 2.76 ms | 0.44 |
| special.betainc(2,3) 1e6 | 17.9 ms | 40.6 ms | 0.44 |
| signal.sosfreqz 8192 | 599 us | 1.33 ms | 0.45 |
| special.betainc 1e5 | 1.84 ms | 4.02 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.47 ms | 9.41 ms | 0.47 |
| optimize.curve_fit exp 1000 | 169 us | 354 us | 0.48 |
| special.betainc(2,3) 1e3 | 18.7 us | 39.2 us | 0.48 |
| special.softmax 1e6 | 930 us | 1.95 ms | 0.48 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 2.73 ms | 0.48 |
| cluster.linkage complete 1000 | 3 ms | 5.82 ms | 0.52 |
| stats.beta.cdf(2,3) 1e5 | 2.18 ms | 4.12 ms | 0.53 |
| signal.spectrogram 1e5 | 523 us | 987 us | 0.53 |
| interpolate.CubicSpline eval 1e6 | 4.16 ms | 7.7 ms | 0.54 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.28 ms | 9.67 ms | 0.55 |
| cluster.linkage average 1000 | 3.13 ms | 5.71 ms | 0.55 |
| cluster.linkage ward 1000 | 3.5 ms | 6.34 ms | 0.55 |
| signal.medfilt2d 256x256 | 2.81 ms | 5.06 ms | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 827 us | 1.49 ms | 0.56 |
| spatial.Voronoi 1000 | 2.34 ms | 4.2 ms | 0.56 |
| stats.f.cdf(4,6) 1e5 | 2.24 ms | 3.99 ms | 0.56 |
| cluster.cophenet 500 | 165 us | 290 us | 0.57 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.62 ms | 4.46 ms | 0.59 |
| special.erfcx 1e5 | 225 us | 376 us | 0.60 |
| integrate.cumulative_trapezoid 1e6 | 2.69 ms | 4.49 ms | 0.60 |
| ndimage.maximum_filter 512x512 | 2.11 ms | 3.52 ms | 0.60 |
| fft.dct type2 1e6 | 5.92 ms | 9.84 ms | 0.60 |
| interpolate.CubicSpline construct 1e5 | 1.51 ms | 2.48 ms | 0.61 |
| linalg.solve_banded 1e5 | 960 us | 1.57 ms | 0.61 |
| signal.find_peaks 1e5 | 158 us | 257 us | 0.61 |
| special.roots_laguerre 500 | 3.31 ms | 5.31 ms | 0.62 |
| special.roots_legendre 1000 | 13.6 ms | 21.5 ms | 0.63 |
| spatial.squareform 1000 | 252 us | 397 us | 0.64 |
| fftpack.shift 1e5 | 821 us | 1.29 ms | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.77 ms | 9.03 ms | 0.64 |
| sparse.csr tocsc 1e4 | 56.6 us | 88.6 us | 0.64 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 3.54 ms | 0.64 |
| cluster.linkage ward 300 | 373 us | 580 us | 0.64 |
| spatial.pdist correlation 1000x10 | 817 us | 1.25 ms | 0.65 |
| fft.dct type1 1e5 | 2.22 ms | 3.39 ms | 0.66 |
| special.betaincinv(2,3) 1e5 | 34.7 ms | 52.5 ms | 0.66 |
| spatial.pdist cosine 1000x10 | 797 us | 1.2 ms | 0.66 |
| differentiate.derivative sin 1e3 | 1.05 ms | 1.58 ms | 0.67 |
| stats.beta.ppf(2,3) 1e5 | 35.3 ms | 52.6 ms | 0.67 |
| sparse.csgraph.floyd_warshall 300 | 9.43 ms | 14 ms | 0.68 |
| fft.fft2 256x256 | 153 us | 225 us | 0.68 |
| ndimage.spline_filter 256x256 | 687 us | 993 us | 0.69 |
| ndimage.label 512x512 | 629 us | 903 us | 0.70 |
| interpolate.CubicSpline 2000 eval 1e5 | 516 us | 741 us | 0.70 |
| fftpack.dst 1e5 | 460 us | 657 us | 0.70 |
| sparse.csr transpose 1e4 | 62.2 us | 88.2 us | 0.70 |
| cluster.vq 1e5 | 1.97 ms | 2.78 ms | 0.71 |
| signal.upfirdn 1e4 | 50.9 us | 71.7 us | 0.71 |
| special.softmax 1e5 | 100 us | 140 us | 0.71 |
| special.dawsn 1e5 | 271 us | 379 us | 0.71 |
| fft.fftn 64x64x64 | 788 us | 1.1 ms | 0.71 |
| special.erfinv 1e5 | 586 us | 817 us | 0.72 |
| cluster.linkage centroid 1000 | 4.22 ms | 5.83 ms | 0.72 |
| fft.dst type2 1e5 | 470 us | 649 us | 0.72 |
| optimize.nnls 200x100 | 13.7 us | 18.6 us | 0.74 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 3.09 ms | 0.74 |
| special.log_softmax 1e5 | 97.9 us | 132 us | 0.74 |
| signal.lfilter 1e6 | 3.66 ms | 4.82 ms | 0.76 |
| signal.lfilter 1e5 | 367 us | 483 us | 0.76 |
| fftpack.cs_diff 1e5 | 808 us | 1.05 ms | 0.77 |
| special.roots_laguerre 100 | 159 us | 206 us | 0.77 |
| ndimage.white_tophat 256x256 | 909 us | 1.18 ms | 0.77 |
| signal.filtfilt 1e5 | 781 us | 1.01 ms | 0.77 |
| stats.gmean 1e5 | 145 us | 187 us | 0.77 |
| special.stdtr(5) 1e5 | 7.17 ms | 9.25 ms | 0.78 |
| ndimage.grey_erosion 256x256 | 452 us | 580 us | 0.78 |
| ndimage.grey_opening 256x256 | 903 us | 1.16 ms | 0.78 |
| integrate.trapezoid 1e6 | 544 us | 692 us | 0.79 |
| fft.fft2 1024x1024 | 3.03 ms | 3.81 ms | 0.79 |
| ndimage.affine_transform 256x256 | 3.15 ms | 3.94 ms | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.2 ms | 1.5 ms | 0.80 |
| special.roots_legendre 100 | 172 us | 214 us | 0.81 |
| fftpack.rfft 1e6 | 4.76 ms | 5.84 ms | 0.82 |
| fftpack.dct 1e5 | 448 us | 545 us | 0.82 |
| sparse.csr matvec 1e4 | 16.5 us | 20.1 us | 0.82 |
| integrate.simpson 1e6 | 406 us | 493 us | 0.82 |
| fftpack.diff 1e5 | 809 us | 980 us | 0.83 |
| fftpack.irfft 1e5 | 414 us | 502 us | 0.83 |
| special.expit 1e5 | 317 us | 383 us | 0.83 |
| fft.dct 1e5 | 456 us | 548 us | 0.83 |
| sparse.csr matmul 1e4 | 404 us | 485 us | 0.83 |
| fftpack.tilbert 1e5 | 812 us | 975 us | 0.83 |
| signal.resample_poly 1e4 | 126 us | 151 us | 0.83 |
| stats.t.cdf(5) 1e5 | 9.47 ms | 11.3 ms | 0.84 |
| linalg.sqrtm 100 | 1.99 ms | 2.38 ms | 0.84 |
| fft.dct type3 1e5 | 455 us | 542 us | 0.84 |
| ndimage.rotate 128x128 | 874 us | 1.04 ms | 0.84 |
| special.logit 1e5 | 345 us | 408 us | 0.85 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 195 us | 230 us | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.3 ms | 40.4 ms | 0.85 |
| special.airy 1e5 | 16.7 ms | 19.4 ms | 0.86 |
| special.yv(1.5) 1e5 | 9.61 ms | 11.2 ms | 0.86 |
| fft.idct type2 1e5 | 474 us | 549 us | 0.86 |
| fftpack.rfft 1e5 | 400 us | 463 us | 0.86 |
| ndimage.morphological_gradient 256x256 | 879 us | 1.01 ms | 0.87 |
| special.roots_jacobi 200 | 843 us | 964 us | 0.87 |
| spatial.procrustes 1000x3 | 58.2 us | 66.5 us | 0.88 |
| special.kv(2.5) 1e5 | 6.89 ms | 7.85 ms | 0.88 |
| fft.fft2 512x512 | 640 us | 725 us | 0.88 |
| ndimage.map_coordinates 128x128 2e4 | 908 us | 1.03 ms | 0.88 |
| cluster.kmeans 1e4 | 2.39 ms | 2.7 ms | 0.89 |
| fftpack.hilbert 1e5 | 808 us | 911 us | 0.89 |
| cluster.kmeans2 1e4 | 1.3 ms | 1.47 ms | 0.89 |
| fft.rfft2 256x256 | 130 us | 145 us | 0.89 |
| fft.rfft2 512x512 | 561 us | 626 us | 0.90 |
| fft.rfft2 1024x1024 | 2.42 ms | 2.65 ms | 0.91 |
| fft.fft 1e6 | 5.34 ms | 5.81 ms | 0.92 |
| interpolate.interp1d linear eval 1e6 | 1.76 ms | 1.88 ms | 0.93 |
| integrate.trapezoid 1e5 | 59.5 us | 63.6 us | 0.93 |
| linalg.norm 500 | 119 us | 126 us | 0.94 |
| special.ndtri 1e5 | 593 us | 630 us | 0.94 |
| sparse.diags 1e5 | 411 us | 430 us | 0.96 |
| special.erfcinv 1e5 | 770 us | 805 us | 0.96 |
| stats.ecdf 1e5 | 1.47 ms | 1.53 ms | 0.96 |
| sparse.csgraph.breadth_first_order 1e4 | 32.2 us | 33.1 us | 0.97 |
| fft.fht 1e4 | 528 us | 543 us | 0.97 |
| fft.fft 1e5 | 440 us | 452 us | 0.97 |
| special.iv(2.5) 1e5 | 7.72 ms | 7.93 ms | 0.97 |
| special.erf 1e6 | 7.31 ms | 7.5 ms | 0.97 |
| fft.irfft 1e5 | 437 us | 447 us | 0.98 |
| special.erf 1e5 | 732 us | 747 us | 0.98 |
| stats.kendalltau 2000 | 153 us | 156 us | 0.98 |
| linalg.pinv 200 | 10.2 ms | 10.4 ms | 0.98 |
| signal.hilbert 1e5 | 1.23 ms | 1.24 ms | 0.99 |
| fftpack.fft 1e5 | 441 us | 443 us | 1.00 |
| signal.fftconvolve 1e5x1e3 | 1.46 ms | 1.46 ms | 1.00 |
| special.ndtr 1e5 | 760 us | 763 us | 1.00 |
| sparse.gmres 2d 100x100 | 104 ms | 104 ms | 1.00 |
| cluster.linkage single 1000 | 1.06 ms | 1.05 ms | 1.01 |
| special.k0 1e5 | 2.12 ms | 2.1 ms | 1.01 |
| special.k1 1e5 | 2.14 ms | 2.12 ms | 1.01 |
| special.expn(2) 1e5 | 11.4 ms | 11.3 ms | 1.01 |
| special.erfi 1e5 | 585 us | 575 us | 1.02 |
| signal.detrend 1e5 | 1.07 ms | 1.05 ms | 1.02 |
| fft.dct type4 1e5 | 435 us | 426 us | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.48 ms | 5.37 ms | 1.02 |
| special.i0e 1e5 | 1.95 ms | 1.9 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.6 ms | 5.44 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 56.1 ms | 54.4 ms | 1.03 |
| fft.rfft 1e6 | 4.99 ms | 4.82 ms | 1.03 |
| fft.rfft 1e5 | 423 us | 409 us | 1.04 |
| signal.resample 1e5 | 687 us | 661 us | 1.04 |
| linalg.svd 50 | 250 us | 241 us | 1.04 |
| signal.sosfilt 1e5 | 427 us | 411 us | 1.04 |
| special.i1 1e5 | 2.23 ms | 2.15 ms | 1.04 |
| special.erfc 1e5 | 692 us | 665 us | 1.04 |
| ndimage.binary_fill_holes 256x256 | 542 us | 516 us | 1.05 |
| integrate.cumulative_trapezoid 1e5 | 276 us | 261 us | 1.06 |
| fft.dct type2 1e3 | 4.76 us | 4.48 us | 1.06 |
| linalg.solve_sylvester 100 | 4.37 ms | 4.1 ms | 1.07 |
| special.erf 1e3 | 7.99 us | 7.5 us | 1.07 |
| ndimage.median_filter 128x128 k3 | 215 us | 201 us | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.6 ms | 11.7 ms | 1.08 |
| special.roots_hermite 100 | 135 us | 124 us | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6 ms | 5.53 ms | 1.09 |
| sparse.bicgstab 2d 100x100 | 10.6 ms | 9.73 ms | 1.09 |
| optimize.linear_sum_assignment 500 | 690 us | 634 us | 1.09 |
| ndimage.shift 256x256 | 2.62 ms | 2.41 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.2 ms | 10.2 ms | 1.09 |
| special.gammaincinv(2.5) 1e5 | 26.2 ms | 23.9 ms | 1.09 |
| fft.fft 10007 | 287 us | 262 us | 1.09 |
| spatial.cdist cityblock 1000x800 | 1.2 ms | 1.09 ms | 1.10 |
| special.i0 1e5 | 2.33 ms | 2.12 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 26.6 ms | 24 ms | 1.11 |
| linalg.polar 200 | 11.4 ms | 10.3 ms | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.1 ms | 2.77 ms | 1.12 |
| spatial.pdist cityblock 1000x10 | 763 us | 680 us | 1.12 |
| ndimage.median_filter 512x512 k3 | 3.5 ms | 3.11 ms | 1.12 |
| spatial.pdist sqeuclidean 1000x10 | 771 us | 682 us | 1.13 |
| spatial.KDTree query_pairs 2000 | 400 us | 353 us | 1.13 |
| special.j1 1e5 | 869 us | 764 us | 1.14 |
| sparse.minres 2d 100x100 | 6.96 ms | 6.09 ms | 1.14 |
| fft.ifft 1e5 | 763 us | 668 us | 1.14 |
| stats.chi2.ppf(4) 1e5 | 20.5 ms | 17.9 ms | 1.14 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.9 ms | 28.7 ms | 1.15 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 445 us | 388 us | 1.15 |
| linalg.solve_continuous_lyapunov 100 | 2.86 ms | 2.49 ms | 1.15 |
| special.sici 1e5 | 1.17 ms | 1.01 ms | 1.16 |
| linalg.sqrtm 200 | 16.9 ms | 14.5 ms | 1.16 |
| special.spence 1e5 | 1.02 ms | 874 us | 1.16 |
| linalg.eigh 200 | 9.12 ms | 7.81 ms | 1.17 |
| linalg.solve_banded 1e3 | 18.3 us | 15.7 us | 1.17 |
| optimize.isotonic_regression 1e5 | 165 us | 142 us | 1.17 |
| signal.sosfiltfilt 1e5 | 1.01 ms | 861 us | 1.17 |
| interpolate.pchip construct 1e5 | 890 us | 759 us | 1.17 |
| sparse.cg 2d 100x100 | 7.31 ms | 6.23 ms | 1.17 |
| special.loggamma 1e5 | 697 us | 594 us | 1.17 |
| special.gamma 1e5 | 483 us | 410 us | 1.18 |
| special.gammaln 1e5 | 673 us | 570 us | 1.18 |
| special.gammaln 1e6 | 6.78 ms | 5.73 ms | 1.18 |
| special.j0 1e5 | 902 us | 760 us | 1.19 |
| interpolate.akima construct 1e5 | 1.02 ms | 853 us | 1.19 |
| linalg.eig 50 | 239 us | 199 us | 1.20 |
| fft.fft 1e3 | 4.35 us | 3.63 us | 1.20 |
| special.log_ndtr 1e5 | 1.23 ms | 1.02 ms | 1.20 |
| signal.lfilter 1e3 | 5.87 us | 4.88 us | 1.20 |
| special.y1 1e5 | 1.15 ms | 941 us | 1.22 |
| linalg.eigvalsh 200 | 1.49 ms | 1.21 ms | 1.23 |
| sparse.coo tocsr 8e4 | 281 us | 227 us | 1.24 |
| spatial.KDTree query 300 of 3000 | 283 us | 228 us | 1.24 |
| stats.t.pdf(5) 1e5 | 2.43 ms | 1.96 ms | 1.24 |
| linalg.cholesky 200 | 336 us | 270 us | 1.24 |
| special.ellipe 1e5 | 726 us | 581 us | 1.25 |
| optimize.linear_sum_assignment 100 | 34.6 us | 27.7 us | 1.25 |
| linalg.norm 200 | 19.9 us | 15.4 us | 1.29 |
| special.gammaln 1e3 | 7.51 us | 5.79 us | 1.30 |
| special.y0 1e5 | 1.17 ms | 900 us | 1.30 |
| linalg.eigvals 200 | 7 ms | 5.34 ms | 1.31 |
| fft.rfft 1e3 | 4.34 us | 3.3 us | 1.32 |
| stats.yeojohnson 1e4 | 2.32 ms | 1.76 ms | 1.32 |
| special.gamma 1e3 | 5.49 us | 4.15 us | 1.32 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 406 ms | 306 ms | 1.32 |
| linalg.inv 50 | 40.6 us | 30.4 us | 1.34 |
| spatial.KDTree query 1e4 of 1e4 | 8.16 ms | 6 ms | 1.36 |
| ndimage.zoom 128x128 x2 | 2.18 ms | 1.6 ms | 1.36 |
| cluster.whiten 1e5 | 2.23 ms | 1.63 ms | 1.36 |
| linalg.eigh 500 | 86 ms | 62.9 ms | 1.37 |
| special.psi 1e5 | 666 us | 486 us | 1.37 |
| linalg.eigvalsh 500 | 18.2 ms | 13.2 ms | 1.38 |
| sparse.kron 100 | 208 us | 149 us | 1.39 |
| linalg.solve_toeplitz 5000 | 22 ms | 15.8 ms | 1.40 |
| linalg.solve_toeplitz 1000 | 888 us | 629 us | 1.41 |
| linalg.solve_discrete_lyapunov 100 | 4.4 ms | 3.09 ms | 1.43 |
| signal.wiener 1e4 | 65 us | 45.3 us | 1.43 |
| stats.energy_distance 1e5 | 17.5 ms | 12.1 ms | 1.44 |
| special.jn_zeros 200 | 1.62 ms | 1.12 ms | 1.44 |
| stats.wasserstein_distance 1e5 | 17.6 ms | 12.2 ms | 1.44 |
| linalg.cholesky 500 | 4.62 ms | 3.21 ms | 1.44 |
| stats.norm.sf 1e5 | 1.1 ms | 753 us | 1.46 |
| signal.fftconvolve 1e3x1e2 | 26.2 us | 17.9 us | 1.46 |
| stats.norm.ppf 1e5 | 1.06 ms | 724 us | 1.47 |
| optimize.lsq_linear 200x100 | 959 us | 648 us | 1.48 |
| signal.decimate 1e5 | 1.3 ms | 870 us | 1.49 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.88 ms | 3.92 ms | 1.50 |
| cluster.fcluster maxclust 500 | 57.3 us | 38.2 us | 1.50 |
| ndimage.distance_transform_edt 128x128 | 287 us | 189 us | 1.52 |
| stats.gamma.pdf(2.5) 1e5 | 1.68 ms | 1.11 ms | 1.52 |
| stats.norm.cdf 1e5 | 1.1 ms | 714 us | 1.54 |
| special.fresnel 1e5 | 2.5 ms | 1.62 ms | 1.54 |
| linalg.logm 100 | 10.1 ms | 6.55 ms | 1.55 |
| linalg.eig 200 | 15 ms | 9.7 ms | 1.55 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 949 us | 1.55 |
| stats.kruskal 1e4 | 1.61 ms | 1.03 ms | 1.55 |
| special.exp1 1e5 | 16.5 ms | 10.6 ms | 1.56 |
| sparse.spsolve 2d 60x60 | 3.38 ms | 2.14 ms | 1.58 |
| stats.tukey_hsd 1e3 | 25.1 ms | 15.8 ms | 1.59 |
| stats.sigmaclip 1e5 | 120 us | 74.9 us | 1.60 |
| signal.savgol_filter 1e5 | 477 us | 298 us | 1.60 |
| linalg.svdvals 200 | 3.82 ms | 2.38 ms | 1.61 |
| ndimage.gaussian_filter1d 512x512 | 1.06 ms | 654 us | 1.62 |
| stats.mannwhitneyu 1e5 | 12.2 ms | 7.54 ms | 1.62 |
| special.expi 1e5 | 8.25 ms | 4.91 ms | 1.68 |
| stats.norm.pdf 1e5 | 516 us | 307 us | 1.68 |
| linalg.solve pos 200 | 444 us | 263 us | 1.69 |
| linalg.schur 200 | 12.7 ms | 7.54 ms | 1.69 |
| stats.iqr 1e5 | 443 us | 256 us | 1.73 |
| stats.siegelslopes 1e3 | 5.7 ms | 3.28 ms | 1.74 |
| special.ellipk 1e5 | 800 us | 459 us | 1.75 |
| cluster.optimal_leaf_ordering 200 | 5.59 ms | 3.2 ms | 1.75 |
| optimize.root hybr 50 | 579 us | 331 us | 1.75 |
| linalg.null_space 200 | 7.95 ms | 4.52 ms | 1.76 |
| stats.expon.ppf 1e5 | 758 us | 431 us | 1.76 |
| linalg.svd 200 | 7.94 ms | 4.51 ms | 1.76 |
| integrate.romb 65537 | 65.7 us | 37.1 us | 1.77 |
| integrate.simpson 1e5 | 80.2 us | 45.2 us | 1.78 |
| special.logsumexp 1e5 | 215 us | 121 us | 1.78 |
| stats.laplace.pdf 1e5 | 486 us | 270 us | 1.80 |
| stats.norm.cdf 1e6 | 13.7 ms | 7.55 ms | 1.82 |
| sparse.csgraph.dijkstra all 1000 | 80 ms | 44.1 ms | 1.82 |
| spatial.KDTree build 1e4 | 1.34 ms | 733 us | 1.83 |
| linalg.lstsq 400x200 | 7.73 ms | 4.21 ms | 1.84 |
| stats.pearsonr 1e5 | 351 us | 190 us | 1.85 |
| ndimage.gaussian_filter 128x128 | 147 us | 79.3 us | 1.85 |
| optimize.least_squares exp 1000 | 486 us | 261 us | 1.86 |
| linalg.hessenberg 200 | 4.46 ms | 2.32 ms | 1.92 |
| special.beta(2.5) 1e5 | 2.43 ms | 1.26 ms | 1.93 |
| sparse.csgraph.johnson 300 | 7.29 ms | 3.76 ms | 1.94 |
| linalg.solve 50 | 30.1 us | 15.3 us | 1.97 |
| linalg.expm 50 | 385 us | 194 us | 1.99 |
| linalg.qr 200 | 2.8 ms | 1.4 ms | 2.00 |
| signal.convolve2d 128x128 | 468 us | 233 us | 2.01 |
| ndimage.sum_labels 256x256 | 193 us | 95.8 us | 2.02 |
| linalg.solve pos 500 | 6.39 ms | 3.16 ms | 2.02 |
| signal.convolve2d 512x512 | 7.19 ms | 3.54 ms | 2.03 |
| linalg.svd 500 | 106 ms | 51.4 ms | 2.06 |
| special.zeta 1e5 | 1.23 ms | 590 us | 2.08 |
| linalg.svdvals 500 | 45.6 ms | 21.9 ms | 2.08 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.71 ms | 1.3 ms | 2.09 |
| special.zetac 1e5 | 1.2 ms | 565 us | 2.13 |
| stats.logistic.cdf 1e5 | 722 us | 332 us | 2.17 |
| linalg.det 200 | 617 us | 277 us | 2.22 |
| stats.linregress 1e5 | 335 us | 150 us | 2.23 |
| linalg.sinm 100 | 11.1 ms | 4.97 ms | 2.23 |
| linalg.lu_factor 200 | 617 us | 274 us | 2.25 |
| ndimage.correlate1d 512x512 | 595 us | 256 us | 2.33 |
| stats.ks_2samp 1e5 | 20.2 ms | 8.55 ms | 2.37 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.01 ms | 1.27 ms | 2.37 |
| stats.ranksums 1e5 | 11.7 ms | 4.93 ms | 2.37 |
| stats.rankdata 1e5 | 5.25 ms | 2.21 ms | 2.38 |
| linalg.expm 500 | 418 ms | 175 ms | 2.38 |
| stats.binned_statistic 1e5 | 956 us | 400 us | 2.39 |
| spatial.cdist euclidean 500x400 | 283 us | 118 us | 2.39 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.33 ms | 553 us | 2.41 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 531 us | 2.42 |
| special.logsumexp 1e6 | 4.74 ms | 1.94 ms | 2.44 |
| linalg.qr 500 | 44.2 ms | 18.1 ms | 2.44 |
| interpolate.BarycentricInterpolator 200 | 5.95 ms | 2.42 ms | 2.45 |
| stats.zscore 1e6 | 1.43 ms | 575 us | 2.49 |
| spatial.pdist euclidean 2000x3 | 2.77 ms | 1.1 ms | 2.53 |
| spatial.KDTree count_neighbors 2000 | 752 us | 295 us | 2.55 |
| spatial.pdist 500x3 | 183 us | 70.8 us | 2.59 |
| spatial.ConvexHull 1e5 | 7.03 ms | 2.7 ms | 2.60 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.11 ms | 425 us | 2.61 |
| stats.spearmanr 1e5 | 12 ms | 4.61 ms | 2.61 |
| special.jv 1e5 | 31.7 ms | 12.1 ms | 2.63 |
| sparse.cg tridiagonal 2000 | 236 us | 89.7 us | 2.63 |
| signal.firwin 1001 | 60.3 us | 22.9 us | 2.63 |
| special.jv(2.5) 1e3 | 320 us | 118 us | 2.71 |
| linalg.expm 200 | 27.2 ms | 10 ms | 2.71 |
| stats.shapiro 4000 | 142 us | 52 us | 2.73 |
| ndimage.correlate 256x256 | 438 us | 158 us | 2.77 |
| linalg.solve 200 | 768 us | 277 us | 2.77 |
| ndimage.convolve 256x256 | 438 us | 157 us | 2.78 |
| stats.median_abs_deviation 1e5 | 873 us | 310 us | 2.81 |
| interpolate.splev 1e5 | 2.56 ms | 907 us | 2.83 |
| interpolate.BSpline eval 1e5 | 2.59 ms | 910 us | 2.85 |
| linalg.inv 500 | 26.9 ms | 9.11 ms | 2.95 |
| linalg.det 500 | 8.93 ms | 2.96 ms | 3.02 |
| stats.mood 1e4 | 1.01 ms | 335 us | 3.03 |
| linalg.lu_factor 500 | 8.93 ms | 2.93 ms | 3.04 |
| sparse.spsolve 2d 30x30 | 704 us | 226 us | 3.12 |
| linalg.inv 200 | 2.01 ms | 643 us | 3.12 |
| sparse.splu 2d 30x30 | 709 us | 227 us | 3.13 |
| stats.hmean 1e5 | 162 us | 51.6 us | 3.14 |
| signal.correlate 1e4x1e2 | 258 us | 81 us | 3.19 |
| signal.convolve 1e4x1e2 | 256 us | 80.2 us | 3.19 |
| signal.welch 1e6 | 22.9 ms | 7.1 ms | 3.23 |
| linalg.solve 500 | 9.57 ms | 2.93 ms | 3.27 |
| stats.norm.cdf 1e3 | 24.9 us | 7.59 us | 3.28 |
| stats.zscore 1e5 | 195 us | 58.4 us | 3.34 |
| stats.ks_1samp 1e5 | 5.23 ms | 1.56 ms | 3.35 |
| spatial.Delaunay 2000 | 2.48 ms | 708 us | 3.50 |
| stats.theilslopes 1e3 | 31.6 ms | 8.6 ms | 3.67 |
| spatial.ConvexHull 1e4 | 732 us | 178 us | 4.11 |
| ndimage.gaussian_filter 512x512 | 3.54 ms | 849 us | 4.18 |
| ndimage.gaussian_filter 1024x1024 | 13.9 ms | 3.21 ms | 4.31 |
| signal.coherence 1e5 | 24.2 ms | 5.57 ms | 4.34 |
| stats.boxcox 1e4 | 5.71 ms | 1.3 ms | 4.39 |
| special.roots_hermite 500 | 1.09 ms | 246 us | 4.42 |
| differentiate.hessian 4 | 7.44 ms | 1.66 ms | 4.49 |
| stats.ttest_rel 1e5 | 264 us | 56.9 us | 4.64 |
| spatial.distance_matrix 500x400 | 3.02 ms | 649 us | 4.65 |
| stats.variation 1e5 | 187 us | 40 us | 4.67 |
| stats.sem 1e5 | 141 us | 30.1 us | 4.69 |
| stats.levene 1e4 | 323 us | 63.3 us | 5.11 |
| stats.ttest_ind 1e5 | 426 us | 81.5 us | 5.22 |
| stats.ttest_ind welch 1e5 | 424 us | 80.9 us | 5.25 |
| interpolate.make_smoothing_spline 300 | 1.48 ms | 247 us | 6.00 |
| stats.ttest_1samp 1e5 | 260 us | 40.6 us | 6.41 |
| signal.csd 1e5 | 12 ms | 1.86 ms | 6.46 |
| sparse.spsolve tridiagonal 2000 | 243 us | 37.6 us | 6.47 |
| ndimage.laplace 512x512 | 2.17 ms | 335 us | 6.49 |
| stats.norm.logpdf 1e5 | 518 us | 75.8 us | 6.83 |
| stats.f_oneway 1e4 | 196 us | 28.4 us | 6.89 |
| signal.welch 2e4 | 1.28 ms | 180 us | 7.10 |
| spatial.Delaunay 200 | 234 us | 32.9 us | 7.13 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12 ms | 1.63 ms | 7.37 |
| stats.shapiro 1e3 | 89.6 us | 12 us | 7.45 |
| interpolate.griddata linear 2000 eval 1e4 | 12 ms | 1.6 ms | 7.51 |
| ndimage.uniform_filter 1024x1024 | 10.2 ms | 1.35 ms | 7.58 |
| ndimage.binary_dilation 512x512 | 675 us | 88.6 us | 7.62 |
| optimize.direct rosen 2 | 3.89 ms | 506 us | 7.69 |
| ndimage.prewitt 512x512 | 1.87 ms | 230 us | 8.15 |
| ndimage.binary_erosion 512x512 | 731 us | 89.5 us | 8.17 |
| ndimage.uniform_filter 512x512 | 2.63 ms | 312 us | 8.44 |
| signal.periodogram 1e5 | 5.03 ms | 540 us | 9.31 |
| ndimage.binary_opening 512x512 | 1.77 ms | 179 us | 9.88 |
| ndimage.sobel 512x512 | 2.23 ms | 220 us | 10.14 |
| stats.wilcoxon 1e3 | 207 us | 18.6 us | 11.16 |
| integrate.odeint 200 | 2.62 ms | 235 us | 11.19 |
| differentiate.jacobian 5 | 484 us | 43.2 us | 11.20 |
| integrate.fixed_quad 100 | 9.04 us | 773 ns | 11.69 |
| signal.firwin 101 | 30.5 us | 2.35 us | 12.99 |
| stats.skew 1e6 | 35.1 ms | 2.1 ms | 16.70 |
| optimize.root hybr 10 | 159 us | 9.18 us | 17.33 |
| integrate.quad oscillatory | 342 us | 15.1 us | 22.63 |
| integrate.quad sin | 275 us | 11.1 us | 24.77 |
| stats.describe 1e5 | 7.42 ms | 277 us | 26.82 |
| stats.bartlett 1e4 | 220 us | 8.16 us | 26.91 |
| optimize.BFGS rosen_der 10 | 1.5 ms | 51.4 us | 29.15 |
| integrate.dblquad exp | 151 us | 4.85 us | 31.21 |
| stats.skew 1e5 | 3.63 ms | 113 us | 32.02 |
| stats.normaltest 1e5 | 7.25 ms | 216 us | 33.54 |
| stats.kurtosis 1e5 | 3.63 ms | 105 us | 34.48 |
| integrate.tanhsinh exp | 489 us | 13.4 us | 36.41 |
| cluster.leaves_list 500 | 61.5 us | 1.55 us | 39.69 |
| stats.jarque_bera 1e5 | 7.18 ms | 127 us | 56.41 |
| integrate.solve_ivp Radau vdp | 44 ms | 664 us | 66.23 |
| optimize.linprog 100x200 | 5.68 ms | 85.4 us | 66.48 |
| optimize.brenth | 5.7 us | 82 ns | 69.48 |
| optimize.brentq | 5.81 us | 83 ns | 69.99 |
| optimize.bisect | 27 us | 376 ns | 71.73 |
| integrate.solve_ivp DOP853 | 23.3 ms | 299 us | 77.87 |
| integrate.solve_ivp RK45 | 24.1 ms | 279 us | 86.46 |
| signal.bessel sos order 8 | 721 us | 8.34 us | 86.51 |
| integrate.solve_ivp RK23 | 52.5 ms | 606 us | 86.69 |
| optimize.ridder | 8.32 us | 96 ns | 86.70 |
| optimize.BFGS rosen 10 | 5.67 ms | 60.2 us | 94.14 |
| optimize.Nelder-Mead rosen 5 | 2.42 ms | 25.2 us | 95.91 |
| special.struve(1.5) 1e5 | 390 ms | 3.7 ms | 105.23 |
| integrate.solve_ivp BDF vdp | 32.5 ms | 267 us | 121.52 |
| optimize.fminbound | 32 us | 243 ns | 131.80 |
| optimize.linprog 30x50 | 1.05 ms | 7.87 us | 133.52 |
| optimize.minimize_scalar brent | 22.8 us | 151 ns | 150.97 |
| signal.ellip sos order 8 | 286 us | 1.89 us | 151.54 |
| integrate.quad_vec 3 | 219 us | 1.43 us | 152.51 |
| signal.butter bandpass sos order 4 | 252 us | 1.51 us | 167.23 |
| optimize.L-BFGS-B rosen 10 | 3.75 ms | 19.2 us | 195.10 |
| signal.cheby1 sos order 8 | 238 us | 1.16 us | 204.22 |
| differentiate.derivative sin 1 | 293 us | 1.38 us | 212.05 |
| signal.cheby2 sos order 8 | 257 us | 1.18 us | 218.87 |
| signal.butter sos order 8 | 234 us | 1.04 us | 224.18 |
| signal.butter ba order 8 | 72.9 us | 300 ns | 242.98 |
| optimize.CG rosen 10 | 38.9 ms | 99.3 us | 391.38 |
| optimize.Powell rosen 5 | 7.96 ms | 17.1 us | 464.79 |
| optimize.newton | 26.8 us | 55 ns | 486.47 |
