447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.83**; sci-rs is faster in 279 cases, slower in 168.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 197 us | 1.33 ms | 0.15 |
| optimize.lsq_linear 200x100 | 966 us | 6.42 ms | 0.15 |
| optimize.linear_sum_assignment 500 | 690 us | 3.67 ms | 0.19 |
| sparse.csgraph.connected_components 1e4 | 27.5 us | 112 us | 0.25 |
| fft.dctn 512x512 | 740 us | 2.79 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.04 ms | 11.2 ms | 0.27 |
| fft.dct type1 1e5 | 2.22 ms | 7.69 ms | 0.29 |
| interpolate.interp1d linear eval 1e6 | 1.82 ms | 6.28 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 168 us | 579 us | 0.29 |
| ndimage.sum_labels 256x256 | 194 us | 647 us | 0.30 |
| sparse.eigsh 2d 30x30 | 5.02 ms | 16.5 ms | 0.30 |
| linalg.solve_triangular 500 | 72.1 us | 220 us | 0.33 |
| signal.remez 101 | 154 us | 468 us | 0.33 |
| interpolate.make_interp_spline 1000 | 67.1 us | 199 us | 0.34 |
| interpolate.splrep 1000 | 66.6 us | 196 us | 0.34 |
| spatial.Delaunay 2000 | 2.51 ms | 7.19 ms | 0.35 |
| ndimage.rank_filter 256x256 | 1.89 ms | 5.35 ms | 0.35 |
| ndimage.median_filter 256x256 k5 | 1.88 ms | 5.19 ms | 0.36 |
| ndimage.percentile_filter 256x256 | 1.8 ms | 4.97 ms | 0.36 |
| sparse.reverse_cuthill_mckee 1e4 | 158 us | 435 us | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.21 ms | 3.32 ms | 0.36 |
| signal.freqz 8192 | 151 us | 414 us | 0.36 |
| special.softmax 1e6 | 884 us | 2.35 ms | 0.38 |
| signal.medfilt 1e5 | 715 us | 1.86 ms | 0.38 |
| signal.oaconvolve 1e6x1e3 | 8.38 ms | 21.7 ms | 0.39 |
| stats.trim_mean 1e5 | 611 us | 1.52 ms | 0.40 |
| spatial.Voronoi 1000 | 2.33 ms | 5.68 ms | 0.41 |
| spatial.pdist cityblock 1000x10 | 770 us | 1.87 ms | 0.41 |
| fft.fft2 1024x1024 | 3.09 ms | 7.34 ms | 0.42 |
| ndimage.label 512x512 | 636 us | 1.5 ms | 0.42 |
| stats.t.ppf(5) 1e5 | 16.7 ms | 39.1 ms | 0.43 |
| spatial.pdist sqeuclidean 1000x10 | 775 us | 1.81 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.22 ms | 2.82 ms | 0.43 |
| special.betainc(2,3) 1e6 | 18 ms | 41.5 ms | 0.43 |
| sparse.svds 2d 30x30 | 7.52 ms | 17.2 ms | 0.44 |
| fft.fft2 512x512 | 638 us | 1.46 ms | 0.44 |
| signal.sosfreqz 8192 | 607 us | 1.35 ms | 0.45 |
| special.betainc 1e5 | 1.86 ms | 4.12 ms | 0.45 |
| stats.gaussian_kde 1000 | 4.49 ms | 9.54 ms | 0.47 |
| fft.fftn 64x64x64 | 774 us | 1.63 ms | 0.47 |
| special.betainc(2,3) 1e3 | 19.1 us | 40 us | 0.48 |
| interpolate.UnivariateSpline 500 | 1.32 ms | 2.77 ms | 0.48 |
| fft.rfft2 256x256 | 130 us | 271 us | 0.48 |
| fft.fft 1e6 | 5.5 ms | 11.3 ms | 0.49 |
| optimize.curve_fit exp 1000 | 172 us | 353 us | 0.49 |
| fft.fft2 256x256 | 152 us | 306 us | 0.50 |
| spatial.cdist euclidean 500x400 | 291 us | 575 us | 0.51 |
| interpolate.CubicSpline eval 1e6 | 4.09 ms | 8.06 ms | 0.51 |
| signal.medfilt2d 256x256 | 2.74 ms | 5.39 ms | 0.51 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.29 ms | 10.2 ms | 0.52 |
| fft.rfft2 512x512 | 562 us | 1.08 ms | 0.52 |
| stats.beta.cdf(2,3) 1e5 | 2.21 ms | 4.21 ms | 0.52 |
| optimize.linear_sum_assignment 100 | 34.9 us | 66.3 us | 0.53 |
| cluster.linkage complete 1000 | 3.09 ms | 5.77 ms | 0.54 |
| signal.spectrogram 1e5 | 526 us | 978 us | 0.54 |
| special.erfcx 1e5 | 206 us | 380 us | 0.54 |
| fft.fft 10007 | 289 us | 529 us | 0.55 |
| cluster.linkage average 1000 | 3.13 ms | 5.73 ms | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 836 us | 1.51 ms | 0.55 |
| stats.f.cdf(4,6) 1e5 | 2.26 ms | 4.06 ms | 0.56 |
| cluster.linkage ward 1000 | 3.56 ms | 6.35 ms | 0.56 |
| fftpack.dst 1e5 | 466 us | 830 us | 0.56 |
| fft.dst type2 1e5 | 464 us | 825 us | 0.56 |
| fft.rfft2 1024x1024 | 2.48 ms | 4.41 ms | 0.56 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.63 ms | 4.54 ms | 0.58 |
| cluster.linkage ward 300 | 373 us | 635 us | 0.59 |
| cluster.cophenet 500 | 167 us | 281 us | 0.59 |
| spatial.pdist euclidean 2000x3 | 2.82 ms | 4.71 ms | 0.60 |
| fft.dct type2 1e6 | 5.97 ms | 9.94 ms | 0.60 |
| linalg.solve_banded 1e5 | 972 us | 1.6 ms | 0.61 |
| special.roots_laguerre 500 | 3.32 ms | 5.45 ms | 0.61 |
| interpolate.CubicSpline construct 1e5 | 1.52 ms | 2.5 ms | 0.61 |
| spatial.squareform 1000 | 254 us | 415 us | 0.61 |
| special.roots_legendre 1000 | 13.6 ms | 22 ms | 0.62 |
| spatial.pdist 500x3 | 186 us | 296 us | 0.63 |
| fftpack.shift 1e5 | 830 us | 1.32 ms | 0.63 |
| fft.dct type3 1e5 | 453 us | 714 us | 0.63 |
| fft.dct 1e5 | 455 us | 715 us | 0.64 |
| fftpack.dct 1e5 | 454 us | 713 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.85 ms | 9.15 ms | 0.64 |
| sparse.csr tocsc 1e4 | 57.5 us | 89.7 us | 0.64 |
| differentiate.derivative sin 1e3 | 1.05 ms | 1.63 ms | 0.65 |
| ndimage.maximum_filter 512x512 | 2.15 ms | 3.3 ms | 0.65 |
| special.betaincinv(2,3) 1e5 | 35 ms | 53.4 ms | 0.65 |
| fft.idct type2 1e5 | 473 us | 717 us | 0.66 |
| interpolate.CubicSpline 2000 eval 1e5 | 523 us | 791 us | 0.66 |
| special.dawsn 1e5 | 256 us | 385 us | 0.66 |
| stats.beta.ppf(2,3) 1e5 | 35.7 ms | 53.4 ms | 0.67 |
| sparse.csgraph.floyd_warshall 300 | 9.62 ms | 14.4 ms | 0.67 |
| spatial.pdist cosine 1000x10 | 806 us | 1.2 ms | 0.67 |
| ndimage.minimum_filter 512x512 | 2.28 ms | 3.36 ms | 0.68 |
| fft.fft 1e5 | 448 us | 652 us | 0.69 |
| signal.find_peaks 1e5 | 170 us | 247 us | 0.69 |
| fftpack.fft 1e5 | 446 us | 642 us | 0.70 |
| sparse.csr transpose 1e4 | 62.8 us | 90 us | 0.70 |
| special.softmax 1e5 | 100 us | 143 us | 0.70 |
| signal.upfirdn 1e4 | 51.4 us | 73.2 us | 0.70 |
| cluster.vq 1e5 | 1.98 ms | 2.82 ms | 0.70 |
| special.log_softmax 1e5 | 95.8 us | 135 us | 0.71 |
| integrate.trapezoid 1e6 | 522 us | 735 us | 0.71 |
| ndimage.spline_filter 256x256 | 712 us | 997 us | 0.71 |
| fft.dct type2 1e3 | 4.76 us | 6.66 us | 0.72 |
| cluster.linkage centroid 1000 | 4.23 ms | 5.87 ms | 0.72 |
| special.erfinv 1e5 | 599 us | 829 us | 0.72 |
| spatial.pdist correlation 1000x10 | 815 us | 1.12 ms | 0.73 |
| stats.gmean 1e5 | 141 us | 194 us | 0.73 |
| optimize.nnls 200x100 | 13.9 us | 18.8 us | 0.74 |
| signal.lfilter 1e6 | 3.69 ms | 4.93 ms | 0.75 |
| ndimage.white_tophat 256x256 | 922 us | 1.22 ms | 0.76 |
| fftpack.cs_diff 1e5 | 824 us | 1.08 ms | 0.76 |
| special.roots_laguerre 100 | 160 us | 210 us | 0.76 |
| signal.lfilter 1e5 | 374 us | 489 us | 0.76 |
| ndimage.zoom order1 256x256 x2 | 2.33 ms | 3.04 ms | 0.77 |
| signal.filtfilt 1e5 | 794 us | 1.03 ms | 0.77 |
| ndimage.grey_opening 256x256 | 919 us | 1.19 ms | 0.77 |
| special.stdtr(5) 1e5 | 7.27 ms | 9.37 ms | 0.78 |
| ndimage.grey_erosion 256x256 | 460 us | 592 us | 0.78 |
| special.roots_legendre 100 | 173 us | 220 us | 0.79 |
| fftpack.rfft 1e6 | 4.8 ms | 6.03 ms | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.22 ms | 1.53 ms | 0.80 |
| fftpack.diff 1e5 | 816 us | 1.01 ms | 0.81 |
| fftpack.tilbert 1e5 | 819 us | 1 ms | 0.82 |
| fftpack.irfft 1e5 | 422 us | 516 us | 0.82 |
| special.expit 1e5 | 318 us | 387 us | 0.82 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.78 ms | 0.82 |
| signal.resample_poly 1e4 | 127 us | 152 us | 0.83 |
| linalg.sqrtm 100 | 2.02 ms | 2.43 ms | 0.83 |
| integrate.simpson 1e6 | 440 us | 528 us | 0.83 |
| integrate.cumulative_trapezoid 1e6 | 2.77 ms | 3.32 ms | 0.83 |
| ndimage.affine_transform 256x256 | 3.22 ms | 3.86 ms | 0.84 |
| stats.t.cdf(5) 1e5 | 9.57 ms | 11.4 ms | 0.84 |
| signal.hilbert 1e5 | 1.26 ms | 1.5 ms | 0.84 |
| special.roots_jacobi 200 | 847 us | 1.01 ms | 0.84 |
| special.logit 1e5 | 348 us | 413 us | 0.84 |
| sparse.csgraph.breadth_first_order 1e4 | 28.8 us | 34.2 us | 0.84 |
| ndimage.morphological_gradient 256x256 | 873 us | 1.03 ms | 0.85 |
| sparse.csr matvec 1e4 | 17 us | 20.1 us | 0.85 |
| fft.dct type4 1e5 | 450 us | 529 us | 0.85 |
| linalg.norm 500 | 119 us | 140 us | 0.85 |
| ndimage.rotate 128x128 | 887 us | 1.04 ms | 0.85 |
| spatial.pdist minkowski3 1000x10 | 34.7 ms | 40.7 ms | 0.85 |
| sparse.csr matmul 1e4 | 412 us | 482 us | 0.85 |
| special.airy 1e5 | 16.7 ms | 19.5 ms | 0.86 |
| fftpack.rfft 1e5 | 411 us | 479 us | 0.86 |
| special.yv(1.5) 1e5 | 9.88 ms | 11.4 ms | 0.87 |
| special.kv(2.5) 1e5 | 6.97 ms | 8.02 ms | 0.87 |
| fftpack.hilbert 1e5 | 819 us | 936 us | 0.87 |
| ndimage.binary_fill_holes 256x256 | 549 us | 624 us | 0.88 |
| spatial.procrustes 1000x3 | 58.1 us | 66 us | 0.88 |
| ndimage.map_coordinates 128x128 2e4 | 920 us | 1.04 ms | 0.88 |
| cluster.kmeans 1e4 | 2.4 ms | 2.71 ms | 0.89 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.47 ms | 0.90 |
| special.erfcinv 1e5 | 754 us | 814 us | 0.93 |
| special.ndtri 1e5 | 601 us | 639 us | 0.94 |
| integrate.trapezoid 1e5 | 60.6 us | 64.1 us | 0.94 |
| sparse.diags 1e5 | 416 us | 441 us | 0.94 |
| fft.fft 1e3 | 4.33 us | 4.53 us | 0.95 |
| stats.ecdf 1e5 | 1.48 ms | 1.55 ms | 0.96 |
| special.ndtr 1e5 | 767 us | 799 us | 0.96 |
| special.iv(2.5) 1e5 | 7.77 ms | 8.07 ms | 0.96 |
| stats.kendalltau 2000 | 153 us | 159 us | 0.96 |
| special.erf 1e5 | 739 us | 764 us | 0.97 |
| special.erf 1e6 | 7.37 ms | 7.62 ms | 0.97 |
| fft.fht 1e4 | 533 us | 550 us | 0.97 |
| linalg.pinv 200 | 10.4 ms | 10.7 ms | 0.97 |
| ndimage.median_filter 128x128 k3 | 217 us | 219 us | 0.99 |
| special.expn(2) 1e5 | 11.4 ms | 11.5 ms | 0.99 |
| sparse.gmres 2d 100x100 | 106 ms | 106 ms | 1.00 |
| special.erfc 1e5 | 671 us | 669 us | 1.00 |
| signal.fftconvolve 1e5x1e3 | 1.5 ms | 1.49 ms | 1.01 |
| special.erfi 1e5 | 588 us | 583 us | 1.01 |
| fft.irfft 1e5 | 444 us | 439 us | 1.01 |
| special.k0 1e5 | 2.14 ms | 2.1 ms | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.55 ms | 5.45 ms | 1.02 |
| signal.detrend 1e5 | 1.11 ms | 1.08 ms | 1.02 |
| fft.rfft 1e5 | 427 us | 418 us | 1.02 |
| special.k1 1e5 | 2.17 ms | 2.13 ms | 1.02 |
| special.gammainc(2.5) 1e6 | 56.6 ms | 55.4 ms | 1.02 |
| special.gammainc(2.5) 1e5 | 5.69 ms | 5.53 ms | 1.03 |
| fft.rfft 1e6 | 5.22 ms | 5.04 ms | 1.03 |
| special.i0e 1e5 | 1.97 ms | 1.91 ms | 1.03 |
| linalg.svd 50 | 252 us | 243 us | 1.03 |
| signal.sosfilt 1e5 | 431 us | 414 us | 1.04 |
| special.i1 1e5 | 2.25 ms | 2.15 ms | 1.05 |
| signal.resample 1e5 | 693 us | 660 us | 1.05 |
| special.erf 1e3 | 8.01 us | 7.63 us | 1.05 |
| cluster.linkage single 1000 | 1.09 ms | 1.04 ms | 1.05 |
| special.roots_hermite 100 | 135 us | 127 us | 1.07 |
| integrate.cumulative_trapezoid 1e5 | 283 us | 264 us | 1.07 |
| linalg.solve_sylvester 100 | 4.42 ms | 4.11 ms | 1.08 |
| sparse.bicgstab 2d 100x100 | 10.7 ms | 9.87 ms | 1.08 |
| special.gammaincinv(2.5) 1e5 | 26.5 ms | 24.5 ms | 1.08 |
| fft.ifft 1e5 | 773 us | 714 us | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.09 ms | 5.6 ms | 1.09 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.8 ms | 1.09 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 445 us | 406 us | 1.09 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.3 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 26.8 ms | 24.4 ms | 1.10 |
| special.i0 1e5 | 2.34 ms | 2.13 ms | 1.10 |
| sparse.minres 2d 100x100 | 7 ms | 6.34 ms | 1.10 |
| ndimage.median_filter 512x512 k3 | 3.55 ms | 3.18 ms | 1.11 |
| linalg.polar 200 | 11.4 ms | 10.2 ms | 1.12 |
| special.ellipe 1e5 | 663 us | 588 us | 1.13 |
| ndimage.shift 256x256 | 2.68 ms | 2.37 ms | 1.13 |
| special.spence 1e5 | 999 us | 883 us | 1.13 |
| special.j1 1e5 | 874 us | 772 us | 1.13 |
| stats.chi2.ppf(4) 1e5 | 20.8 ms | 18.3 ms | 1.14 |
| spatial.KDTree query_pairs 2000 | 403 us | 353 us | 1.14 |
| stats.chi2.cdf(4) 1e5 | 3.23 ms | 2.81 ms | 1.15 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 890 us | 1.15 |
| linalg.solve_banded 1e3 | 18.4 us | 16 us | 1.15 |
| interpolate.RBFInterpolator 500 eval 1e4 | 34 ms | 29.4 ms | 1.15 |
| special.sici 1e5 | 1.18 ms | 1.02 ms | 1.15 |
| interpolate.pchip construct 1e5 | 898 us | 774 us | 1.16 |
| special.j0 1e5 | 893 us | 770 us | 1.16 |
| linalg.solve_continuous_lyapunov 100 | 2.92 ms | 2.51 ms | 1.16 |
| special.loggamma 1e5 | 709 us | 609 us | 1.16 |
| linalg.sqrtm 200 | 16.8 ms | 14.4 ms | 1.17 |
| linalg.eigh 200 | 9.24 ms | 7.89 ms | 1.17 |
| special.gammaln 1e5 | 687 us | 585 us | 1.17 |
| special.gammaln 1e6 | 6.87 ms | 5.84 ms | 1.18 |
| interpolate.akima construct 1e5 | 1.02 ms | 868 us | 1.18 |
| sparse.cg 2d 100x100 | 7.49 ms | 6.33 ms | 1.18 |
| special.gamma 1e5 | 491 us | 411 us | 1.19 |
| special.log_ndtr 1e5 | 1.24 ms | 1.03 ms | 1.20 |
| special.y1 1e5 | 1.14 ms | 951 us | 1.20 |
| linalg.eig 50 | 238 us | 197 us | 1.21 |
| signal.lfilter 1e3 | 6.01 us | 4.95 us | 1.21 |
| special.jn_zeros 200 | 1.64 ms | 1.34 ms | 1.22 |
| linalg.cholesky 200 | 337 us | 274 us | 1.23 |
| sparse.coo tocsr 8e4 | 281 us | 226 us | 1.24 |
| linalg.eigvalsh 200 | 1.52 ms | 1.22 ms | 1.24 |
| stats.t.pdf(5) 1e5 | 2.5 ms | 2 ms | 1.25 |
| linalg.norm 200 | 20.1 us | 16.1 us | 1.25 |
| special.y0 1e5 | 1.17 ms | 911 us | 1.28 |
| special.gammaln 1e3 | 7.62 us | 5.91 us | 1.29 |
| fft.rfft 1e3 | 4.26 us | 3.3 us | 1.29 |
| spatial.KDTree query 300 of 3000 | 298 us | 230 us | 1.30 |
| stats.yeojohnson 1e4 | 2.32 ms | 1.78 ms | 1.31 |
| linalg.eigvals 200 | 7.06 ms | 5.38 ms | 1.31 |
| special.gamma 1e3 | 5.56 us | 4.2 us | 1.32 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 412 ms | 310 ms | 1.33 |
| spatial.KDTree query 1e4 of 1e4 | 8.14 ms | 6.1 ms | 1.33 |
| linalg.inv 50 | 41.3 us | 30.7 us | 1.34 |
| linalg.eigh 500 | 87.5 ms | 64.5 ms | 1.36 |
| cluster.whiten 1e5 | 2.24 ms | 1.65 ms | 1.36 |
| linalg.eigvalsh 500 | 18.3 ms | 13.3 ms | 1.37 |
| special.psi 1e5 | 674 us | 491 us | 1.37 |
| linalg.solve_toeplitz 5000 | 22.2 ms | 16 ms | 1.38 |
| ndimage.zoom 128x128 x2 | 2.22 ms | 1.59 ms | 1.39 |
| linalg.solve_toeplitz 1000 | 899 us | 640 us | 1.40 |
| signal.wiener 1e4 | 65.2 us | 46.2 us | 1.41 |
| linalg.cholesky 500 | 4.61 ms | 3.26 ms | 1.41 |
| sparse.kron 100 | 212 us | 150 us | 1.42 |
| linalg.solve_discrete_lyapunov 100 | 4.52 ms | 3.16 ms | 1.43 |
| stats.norm.sf 1e5 | 1.11 ms | 768 us | 1.45 |
| signal.fftconvolve 1e3x1e2 | 26.5 us | 18.1 us | 1.46 |
| stats.norm.ppf 1e5 | 1.08 ms | 737 us | 1.46 |
| signal.decimate 1e5 | 1.32 ms | 896 us | 1.47 |
| stats.energy_distance 1e5 | 18 ms | 12.2 ms | 1.47 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.1 ms | 8.15 ms | 1.49 |
| special.ellipk 1e5 | 687 us | 462 us | 1.49 |
| stats.wasserstein_distance 1e5 | 18.3 ms | 12.3 ms | 1.49 |
| interpolate.griddata linear 2000 eval 1e4 | 12.1 ms | 8.09 ms | 1.50 |
| linalg.svdvals 200 | 3.7 ms | 2.47 ms | 1.50 |
| cluster.fcluster maxclust 500 | 58 us | 38.6 us | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.94 ms | 3.93 ms | 1.51 |
| stats.gamma.pdf(2.5) 1e5 | 1.71 ms | 1.13 ms | 1.52 |
| stats.norm.cdf 1e5 | 1.11 ms | 732 us | 1.52 |
| stats.kruskal 1e4 | 1.61 ms | 1.06 ms | 1.52 |
| special.fresnel 1e5 | 2.52 ms | 1.64 ms | 1.54 |
| ndimage.distance_transform_edt 128x128 | 297 us | 192 us | 1.55 |
| stats.tukey_hsd 1e3 | 25.3 ms | 16.3 ms | 1.55 |
| special.exp1 1e5 | 16.6 ms | 10.7 ms | 1.55 |
| linalg.logm 100 | 10.4 ms | 6.62 ms | 1.56 |
| stats.sigmaclip 1e5 | 120 us | 76.3 us | 1.57 |
| linalg.eig 200 | 15.3 ms | 9.7 ms | 1.58 |
| signal.savgol_filter 1e5 | 478 us | 302 us | 1.58 |
| stats.mannwhitneyu 1e5 | 12.4 ms | 7.62 ms | 1.63 |
| sparse.spsolve 2d 60x60 | 3.46 ms | 2.12 ms | 1.63 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 641 us | 1.67 |
| special.expi 1e5 | 8.3 ms | 4.95 ms | 1.68 |
| stats.norm.pdf 1e5 | 529 us | 312 us | 1.69 |
| special.logsumexp 1e5 | 212 us | 125 us | 1.70 |
| linalg.schur 200 | 12.8 ms | 7.56 ms | 1.70 |
| stats.iqr 1e5 | 447 us | 261 us | 1.71 |
| cluster.optimal_leaf_ordering 200 | 5.64 ms | 3.27 ms | 1.72 |
| linalg.null_space 200 | 8.03 ms | 4.63 ms | 1.73 |
| stats.siegelslopes 1e3 | 5.88 ms | 3.38 ms | 1.74 |
| integrate.simpson 1e5 | 80.9 us | 46 us | 1.76 |
| integrate.romb 65537 | 66.2 us | 37.6 us | 1.76 |
| linalg.svd 200 | 8.15 ms | 4.63 ms | 1.76 |
| stats.expon.ppf 1e5 | 760 us | 430 us | 1.77 |
| stats.norm.cdf 1e6 | 13.6 ms | 7.69 ms | 1.77 |
| optimize.root hybr 50 | 578 us | 326 us | 1.77 |
| sparse.csgraph.dijkstra all 1000 | 80.3 ms | 45.3 ms | 1.77 |
| linalg.solve pos 200 | 480 us | 266 us | 1.80 |
| spatial.KDTree build 1e4 | 1.34 ms | 737 us | 1.82 |
| linalg.lstsq 400x200 | 7.81 ms | 4.29 ms | 1.82 |
| stats.laplace.pdf 1e5 | 500 us | 273 us | 1.83 |
| special.logsumexp 1e6 | 4.35 ms | 2.37 ms | 1.84 |
| ndimage.gaussian_filter 128x128 | 149 us | 80.8 us | 1.85 |
| linalg.expm 50 | 367 us | 197 us | 1.86 |
| stats.pearsonr 1e5 | 359 us | 191 us | 1.88 |
| optimize.least_squares exp 1000 | 491 us | 259 us | 1.90 |
| sparse.csgraph.johnson 300 | 7.34 ms | 3.84 ms | 1.91 |
| special.beta(2.5) 1e5 | 2.47 ms | 1.28 ms | 1.93 |
| linalg.hessenberg 200 | 4.54 ms | 2.33 ms | 1.95 |
| linalg.qr 200 | 2.78 ms | 1.42 ms | 1.97 |
| linalg.solve 50 | 30.1 us | 15.2 us | 1.98 |
| signal.convolve2d 128x128 | 470 us | 236 us | 1.99 |
| linalg.solve pos 500 | 6.44 ms | 3.21 ms | 2.01 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.72 ms | 1.32 ms | 2.05 |
| special.zeta 1e5 | 1.24 ms | 601 us | 2.06 |
| linalg.svd 500 | 111 ms | 53.3 ms | 2.09 |
| signal.convolve2d 512x512 | 7.24 ms | 3.46 ms | 2.09 |
| special.zetac 1e5 | 1.21 ms | 573 us | 2.12 |
| stats.logistic.cdf 1e5 | 729 us | 336 us | 2.17 |
| linalg.svdvals 500 | 47.2 ms | 21.6 ms | 2.18 |
| linalg.sinm 100 | 11.2 ms | 5.02 ms | 2.22 |
| stats.linregress 1e5 | 340 us | 152 us | 2.24 |
| linalg.det 200 | 662 us | 286 us | 2.31 |
| linalg.qr 500 | 44.9 ms | 19.3 ms | 2.33 |
| linalg.lu_factor 200 | 664 us | 283 us | 2.35 |
| linalg.expm 500 | 419 ms | 177 ms | 2.36 |
| stats.rankdata 1e5 | 5.34 ms | 2.23 ms | 2.39 |
| stats.ks_2samp 1e5 | 20.7 ms | 8.63 ms | 2.39 |
| stats.binned_statistic 1e5 | 968 us | 404 us | 2.40 |
| ndimage.correlate1d 512x512 | 592 us | 247 us | 2.40 |
| stats.ranksums 1e5 | 11.7 ms | 4.9 ms | 2.40 |
| ndimage.gaussian_laplace 256x256 | 1.29 ms | 530 us | 2.43 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.34 ms | 546 us | 2.46 |
| spatial.ConvexHull 1e5 | 7.09 ms | 2.82 ms | 2.52 |
| spatial.KDTree count_neighbors 2000 | 750 us | 297 us | 2.52 |
| linalg.expm 200 | 27.9 ms | 10.9 ms | 2.55 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 435 us | 2.57 |
| sparse.cg tridiagonal 2000 | 235 us | 90.8 us | 2.59 |
| spatial.Delaunay 200 | 235 us | 90.5 us | 2.59 |
| special.jv 1e5 | 32 ms | 12.4 ms | 2.59 |
| signal.firwin 1001 | 60.3 us | 23.2 us | 2.60 |
| stats.zscore 1e6 | 1.54 ms | 583 us | 2.63 |
| stats.spearmanr 1e5 | 12.2 ms | 4.59 ms | 2.65 |
| special.jv(2.5) 1e3 | 325 us | 121 us | 2.69 |
| linalg.det 500 | 8.94 ms | 3.32 ms | 2.70 |
| ndimage.convolve 256x256 | 444 us | 164 us | 2.70 |
| interpolate.BSpline eval 1e5 | 2.61 ms | 960 us | 2.72 |
| interpolate.BarycentricInterpolator 200 | 5.71 ms | 2.08 ms | 2.75 |
| stats.median_abs_deviation 1e5 | 888 us | 323 us | 2.75 |
| linalg.lu_factor 500 | 9.1 ms | 3.3 ms | 2.76 |
| interpolate.splev 1e5 | 2.58 ms | 931 us | 2.77 |
| linalg.solve 200 | 822 us | 294 us | 2.80 |
| stats.shapiro 4000 | 145 us | 51.9 us | 2.80 |
| ndimage.correlate 256x256 | 454 us | 155 us | 2.93 |
| linalg.inv 500 | 27.6 ms | 9.34 ms | 2.96 |
| stats.mood 1e4 | 1.02 ms | 343 us | 2.97 |
| linalg.solve 500 | 9.64 ms | 3.21 ms | 3.00 |
| linalg.inv 200 | 2.05 ms | 658 us | 3.11 |
| stats.hmean 1e5 | 163 us | 52.1 us | 3.12 |
| signal.convolve 1e4x1e2 | 259 us | 81.2 us | 3.20 |
| signal.welch 1e6 | 23.2 ms | 7.24 ms | 3.21 |
| stats.norm.cdf 1e3 | 25.2 us | 7.73 us | 3.26 |
| sparse.splu 2d 30x30 | 734 us | 224 us | 3.27 |
| sparse.spsolve 2d 30x30 | 733 us | 223 us | 3.29 |
| stats.ks_1samp 1e5 | 5.31 ms | 1.59 ms | 3.35 |
| stats.zscore 1e5 | 204 us | 59 us | 3.46 |
| signal.correlate 1e4x1e2 | 263 us | 71.7 us | 3.66 |
| stats.theilslopes 1e3 | 32.6 ms | 8.81 ms | 3.70 |
| ndimage.gaussian_filter 512x512 | 3.48 ms | 916 us | 3.79 |
| spatial.ConvexHull 1e4 | 736 us | 178 us | 4.14 |
| special.roots_hermite 500 | 1.11 ms | 263 us | 4.21 |
| signal.coherence 1e5 | 24.1 ms | 5.65 ms | 4.27 |
| differentiate.hessian 4 | 7.48 ms | 1.73 ms | 4.33 |
| stats.boxcox 1e4 | 5.77 ms | 1.31 ms | 4.39 |
| ndimage.gaussian_filter 1024x1024 | 14.7 ms | 3.27 ms | 4.50 |
| stats.sem 1e5 | 140 us | 30.8 us | 4.53 |
| stats.variation 1e5 | 187 us | 41 us | 4.56 |
| stats.ttest_rel 1e5 | 267 us | 57.7 us | 4.62 |
| spatial.distance_matrix 500x400 | 2.99 ms | 631 us | 4.74 |
| stats.levene 1e4 | 326 us | 65.2 us | 5.00 |
| stats.ttest_ind welch 1e5 | 437 us | 81.8 us | 5.34 |
| stats.ttest_ind 1e5 | 442 us | 82.5 us | 5.36 |
| ndimage.laplace 512x512 | 2.23 ms | 373 us | 5.99 |
| interpolate.make_smoothing_spline 300 | 1.47 ms | 241 us | 6.10 |
| signal.csd 1e5 | 12 ms | 1.88 ms | 6.38 |
| sparse.spsolve tridiagonal 2000 | 247 us | 38.2 us | 6.47 |
| stats.ttest_1samp 1e5 | 268 us | 40.4 us | 6.62 |
| stats.norm.logpdf 1e5 | 524 us | 77.6 us | 6.76 |
| ndimage.binary_dilation 512x512 | 654 us | 96 us | 6.81 |
| signal.welch 2e4 | 1.26 ms | 183 us | 6.90 |
| stats.f_oneway 1e4 | 195 us | 27.6 us | 7.07 |
| ndimage.uniform_filter 512x512 | 2.52 ms | 339 us | 7.44 |
| stats.shapiro 1e3 | 89.6 us | 12 us | 7.49 |
| ndimage.uniform_filter 1024x1024 | 10.8 ms | 1.42 ms | 7.59 |
| ndimage.binary_erosion 512x512 | 734 us | 96.2 us | 7.63 |
| optimize.direct rosen 2 | 4.06 ms | 496 us | 8.19 |
| ndimage.prewitt 512x512 | 1.91 ms | 229 us | 8.36 |
| ndimage.sobel 512x512 | 2.07 ms | 236 us | 8.77 |
| signal.periodogram 1e5 | 5.03 ms | 553 us | 9.10 |
| ndimage.binary_opening 512x512 | 1.78 ms | 191 us | 9.33 |
| stats.wilcoxon 1e3 | 207 us | 19 us | 10.87 |
| differentiate.jacobian 5 | 484 us | 43.1 us | 11.25 |
| integrate.odeint 200 | 2.65 ms | 228 us | 11.65 |
| integrate.fixed_quad 100 | 9.12 us | 777 ns | 11.73 |
| signal.firwin 101 | 30.3 us | 2.35 us | 12.87 |
| stats.skew 1e6 | 36 ms | 2.58 ms | 13.96 |
| optimize.root hybr 10 | 159 us | 9.07 us | 17.54 |
| integrate.quad sin | 252 us | 11.3 us | 22.25 |
| integrate.quad oscillatory | 383 us | 15.3 us | 25.11 |
| stats.bartlett 1e4 | 220 us | 8.4 us | 26.22 |
| stats.describe 1e5 | 7.58 ms | 281 us | 26.96 |
| optimize.BFGS rosen_der 10 | 1.49 ms | 52.9 us | 28.16 |
| integrate.dblquad exp | 144 us | 4.86 us | 29.64 |
| stats.skew 1e5 | 3.67 ms | 119 us | 30.83 |
| stats.normaltest 1e5 | 7.3 ms | 224 us | 32.56 |
| stats.kurtosis 1e5 | 3.65 ms | 107 us | 34.00 |
| integrate.tanhsinh exp | 498 us | 14.5 us | 34.33 |
| cluster.leaves_list 500 | 62 us | 1.57 us | 39.54 |
| stats.jarque_bera 1e5 | 7.28 ms | 128 us | 56.74 |
| optimize.linprog 100x200 | 5.73 ms | 86.9 us | 65.97 |
| integrate.solve_ivp Radau vdp | 44 ms | 666 us | 66.06 |
| optimize.brentq | 5.75 us | 85 ns | 67.65 |
| optimize.brenth | 5.77 us | 83 ns | 69.57 |
| optimize.bisect | 27.3 us | 378 ns | 72.13 |
| integrate.solve_ivp DOP853 | 23.8 ms | 290 us | 82.05 |
| signal.bessel sos order 8 | 725 us | 8.49 us | 85.42 |
| optimize.ridder | 8.36 us | 97 ns | 86.16 |
| integrate.solve_ivp RK45 | 24.3 ms | 280 us | 86.96 |
| integrate.solve_ivp RK23 | 53.3 ms | 602 us | 88.63 |
| optimize.BFGS rosen 10 | 5.69 ms | 60.9 us | 93.37 |
| special.struve(1.5) 1e5 | 392 ms | 3.77 ms | 103.98 |
| integrate.solve_ivp BDF vdp | 33.1 ms | 286 us | 115.84 |
| optimize.Nelder-Mead rosen 5 | 2.44 ms | 20.2 us | 120.37 |
| optimize.fminbound | 31.7 us | 243 ns | 130.63 |
| optimize.linprog 30x50 | 1.06 ms | 7.85 us | 134.90 |
| optimize.minimize_scalar brent | 22.7 us | 152 ns | 149.36 |
| signal.ellip sos order 8 | 285 us | 1.87 us | 152.07 |
| integrate.quad_vec 3 | 222 us | 1.44 us | 154.06 |
| signal.butter bandpass sos order 4 | 253 us | 1.56 us | 161.86 |
| signal.cheby1 sos order 8 | 239 us | 1.23 us | 194.04 |
| optimize.L-BFGS-B rosen 10 | 3.76 ms | 18.8 us | 199.52 |
| differentiate.derivative sin 1 | 293 us | 1.38 us | 212.45 |
| signal.cheby2 sos order 8 | 256 us | 1.19 us | 215.47 |
| signal.butter sos order 8 | 235 us | 1.08 us | 218.43 |
| signal.butter ba order 8 | 71.8 us | 293 ns | 245.03 |
| optimize.CG rosen 10 | 39.1 ms | 104 us | 374.26 |
| optimize.Powell rosen 5 | 8.02 ms | 18 us | 444.88 |
| optimize.newton | 27.8 us | 55 ns | 505.91 |
