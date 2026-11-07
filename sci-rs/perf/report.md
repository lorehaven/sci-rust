447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.97**; sci-rs is faster in 293 cases, slower in 154.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| fft.dctn 512x512 | 757 us | 2.85 ms | 0.27 |
| fft.dct type1 1e5 | 2.28 ms | 8.57 ms | 0.27 |
| sparse.csgraph.connected_components 1e4 | 27.7 us | 99.5 us | 0.28 |
| sparse.eigsh 2d 30x30 | 4.95 ms | 16.5 ms | 0.30 |
| linalg.solve_triangular 500 | 72.4 us | 221 us | 0.33 |
| interpolate.splrep 1000 | 68 us | 201 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.9 us | 199 us | 0.34 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 442 us | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.92 ms | 5.24 ms | 0.37 |
| ndimage.rank_filter 256x256 | 1.94 ms | 5.2 ms | 0.37 |
| ndimage.percentile_filter 256x256 | 1.83 ms | 4.85 ms | 0.38 |
| signal.freqz 8192 | 153 us | 396 us | 0.39 |
| stats.trim_mean 1e5 | 626 us | 1.52 ms | 0.41 |
| signal.medfilt 1e5 | 718 us | 1.73 ms | 0.41 |
| signal.remez 101 | 154 us | 371 us | 0.41 |
| signal.oaconvolve 1e6x1e3 | 9.82 ms | 23 ms | 0.43 |
| special.softmax 1e6 | 935 us | 2.18 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.23 ms | 2.87 ms | 0.43 |
| stats.t.ppf(5) 1e5 | 17 ms | 39.1 ms | 0.43 |
| sparse.svds 2d 30x30 | 7.74 ms | 17.4 ms | 0.44 |
| special.betainc(2,3) 1e6 | 18.6 ms | 41.6 ms | 0.45 |
| signal.sosfreqz 8192 | 610 us | 1.36 ms | 0.45 |
| fft.fft2 1024x1024 | 3.4 ms | 7.52 ms | 0.45 |
| fft.fft2 512x512 | 653 us | 1.43 ms | 0.46 |
| special.betainc 1e5 | 1.89 ms | 4.14 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.54 ms | 9.78 ms | 0.46 |
| special.betainc(2,3) 1e3 | 19.3 us | 40.2 us | 0.48 |
| fft.rfft2 256x256 | 132 us | 274 us | 0.48 |
| interpolate.UnivariateSpline 500 | 1.35 ms | 2.78 ms | 0.49 |
| optimize.curve_fit exp 1000 | 175 us | 355 us | 0.49 |
| interpolate.CubicSpline eval 1e6 | 4.12 ms | 8.32 ms | 0.50 |
| fft.fftn 64x64x64 | 815 us | 1.61 ms | 0.51 |
| fft.fft2 256x256 | 156 us | 307 us | 0.51 |
| cluster.linkage complete 1000 | 3.13 ms | 6.1 ms | 0.51 |
| fft.fft 1e6 | 5.88 ms | 11.2 ms | 0.52 |
| signal.spectrogram 1e5 | 513 us | 973 us | 0.53 |
| fft.rfft2 512x512 | 570 us | 1.08 ms | 0.53 |
| stats.beta.cdf(2,3) 1e5 | 2.23 ms | 4.22 ms | 0.53 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.57 ms | 10.5 ms | 0.53 |
| spatial.Voronoi 1000 | 2.37 ms | 4.4 ms | 0.54 |
| cluster.linkage average 1000 | 3.26 ms | 6.03 ms | 0.54 |
| signal.medfilt2d 256x256 | 2.87 ms | 5.2 ms | 0.55 |
| fft.fft 10007 | 293 us | 528 us | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 851 us | 1.52 ms | 0.56 |
| cluster.linkage ward 1000 | 3.7 ms | 6.59 ms | 0.56 |
| stats.f.cdf(4,6) 1e5 | 2.3 ms | 4.08 ms | 0.56 |
| fftpack.dst 1e5 | 472 us | 839 us | 0.56 |
| sparse.csgraph.floyd_warshall 300 | 8.07 ms | 14.1 ms | 0.57 |
| fft.rfft2 1024x1024 | 2.64 ms | 4.54 ms | 0.58 |
| fft.dst type2 1e5 | 476 us | 811 us | 0.59 |
| special.erfcx 1e5 | 228 us | 385 us | 0.59 |
| integrate.cumulative_trapezoid 1e6 | 2.97 ms | 5.01 ms | 0.59 |
| spatial.squareform 1000 | 259 us | 435 us | 0.60 |
| cluster.cophenet 500 | 167 us | 280 us | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.72 ms | 4.52 ms | 0.60 |
| linalg.solve_banded 1e5 | 985 us | 1.62 ms | 0.61 |
| interpolate.CubicSpline construct 1e5 | 1.56 ms | 2.54 ms | 0.61 |
| special.roots_laguerre 500 | 3.39 ms | 5.46 ms | 0.62 |
| fft.dct type2 1e6 | 6.46 ms | 10.4 ms | 0.62 |
| special.roots_legendre 1000 | 13.9 ms | 22.3 ms | 0.62 |
| fft.dct 1e5 | 462 us | 721 us | 0.64 |
| fftpack.shift 1e5 | 847 us | 1.32 ms | 0.64 |
| fftpack.dct 1e5 | 460 us | 717 us | 0.64 |
| sparse.csr tocsc 1e4 | 58.2 us | 90.4 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.92 ms | 9.15 ms | 0.65 |
| interpolate.CubicSpline 2000 eval 1e5 | 520 us | 803 us | 0.65 |
| signal.find_peaks 1e5 | 160 us | 247 us | 0.65 |
| spatial.pdist cosine 1000x10 | 810 us | 1.23 ms | 0.66 |
| special.betaincinv(2,3) 1e5 | 35.7 ms | 53.5 ms | 0.67 |
| special.softmax 1e5 | 95.8 us | 143 us | 0.67 |
| special.dawsn 1e5 | 259 us | 388 us | 0.67 |
| ndimage.white_tophat 256x256 | 941 us | 1.39 ms | 0.67 |
| differentiate.derivative sin 1e3 | 1.1 ms | 1.63 ms | 0.68 |
| stats.beta.ppf(2,3) 1e5 | 36.5 ms | 53.8 ms | 0.68 |
| ndimage.grey_opening 256x256 | 936 us | 1.37 ms | 0.68 |
| ndimage.maximum_filter 512x512 | 2.17 ms | 3.16 ms | 0.69 |
| ndimage.spline_filter 256x256 | 709 us | 1.03 ms | 0.69 |
| ndimage.minimum_filter 512x512 | 2.31 ms | 3.35 ms | 0.69 |
| cluster.linkage ward 300 | 396 us | 574 us | 0.69 |
| fft.dct type3 1e5 | 460 us | 665 us | 0.69 |
| cluster.vq 1e5 | 2.01 ms | 2.86 ms | 0.70 |
| integrate.trapezoid 1e6 | 542 us | 769 us | 0.71 |
| signal.upfirdn 1e4 | 52.1 us | 73.8 us | 0.71 |
| fftpack.fft 1e5 | 458 us | 650 us | 0.71 |
| ndimage.label 512x512 | 638 us | 905 us | 0.71 |
| special.log_softmax 1e5 | 93.2 us | 132 us | 0.71 |
| fft.idct type2 1e5 | 477 us | 672 us | 0.71 |
| fft.fft 1e5 | 453 us | 638 us | 0.71 |
| special.erfinv 1e5 | 597 us | 837 us | 0.71 |
| sparse.csr transpose 1e4 | 63.9 us | 89.2 us | 0.72 |
| integrate.simpson 1e6 | 427 us | 594 us | 0.72 |
| cluster.linkage centroid 1000 | 4.36 ms | 6.04 ms | 0.72 |
| fft.dct type2 1e3 | 4.79 us | 6.61 us | 0.73 |
| spatial.pdist correlation 1000x10 | 822 us | 1.13 ms | 0.73 |
| ndimage.zoom order1 256x256 x2 | 2.32 ms | 3.08 ms | 0.75 |
| optimize.nnls 200x100 | 14.3 us | 19 us | 0.75 |
| signal.lfilter 1e6 | 3.74 ms | 4.93 ms | 0.76 |
| signal.lfilter 1e5 | 375 us | 494 us | 0.76 |
| signal.filtfilt 1e5 | 801 us | 1.05 ms | 0.77 |
| fftpack.cs_diff 1e5 | 831 us | 1.08 ms | 0.77 |
| special.roots_laguerre 100 | 163 us | 212 us | 0.77 |
| stats.gmean 1e5 | 146 us | 190 us | 0.77 |
| ndimage.grey_erosion 256x256 | 462 us | 595 us | 0.78 |
| special.stdtr(5) 1e5 | 7.35 ms | 9.45 ms | 0.78 |
| ndimage.affine_transform 256x256 | 3.08 ms | 3.94 ms | 0.78 |
| special.roots_legendre 100 | 176 us | 220 us | 0.80 |
| ndimage.morphological_gradient 256x256 | 894 us | 1.12 ms | 0.80 |
| fftpack.rfft 1e6 | 5.01 ms | 6.25 ms | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.25 ms | 1.54 ms | 0.81 |
| special.expit 1e5 | 323 us | 391 us | 0.83 |
| ndimage.map_coordinates 128x128 2e4 | 879 us | 1.06 ms | 0.83 |
| fftpack.tilbert 1e5 | 828 us | 999 us | 0.83 |
| fftpack.diff 1e5 | 830 us | 1 ms | 0.83 |
| signal.resample_poly 1e4 | 128 us | 154 us | 0.83 |
| stats.t.cdf(5) 1e5 | 9.72 ms | 11.6 ms | 0.84 |
| spatial.pdist minkowski3 1000x10 | 35.1 ms | 41.7 ms | 0.84 |
| sparse.csr matmul 1e4 | 413 us | 490 us | 0.84 |
| ndimage.rotate 128x128 | 906 us | 1.07 ms | 0.85 |
| fftpack.irfft 1e5 | 427 us | 505 us | 0.85 |
| sparse.csr matvec 1e4 | 16.9 us | 19.9 us | 0.85 |
| special.logit 1e5 | 357 us | 417 us | 0.86 |
| linalg.sqrtm 100 | 2.09 ms | 2.43 ms | 0.86 |
| special.roots_jacobi 200 | 865 us | 1 ms | 0.86 |
| fftpack.rfft 1e5 | 414 us | 480 us | 0.86 |
| special.yv(1.5) 1e5 | 9.82 ms | 11.4 ms | 0.86 |
| special.airy 1e5 | 17.1 ms | 19.7 ms | 0.87 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 201 us | 230 us | 0.87 |
| special.kv(2.5) 1e5 | 7.06 ms | 8.05 ms | 0.88 |
| cluster.kmeans 1e4 | 2.44 ms | 2.75 ms | 0.89 |
| fftpack.hilbert 1e5 | 827 us | 931 us | 0.89 |
| spatial.procrustes 1000x3 | 59.5 us | 66.6 us | 0.89 |
| cluster.kmeans2 1e4 | 1.33 ms | 1.49 ms | 0.89 |
| fft.dct type4 1e5 | 457 us | 510 us | 0.90 |
| signal.hilbert 1e5 | 1.28 ms | 1.41 ms | 0.90 |
| special.ndtri 1e5 | 594 us | 642 us | 0.92 |
| integrate.trapezoid 1e5 | 61.2 us | 65.6 us | 0.93 |
| special.erfcinv 1e5 | 769 us | 824 us | 0.93 |
| linalg.norm 500 | 121 us | 127 us | 0.95 |
| fft.irfft 1e5 | 444 us | 465 us | 0.96 |
| sparse.gmres 2d 100x100 | 107 ms | 112 ms | 0.96 |
| special.erf 1e5 | 744 us | 772 us | 0.96 |
| sparse.diags 1e5 | 422 us | 436 us | 0.97 |
| stats.ecdf 1e5 | 1.53 ms | 1.58 ms | 0.97 |
| interpolate.interp1d linear eval 1e6 | 1.84 ms | 1.89 ms | 0.97 |
| fft.fft 1e3 | 4.41 us | 4.54 us | 0.97 |
| sparse.csgraph.breadth_first_order 1e4 | 31.1 us | 31.9 us | 0.98 |
| special.erf 1e6 | 7.47 ms | 7.65 ms | 0.98 |
| linalg.pinv 200 | 10.5 ms | 10.8 ms | 0.98 |
| special.iv(2.5) 1e5 | 7.94 ms | 8.11 ms | 0.98 |
| fft.fht 1e4 | 545 us | 556 us | 0.98 |
| special.erfi 1e5 | 595 us | 603 us | 0.99 |
| ndimage.binary_fill_holes 256x256 | 525 us | 529 us | 0.99 |
| special.ndtr 1e5 | 778 us | 781 us | 1.00 |
| stats.kendalltau 2000 | 156 us | 156 us | 1.00 |
| cluster.linkage single 1000 | 1.08 ms | 1.08 ms | 1.00 |
| special.expn(2) 1e5 | 11.5 ms | 11.5 ms | 1.01 |
| signal.fftconvolve 1e5x1e3 | 1.51 ms | 1.49 ms | 1.02 |
| special.erfc 1e5 | 694 us | 679 us | 1.02 |
| special.k0 1e5 | 2.19 ms | 2.14 ms | 1.03 |
| signal.detrend 1e5 | 1.11 ms | 1.08 ms | 1.03 |
| special.gammaincc(2.5) 1e5 | 5.62 ms | 5.48 ms | 1.03 |
| linalg.svd 50 | 254 us | 247 us | 1.03 |
| special.k1 1e5 | 2.22 ms | 2.16 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 57.6 ms | 55.7 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.76 ms | 5.56 ms | 1.04 |
| signal.sosfilt 1e5 | 435 us | 418 us | 1.04 |
| integrate.cumulative_trapezoid 1e5 | 282 us | 271 us | 1.04 |
| fft.rfft 1e5 | 436 us | 417 us | 1.05 |
| signal.resample 1e5 | 702 us | 669 us | 1.05 |
| special.i0e 1e5 | 2.01 ms | 1.91 ms | 1.05 |
| special.i1 1e5 | 2.29 ms | 2.18 ms | 1.05 |
| special.erf 1e3 | 8.12 us | 7.64 us | 1.06 |
| ndimage.median_filter 128x128 k3 | 221 us | 206 us | 1.07 |
| linalg.solve_toeplitz 5000 | 22.4 ms | 20.7 ms | 1.09 |
| stats.gamma.cdf(2.5) 1e5 | 6.14 ms | 5.64 ms | 1.09 |
| fft.rfft 1e6 | 5.64 ms | 5.18 ms | 1.09 |
| optimize.linear_sum_assignment 500 | 704 us | 646 us | 1.09 |
| linalg.solve_sylvester 100 | 4.57 ms | 4.19 ms | 1.09 |
| special.roots_hermite 100 | 138 us | 127 us | 1.09 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 1.12 ms | 1.09 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 13 ms | 11.9 ms | 1.09 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 9.94 ms | 1.09 |
| special.gammaincinv(2.5) 1e5 | 26.9 ms | 24.5 ms | 1.10 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.9 ms | 29.9 ms | 1.10 |
| special.polygamma(2) 1e5 | 11.6 ms | 10.5 ms | 1.10 |
| sparse.minres 2d 100x100 | 7.1 ms | 6.43 ms | 1.11 |
| linalg.solve_toeplitz 1000 | 906 us | 818 us | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 452 us | 406 us | 1.11 |
| stats.gamma.ppf(2.5) 1e5 | 27.4 ms | 24.5 ms | 1.12 |
| spatial.pdist cityblock 1000x10 | 775 us | 694 us | 1.12 |
| special.i0 1e5 | 2.41 ms | 2.16 ms | 1.12 |
| spatial.KDTree query_pairs 2000 | 405 us | 362 us | 1.12 |
| sparse.kron 100 | 213 us | 189 us | 1.12 |
| ndimage.shift 256x256 | 2.72 ms | 2.41 ms | 1.13 |
| spatial.pdist sqeuclidean 1000x10 | 783 us | 695 us | 1.13 |
| stats.chi2.cdf(4) 1e5 | 3.18 ms | 2.82 ms | 1.13 |
| ndimage.median_filter 512x512 k3 | 3.63 ms | 3.22 ms | 1.13 |
| linalg.polar 200 | 11.7 ms | 10.3 ms | 1.13 |
| linalg.eigh 200 | 9.18 ms | 8.11 ms | 1.13 |
| fft.ifft 1e5 | 777 us | 685 us | 1.13 |
| special.spence 1e5 | 1.01 ms | 889 us | 1.14 |
| special.ellipe 1e5 | 672 us | 591 us | 1.14 |
| special.j1 1e5 | 890 us | 780 us | 1.14 |
| signal.sosfiltfilt 1e5 | 1.03 ms | 899 us | 1.15 |
| stats.chi2.ppf(4) 1e5 | 21.1 ms | 18.3 ms | 1.15 |
| special.sici 1e5 | 1.19 ms | 1.03 ms | 1.16 |
| interpolate.pchip construct 1e5 | 912 us | 786 us | 1.16 |
| linalg.solve_banded 1e3 | 18.7 us | 16 us | 1.16 |
| special.j0 1e5 | 909 us | 777 us | 1.17 |
| special.gammaln 1e5 | 690 us | 588 us | 1.17 |
| special.loggamma 1e5 | 710 us | 605 us | 1.17 |
| sparse.cg 2d 100x100 | 7.6 ms | 6.37 ms | 1.19 |
| linalg.eigvalsh 200 | 1.51 ms | 1.26 ms | 1.20 |
| linalg.solve_continuous_lyapunov 100 | 3.01 ms | 2.51 ms | 1.20 |
| signal.lfilter 1e3 | 6 us | 5 us | 1.20 |
| special.gammaln 1e6 | 7.03 ms | 5.84 ms | 1.20 |
| special.log_ndtr 1e5 | 1.26 ms | 1.04 ms | 1.21 |
| linalg.sqrtm 200 | 17.5 ms | 14.4 ms | 1.21 |
| linalg.eig 50 | 244 us | 200 us | 1.22 |
| sparse.coo tocsr 8e4 | 283 us | 231 us | 1.23 |
| special.gamma 1e5 | 491 us | 400 us | 1.23 |
| linalg.cholesky 200 | 340 us | 275 us | 1.24 |
| special.y1 1e5 | 1.19 ms | 963 us | 1.24 |
| spatial.KDTree query 300 of 3000 | 288 us | 231 us | 1.24 |
| optimize.isotonic_regression 1e5 | 179 us | 144 us | 1.25 |
| stats.t.pdf(5) 1e5 | 2.51 ms | 2 ms | 1.25 |
| interpolate.akima construct 1e5 | 1.05 ms | 839 us | 1.25 |
| linalg.norm 200 | 20.3 us | 16.1 us | 1.26 |
| optimize.linear_sum_assignment 100 | 35.4 us | 28 us | 1.27 |
| special.y0 1e5 | 1.18 ms | 916 us | 1.29 |
| special.gammaln 1e3 | 7.63 us | 5.87 us | 1.30 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 427 ms | 322 ms | 1.32 |
| stats.yeojohnson 1e4 | 2.42 ms | 1.83 ms | 1.32 |
| linalg.eigvals 200 | 7.24 ms | 5.41 ms | 1.34 |
| linalg.inv 50 | 41.4 us | 30.8 us | 1.34 |
| fft.rfft 1e3 | 4.44 us | 3.3 us | 1.35 |
| spatial.KDTree query 1e4 of 1e4 | 8.34 ms | 6.16 ms | 1.35 |
| special.gamma 1e3 | 5.6 us | 4.13 us | 1.35 |
| linalg.eigh 500 | 89.3 ms | 65.4 ms | 1.37 |
| ndimage.zoom 128x128 x2 | 2.23 ms | 1.61 ms | 1.38 |
| special.psi 1e5 | 685 us | 491 us | 1.40 |
| linalg.eigvalsh 500 | 18.9 ms | 13.6 ms | 1.40 |
| linalg.cholesky 500 | 4.67 ms | 3.3 ms | 1.41 |
| special.jn_zeros 200 | 1.66 ms | 1.17 ms | 1.42 |
| signal.wiener 1e4 | 66.9 us | 46.6 us | 1.44 |
| stats.norm.ppf 1e5 | 1.07 ms | 742 us | 1.44 |
| sparse.spsolve 2d 60x60 | 3.43 ms | 2.37 ms | 1.45 |
| linalg.solve_discrete_lyapunov 100 | 4.56 ms | 3.14 ms | 1.45 |
| signal.fftconvolve 1e3x1e2 | 26.6 us | 18.3 us | 1.46 |
| stats.wasserstein_distance 1e5 | 18.1 ms | 12.4 ms | 1.46 |
| cluster.whiten 1e5 | 2.27 ms | 1.56 ms | 1.46 |
| stats.norm.sf 1e5 | 1.13 ms | 771 us | 1.46 |
| stats.energy_distance 1e5 | 18.1 ms | 12.3 ms | 1.47 |
| linalg.svdvals 200 | 3.76 ms | 2.54 ms | 1.48 |
| signal.decimate 1e5 | 1.33 ms | 891 us | 1.50 |
| cluster.fcluster maxclust 500 | 58.7 us | 39.2 us | 1.50 |
| special.ellipk 1e5 | 697 us | 466 us | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 6.07 ms | 4.02 ms | 1.51 |
| stats.gamma.pdf(2.5) 1e5 | 1.72 ms | 1.13 ms | 1.52 |
| stats.kruskal 1e4 | 1.64 ms | 1.08 ms | 1.52 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 969 us | 1.53 |
| stats.norm.cdf 1e5 | 1.13 ms | 732 us | 1.54 |
| optimize.lsq_linear 200x100 | 1.02 ms | 660 us | 1.54 |
| special.fresnel 1e5 | 2.57 ms | 1.65 ms | 1.55 |
| stats.tukey_hsd 1e3 | 25.6 ms | 16.4 ms | 1.56 |
| ndimage.distance_transform_edt 128x128 | 303 us | 192 us | 1.57 |
| special.exp1 1e5 | 17.1 ms | 10.9 ms | 1.57 |
| linalg.eig 200 | 15.7 ms | 9.85 ms | 1.60 |
| signal.savgol_filter 1e5 | 486 us | 303 us | 1.60 |
| linalg.logm 100 | 10.7 ms | 6.48 ms | 1.65 |
| stats.mannwhitneyu 1e5 | 12.7 ms | 7.65 ms | 1.66 |
| stats.sigmaclip 1e5 | 127 us | 75.9 us | 1.67 |
| ndimage.gaussian_filter1d 512x512 | 1.08 ms | 645 us | 1.68 |
| special.expi 1e5 | 8.49 ms | 5.03 ms | 1.69 |
| stats.norm.pdf 1e5 | 530 us | 313 us | 1.69 |
| linalg.schur 200 | 13.2 ms | 7.65 ms | 1.72 |
| special.logsumexp 1e5 | 213 us | 123 us | 1.73 |
| ndimage.gaussian_filter 128x128 | 153 us | 88.2 us | 1.74 |
| stats.iqr 1e5 | 455 us | 261 us | 1.74 |
| cluster.optimal_leaf_ordering 200 | 5.72 ms | 3.28 ms | 1.74 |
| linalg.svd 200 | 8.18 ms | 4.65 ms | 1.76 |
| linalg.null_space 200 | 8.26 ms | 4.64 ms | 1.78 |
| integrate.simpson 1e5 | 82.7 us | 46.1 us | 1.79 |
| linalg.solve pos 200 | 483 us | 268 us | 1.80 |
| stats.norm.cdf 1e6 | 14 ms | 7.72 ms | 1.81 |
| integrate.romb 65537 | 67.2 us | 36.5 us | 1.84 |
| sparse.csgraph.dijkstra all 1000 | 82.1 ms | 44.6 ms | 1.84 |
| stats.expon.ppf 1e5 | 769 us | 416 us | 1.85 |
| stats.laplace.pdf 1e5 | 514 us | 275 us | 1.87 |
| spatial.KDTree build 1e4 | 1.37 ms | 730 us | 1.87 |
| stats.pearsonr 1e5 | 362 us | 192 us | 1.88 |
| linalg.hessenberg 200 | 4.59 ms | 2.39 ms | 1.92 |
| linalg.lstsq 400x200 | 8.31 ms | 4.32 ms | 1.92 |
| signal.convolve2d 128x128 | 476 us | 247 us | 1.93 |
| linalg.qr 200 | 2.74 ms | 1.42 ms | 1.93 |
| ndimage.sum_labels 256x256 | 197 us | 101 us | 1.94 |
| linalg.solve 50 | 30.3 us | 15.6 us | 1.94 |
| special.beta(2.5) 1e5 | 2.49 ms | 1.28 ms | 1.95 |
| stats.siegelslopes 1e3 | 6.54 ms | 3.34 ms | 1.95 |
| optimize.least_squares exp 1000 | 509 us | 260 us | 1.96 |
| linalg.expm 50 | 382 us | 194 us | 1.97 |
| signal.convolve2d 512x512 | 7.35 ms | 3.67 ms | 2.00 |
| sparse.csgraph.johnson 300 | 7.43 ms | 3.71 ms | 2.00 |
| linalg.solve pos 500 | 6.53 ms | 3.25 ms | 2.01 |
| special.logsumexp 1e6 | 4.94 ms | 2.42 ms | 2.04 |
| linalg.svdvals 500 | 47 ms | 23 ms | 2.05 |
| optimize.root hybr 50 | 591 us | 285 us | 2.07 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.77 ms | 1.33 ms | 2.08 |
| special.zeta 1e5 | 1.25 ms | 603 us | 2.08 |
| linalg.svd 500 | 114 ms | 53.7 ms | 2.12 |
| special.zetac 1e5 | 1.23 ms | 577 us | 2.13 |
| stats.logistic.cdf 1e5 | 742 us | 338 us | 2.20 |
| linalg.det 200 | 661 us | 298 us | 2.22 |
| stats.linregress 1e5 | 341 us | 152 us | 2.25 |
| stats.binned_statistic 1e5 | 978 us | 434 us | 2.25 |
| linalg.sinm 100 | 11.3 ms | 5.03 ms | 2.25 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.09 ms | 1.32 ms | 2.33 |
| ndimage.correlate1d 512x512 | 598 us | 253 us | 2.36 |
| linalg.qr 500 | 46.3 ms | 19.6 ms | 2.37 |
| linalg.lu_factor 200 | 695 us | 293 us | 2.37 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.36 ms | 572 us | 2.38 |
| spatial.cdist euclidean 500x400 | 289 us | 120 us | 2.40 |
| linalg.expm 500 | 432 ms | 180 ms | 2.40 |
| stats.ks_2samp 1e5 | 20.9 ms | 8.7 ms | 2.41 |
| ndimage.gaussian_laplace 256x256 | 1.31 ms | 544 us | 2.41 |
| spatial.ConvexHull 1e5 | 7.11 ms | 2.94 ms | 2.42 |
| stats.rankdata 1e5 | 5.42 ms | 2.24 ms | 2.42 |
| spatial.pdist euclidean 2000x3 | 2.85 ms | 1.15 ms | 2.47 |
| stats.ranksums 1e5 | 12.2 ms | 4.91 ms | 2.48 |
| spatial.KDTree count_neighbors 2000 | 754 us | 302 us | 2.50 |
| sparse.cg tridiagonal 2000 | 238 us | 93.3 us | 2.55 |
| spatial.pdist 500x3 | 188 us | 72.7 us | 2.58 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 437 us | 2.59 |
| special.jv 1e5 | 32.4 ms | 12.4 ms | 2.62 |
| signal.firwin 1001 | 62 us | 23.5 us | 2.64 |
| stats.spearmanr 1e5 | 12.3 ms | 4.62 ms | 2.67 |
| linalg.expm 200 | 28.2 ms | 10.5 ms | 2.68 |
| linalg.solve 200 | 799 us | 296 us | 2.70 |
| special.jv(2.5) 1e3 | 332 us | 121 us | 2.75 |
| linalg.det 500 | 9.25 ms | 3.35 ms | 2.76 |
| linalg.lu_factor 500 | 9.2 ms | 3.32 ms | 2.77 |
| interpolate.splev 1e5 | 2.63 ms | 935 us | 2.81 |
| ndimage.convolve 256x256 | 450 us | 160 us | 2.82 |
| stats.shapiro 4000 | 149 us | 52.9 us | 2.82 |
| stats.median_abs_deviation 1e5 | 907 us | 321 us | 2.83 |
| linalg.inv 200 | 2.04 ms | 720 us | 2.83 |
| interpolate.BSpline eval 1e5 | 2.67 ms | 937 us | 2.85 |
| ndimage.correlate 256x256 | 461 us | 160 us | 2.88 |
| linalg.inv 500 | 28 ms | 9.6 ms | 2.92 |
| stats.zscore 1e6 | 1.77 ms | 600 us | 2.96 |
| stats.mood 1e4 | 1.02 ms | 341 us | 2.98 |
| linalg.solve 500 | 9.88 ms | 3.25 ms | 3.04 |
| interpolate.BarycentricInterpolator 200 | 6.5 ms | 2.1 ms | 3.10 |
| stats.hmean 1e5 | 165 us | 52.9 us | 3.13 |
| sparse.splu 2d 30x30 | 737 us | 231 us | 3.19 |
| signal.convolve 1e4x1e2 | 263 us | 81.9 us | 3.21 |
| sparse.spsolve 2d 30x30 | 738 us | 228 us | 3.24 |
| stats.norm.cdf 1e3 | 25.6 us | 7.73 us | 3.31 |
| stats.ks_1samp 1e5 | 5.38 ms | 1.6 ms | 3.36 |
| signal.welch 1e6 | 24.9 ms | 7.37 ms | 3.38 |
| stats.zscore 1e5 | 204 us | 59.4 us | 3.43 |
| ndimage.gaussian_filter 1024x1024 | 14.8 ms | 4.25 ms | 3.48 |
| spatial.Delaunay 2000 | 2.53 ms | 708 us | 3.57 |
| signal.correlate 1e4x1e2 | 265 us | 72.3 us | 3.66 |
| stats.theilslopes 1e3 | 32.9 ms | 8.92 ms | 3.69 |
| ndimage.gaussian_filter 512x512 | 3.46 ms | 892 us | 3.88 |
| spatial.ConvexHull 1e4 | 746 us | 187 us | 4.00 |
| stats.boxcox 1e4 | 5.96 ms | 1.35 ms | 4.43 |
| differentiate.hessian 4 | 7.72 ms | 1.73 ms | 4.46 |
| special.roots_hermite 500 | 1.12 ms | 250 us | 4.47 |
| signal.coherence 1e5 | 25.3 ms | 5.57 ms | 4.55 |
| spatial.distance_matrix 500x400 | 3.05 ms | 656 us | 4.66 |
| stats.sem 1e5 | 144 us | 30.3 us | 4.74 |
| stats.ttest_rel 1e5 | 268 us | 55.7 us | 4.81 |
| stats.variation 1e5 | 194 us | 40.2 us | 4.82 |
| stats.levene 1e4 | 323 us | 65.2 us | 4.95 |
| stats.ttest_ind welch 1e5 | 438 us | 81.9 us | 5.35 |
| stats.ttest_ind 1e5 | 441 us | 82.3 us | 5.36 |
| stats.f_oneway 1e4 | 197 us | 32.9 us | 5.98 |
| interpolate.make_smoothing_spline 300 | 1.5 ms | 240 us | 6.23 |
| ndimage.uniform_filter 1024x1024 | 11.1 ms | 1.77 ms | 6.26 |
| ndimage.laplace 512x512 | 2.17 ms | 341 us | 6.38 |
| sparse.spsolve tridiagonal 2000 | 248 us | 38.4 us | 6.47 |
| stats.ttest_1samp 1e5 | 272 us | 40.5 us | 6.71 |
| signal.csd 1e5 | 12.5 ms | 1.86 ms | 6.73 |
| stats.norm.logpdf 1e5 | 528 us | 78 us | 6.77 |
| ndimage.binary_dilation 512x512 | 664 us | 94.7 us | 7.01 |
| signal.welch 2e4 | 1.28 ms | 180 us | 7.09 |
| spatial.Delaunay 200 | 237 us | 32.5 us | 7.30 |
| ndimage.uniform_filter 512x512 | 2.52 ms | 345 us | 7.31 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.3 ms | 1.67 ms | 7.38 |
| stats.shapiro 1e3 | 91.5 us | 12.1 us | 7.53 |
| interpolate.griddata linear 2000 eval 1e4 | 12.4 ms | 1.63 ms | 7.60 |
| optimize.direct rosen 2 | 4.03 ms | 513 us | 7.86 |
| ndimage.binary_erosion 512x512 | 745 us | 94.5 us | 7.88 |
| ndimage.prewitt 512x512 | 1.94 ms | 233 us | 8.29 |
| ndimage.sobel 512x512 | 2.14 ms | 233 us | 9.16 |
| signal.periodogram 1e5 | 5.18 ms | 560 us | 9.25 |
| ndimage.binary_opening 512x512 | 1.79 ms | 191 us | 9.40 |
| stats.wilcoxon 1e3 | 208 us | 19 us | 10.98 |
| differentiate.jacobian 5 | 503 us | 45.1 us | 11.14 |
| integrate.odeint 200 | 2.67 ms | 236 us | 11.31 |
| integrate.fixed_quad 100 | 9.01 us | 787 ns | 11.45 |
| signal.firwin 101 | 31.4 us | 2.4 us | 13.11 |
| stats.skew 1e6 | 37.1 ms | 2.75 ms | 13.49 |
| optimize.root hybr 10 | 161 us | 9.01 us | 17.83 |
| integrate.quad sin | 253 us | 11.4 us | 22.20 |
| integrate.quad oscillatory | 345 us | 15.4 us | 22.42 |
| stats.bartlett 1e4 | 224 us | 8.65 us | 25.88 |
| stats.describe 1e5 | 7.8 ms | 278 us | 28.02 |
| optimize.BFGS rosen_der 10 | 1.53 ms | 52.6 us | 29.16 |
| integrate.dblquad exp | 145 us | 4.86 us | 29.86 |
| stats.skew 1e5 | 3.75 ms | 114 us | 32.79 |
| stats.normaltest 1e5 | 7.58 ms | 223 us | 34.02 |
| stats.kurtosis 1e5 | 3.77 ms | 106 us | 35.75 |
| integrate.tanhsinh exp | 516 us | 13.7 us | 37.77 |
| cluster.leaves_list 500 | 62.2 us | 1.58 us | 39.24 |
| stats.jarque_bera 1e5 | 7.5 ms | 129 us | 58.06 |
| optimize.linprog 100x200 | 5.97 ms | 91.2 us | 65.44 |
| integrate.solve_ivp Radau vdp | 45.3 ms | 670 us | 67.59 |
| optimize.brentq | 5.91 us | 85 ns | 69.48 |
| optimize.brenth | 5.97 us | 84 ns | 71.07 |
| optimize.bisect | 27.3 us | 375 ns | 72.70 |
| integrate.solve_ivp DOP853 | 23.6 ms | 290 us | 81.40 |
| optimize.ridder | 8.39 us | 99 ns | 84.71 |
| integrate.solve_ivp RK45 | 24.5 ms | 287 us | 85.27 |
| signal.bessel sos order 8 | 739 us | 8.63 us | 85.63 |
| integrate.solve_ivp RK23 | 53.3 ms | 579 us | 92.05 |
| optimize.BFGS rosen 10 | 5.8 ms | 60.7 us | 95.48 |
| special.struve(1.5) 1e5 | 404 ms | 3.81 ms | 106.09 |
| optimize.Nelder-Mead rosen 5 | 2.46 ms | 20.3 us | 121.08 |
| integrate.solve_ivp BDF vdp | 34.4 ms | 270 us | 127.28 |
| optimize.fminbound | 33 us | 248 ns | 132.86 |
| optimize.linprog 30x50 | 1.08 ms | 7.97 us | 135.65 |
| optimize.minimize_scalar brent | 23.5 us | 154 ns | 152.83 |
| signal.ellip sos order 8 | 299 us | 1.91 us | 156.83 |
| integrate.quad_vec 3 | 225 us | 1.43 us | 157.91 |
| signal.butter bandpass sos order 4 | 259 us | 1.56 us | 165.79 |
| signal.cheby1 sos order 8 | 244 us | 1.21 us | 201.74 |
| optimize.L-BFGS-B rosen 10 | 3.83 ms | 18.9 us | 203.37 |
| differentiate.derivative sin 1 | 302 us | 1.46 us | 207.57 |
| signal.cheby2 sos order 8 | 268 us | 1.21 us | 222.41 |
| signal.butter sos order 8 | 238 us | 1.06 us | 223.89 |
| signal.butter ba order 8 | 74.4 us | 303 ns | 245.50 |
| optimize.CG rosen 10 | 39.6 ms | 94.6 us | 418.63 |
| optimize.Powell rosen 5 | 8.08 ms | 17.8 us | 453.49 |
| optimize.newton | 27.2 us | 56 ns | 486.36 |
