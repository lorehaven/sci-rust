447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.95**; sci-rs is faster in 294 cases, slower in 153.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 27.8 us | 105 us | 0.26 |
| fft.dctn 512x512 | 748 us | 2.83 ms | 0.26 |
| interpolate.interp1d linear eval 1e6 | 1.79 ms | 6.33 ms | 0.28 |
| fft.dct type1 1e5 | 2.26 ms | 7.78 ms | 0.29 |
| sparse.eigsh 2d 30x30 | 5.23 ms | 16.6 ms | 0.32 |
| linalg.solve_triangular 500 | 71.9 us | 212 us | 0.34 |
| interpolate.splrep 1000 | 67.2 us | 197 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.5 us | 196 us | 0.34 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 438 us | 0.36 |
| ndimage.rank_filter 256x256 | 1.87 ms | 5.2 ms | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.87 ms | 5.16 ms | 0.36 |
| ndimage.percentile_filter 256x256 | 1.78 ms | 4.84 ms | 0.37 |
| signal.freqz 8192 | 151 us | 395 us | 0.38 |
| signal.oaconvolve 1e6x1e3 | 8.54 ms | 21.6 ms | 0.40 |
| stats.trim_mean 1e5 | 616 us | 1.51 ms | 0.41 |
| ndimage.label 512x512 | 622 us | 1.52 ms | 0.41 |
| signal.remez 101 | 153 us | 368 us | 0.41 |
| signal.medfilt 1e5 | 714 us | 1.72 ms | 0.41 |
| stats.t.ppf(5) 1e5 | 16.9 ms | 38.7 ms | 0.44 |
| sparse.svds 2d 30x30 | 7.57 ms | 17.3 ms | 0.44 |
| special.betainc(2,3) 1e6 | 18.4 ms | 41.5 ms | 0.44 |
| sparse.csgraph.breadth_first_order 1e4 | 30.8 us | 68.7 us | 0.45 |
| stats.gaussian_kde 500x2 | 1.24 ms | 2.77 ms | 0.45 |
| signal.sosfreqz 8192 | 610 us | 1.36 ms | 0.45 |
| fft.fft2 1024x1024 | 3.29 ms | 7.3 ms | 0.45 |
| fft.fft2 512x512 | 650 us | 1.44 ms | 0.45 |
| special.softmax 1e6 | 921 us | 2.02 ms | 0.46 |
| special.betainc 1e5 | 1.88 ms | 4.12 ms | 0.46 |
| fft.rfft2 256x256 | 129 us | 275 us | 0.47 |
| stats.gaussian_kde 1000 | 4.56 ms | 9.66 ms | 0.47 |
| optimize.curve_fit exp 1000 | 172 us | 361 us | 0.48 |
| special.betainc(2,3) 1e3 | 19.2 us | 40.2 us | 0.48 |
| fft.fftn 64x64x64 | 792 us | 1.63 ms | 0.49 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 2.74 ms | 0.49 |
| cluster.linkage complete 1000 | 3.05 ms | 6.25 ms | 0.49 |
| fft.fft2 256x256 | 152 us | 309 us | 0.49 |
| fft.fft 1e6 | 5.62 ms | 11.2 ms | 0.50 |
| interpolate.CubicSpline eval 1e6 | 4.09 ms | 7.84 ms | 0.52 |
| cluster.linkage ward 1000 | 3.57 ms | 6.83 ms | 0.52 |
| fft.rfft2 512x512 | 565 us | 1.08 ms | 0.52 |
| cluster.linkage average 1000 | 3.19 ms | 6.03 ms | 0.53 |
| stats.beta.cdf(2,3) 1e5 | 2.22 ms | 4.2 ms | 0.53 |
| signal.spectrogram 1e5 | 531 us | 993 us | 0.53 |
| fft.fft 10007 | 295 us | 548 us | 0.54 |
| signal.medfilt2d 256x256 | 2.8 ms | 5.19 ms | 0.54 |
| special.erfcx 1e5 | 208 us | 383 us | 0.54 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.45 ms | 9.97 ms | 0.55 |
| stats.weibull_min.cdf(1.5) 1e5 | 852 us | 1.52 ms | 0.56 |
| stats.f.cdf(4,6) 1e5 | 2.29 ms | 4.08 ms | 0.56 |
| fft.dst type2 1e5 | 472 us | 834 us | 0.57 |
| fftpack.dst 1e5 | 473 us | 835 us | 0.57 |
| sparse.csgraph.floyd_warshall 300 | 8.18 ms | 14.2 ms | 0.57 |
| fft.rfft2 1024x1024 | 2.61 ms | 4.46 ms | 0.59 |
| cluster.cophenet 500 | 167 us | 282 us | 0.59 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.68 ms | 4.46 ms | 0.60 |
| spatial.squareform 1000 | 256 us | 427 us | 0.60 |
| spatial.Voronoi 1000 | 2.39 ms | 3.92 ms | 0.61 |
| interpolate.CubicSpline construct 1e5 | 1.53 ms | 2.51 ms | 0.61 |
| linalg.solve_banded 1e5 | 968 us | 1.58 ms | 0.61 |
| fft.dct type2 1e6 | 6.2 ms | 10.1 ms | 0.61 |
| special.roots_legendre 1000 | 13.8 ms | 22 ms | 0.63 |
| special.roots_laguerre 500 | 3.37 ms | 5.37 ms | 0.63 |
| spatial.pdist cosine 1000x10 | 804 us | 1.28 ms | 0.63 |
| sparse.csr tocsc 1e4 | 57.4 us | 90.9 us | 0.63 |
| signal.find_peaks 1e5 | 157 us | 249 us | 0.63 |
| fftpack.shift 1e5 | 841 us | 1.32 ms | 0.64 |
| fft.dct 1e5 | 460 us | 721 us | 0.64 |
| special.voigt_profile(1,0.5) 1e5 | 5.88 ms | 9.21 ms | 0.64 |
| fftpack.dct 1e5 | 457 us | 711 us | 0.64 |
| fft.dct type3 1e5 | 455 us | 702 us | 0.65 |
| special.betaincinv(2,3) 1e5 | 35.4 ms | 53.5 ms | 0.66 |
| cluster.linkage ward 300 | 376 us | 565 us | 0.66 |
| spatial.pdist correlation 1000x10 | 818 us | 1.23 ms | 0.67 |
| special.dawsn 1e5 | 258 us | 387 us | 0.67 |
| fft.fft 1e5 | 450 us | 673 us | 0.67 |
| fft.idct type2 1e5 | 472 us | 705 us | 0.67 |
| stats.beta.ppf(2,3) 1e5 | 35.9 ms | 53.5 ms | 0.67 |
| integrate.trapezoid 1e6 | 525 us | 774 us | 0.68 |
| special.softmax 1e5 | 97.8 us | 142 us | 0.69 |
| cluster.linkage centroid 1000 | 4.27 ms | 6.22 ms | 0.69 |
| sparse.csr transpose 1e4 | 62.9 us | 91 us | 0.69 |
| cluster.vq 1e5 | 1.96 ms | 2.82 ms | 0.69 |
| differentiate.derivative sin 1e3 | 1.07 ms | 1.54 ms | 0.70 |
| special.log_softmax 1e5 | 94.6 us | 135 us | 0.70 |
| fftpack.fft 1e5 | 451 us | 643 us | 0.70 |
| interpolate.CubicSpline 2000 eval 1e5 | 531 us | 755 us | 0.70 |
| signal.upfirdn 1e4 | 51.5 us | 73 us | 0.71 |
| special.erfinv 1e5 | 599 us | 837 us | 0.72 |
| ndimage.spline_filter 256x256 | 717 us | 999 us | 0.72 |
| fft.dct type2 1e3 | 4.8 us | 6.66 us | 0.72 |
| integrate.simpson 1e6 | 416 us | 567 us | 0.73 |
| stats.gmean 1e5 | 140 us | 190 us | 0.74 |
| ndimage.maximum_filter 512x512 | 2.16 ms | 2.92 ms | 0.74 |
| optimize.nnls 200x100 | 14.1 us | 18.9 us | 0.75 |
| signal.lfilter 1e6 | 3.72 ms | 4.92 ms | 0.76 |
| ndimage.zoom order1 256x256 x2 | 2.3 ms | 3.03 ms | 0.76 |
| signal.lfilter 1e5 | 375 us | 492 us | 0.76 |
| signal.filtfilt 1e5 | 797 us | 1.04 ms | 0.77 |
| ndimage.grey_erosion 256x256 | 459 us | 597 us | 0.77 |
| special.roots_laguerre 100 | 160 us | 209 us | 0.77 |
| ndimage.affine_transform 256x256 | 3.08 ms | 4 ms | 0.77 |
| ndimage.white_tophat 256x256 | 931 us | 1.21 ms | 0.77 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 2.93 ms | 0.78 |
| ndimage.grey_opening 256x256 | 924 us | 1.19 ms | 0.78 |
| special.stdtr(5) 1e5 | 7.31 ms | 9.38 ms | 0.78 |
| fftpack.cs_diff 1e5 | 834 us | 1.07 ms | 0.78 |
| fftpack.rfft 1e6 | 4.85 ms | 6.12 ms | 0.79 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.54 ms | 0.80 |
| ndimage.rotate 128x128 | 847 us | 1.06 ms | 0.80 |
| special.roots_legendre 100 | 174 us | 217 us | 0.80 |
| fftpack.tilbert 1e5 | 829 us | 1 ms | 0.83 |
| sparse.csr matmul 1e4 | 407 us | 492 us | 0.83 |
| special.expit 1e5 | 322 us | 388 us | 0.83 |
| linalg.sqrtm 100 | 2.02 ms | 2.44 ms | 0.83 |
| signal.hilbert 1e5 | 1.27 ms | 1.52 ms | 0.83 |
| ndimage.map_coordinates 128x128 2e4 | 867 us | 1.04 ms | 0.83 |
| signal.resample_poly 1e4 | 127 us | 152 us | 0.83 |
| fftpack.diff 1e5 | 837 us | 1 ms | 0.83 |
| stats.t.cdf(5) 1e5 | 9.62 ms | 11.5 ms | 0.84 |
| fftpack.irfft 1e5 | 425 us | 506 us | 0.84 |
| ndimage.binary_fill_holes 256x256 | 535 us | 633 us | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.9 ms | 41.2 ms | 0.85 |
| special.airy 1e5 | 16.8 ms | 19.8 ms | 0.85 |
| integrate.cumulative_trapezoid 1e6 | 2.98 ms | 3.5 ms | 0.85 |
| sparse.csr matvec 1e4 | 16.7 us | 19.6 us | 0.85 |
| special.logit 1e5 | 355 us | 417 us | 0.85 |
| ndimage.morphological_gradient 256x256 | 877 us | 1.03 ms | 0.85 |
| fftpack.rfft 1e5 | 411 us | 481 us | 0.85 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 232 us | 0.86 |
| fft.dct type4 1e5 | 451 us | 525 us | 0.86 |
| special.kv(2.5) 1e5 | 7 ms | 8.02 ms | 0.87 |
| special.roots_jacobi 200 | 854 us | 978 us | 0.87 |
| special.yv(1.5) 1e5 | 9.99 ms | 11.4 ms | 0.87 |
| cluster.kmeans 1e4 | 2.39 ms | 2.72 ms | 0.88 |
| cluster.kmeans2 1e4 | 1.31 ms | 1.47 ms | 0.89 |
| fftpack.hilbert 1e5 | 833 us | 933 us | 0.89 |
| special.erfcinv 1e5 | 742 us | 822 us | 0.90 |
| spatial.procrustes 1000x3 | 59.1 us | 65.4 us | 0.90 |
| special.ndtri 1e5 | 586 us | 644 us | 0.91 |
| linalg.norm 500 | 121 us | 129 us | 0.94 |
| sparse.diags 1e5 | 418 us | 442 us | 0.95 |
| fft.irfft 1e5 | 444 us | 467 us | 0.95 |
| sparse.gmres 2d 100x100 | 106 ms | 110 ms | 0.96 |
| integrate.trapezoid 1e5 | 61.1 us | 63.4 us | 0.96 |
| fft.fht 1e4 | 537 us | 555 us | 0.97 |
| special.iv(2.5) 1e5 | 7.86 ms | 8.1 ms | 0.97 |
| special.erf 1e6 | 7.45 ms | 7.67 ms | 0.97 |
| stats.ecdf 1e5 | 1.5 ms | 1.54 ms | 0.97 |
| special.erf 1e5 | 746 us | 764 us | 0.98 |
| fft.fft 1e3 | 4.37 us | 4.47 us | 0.98 |
| stats.kendalltau 2000 | 153 us | 156 us | 0.99 |
| linalg.pinv 200 | 10.5 ms | 10.7 ms | 0.99 |
| signal.fftconvolve 1e5x1e3 | 1.49 ms | 1.51 ms | 0.99 |
| special.ndtr 1e5 | 778 us | 778 us | 1.00 |
| special.erfi 1e5 | 595 us | 589 us | 1.01 |
| fft.rfft 1e6 | 5.17 ms | 5.09 ms | 1.02 |
| special.k1 1e5 | 2.18 ms | 2.15 ms | 1.02 |
| special.k0 1e5 | 2.16 ms | 2.12 ms | 1.02 |
| special.expn(2) 1e5 | 11.7 ms | 11.5 ms | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.6 ms | 5.45 ms | 1.03 |
| special.i0e 1e5 | 1.98 ms | 1.93 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.71 ms | 5.54 ms | 1.03 |
| special.gammainc(2.5) 1e6 | 57.3 ms | 55.4 ms | 1.03 |
| signal.detrend 1e5 | 1.11 ms | 1.08 ms | 1.04 |
| signal.sosfilt 1e5 | 433 us | 418 us | 1.04 |
| special.erfc 1e5 | 703 us | 677 us | 1.04 |
| cluster.linkage single 1000 | 1.08 ms | 1.04 ms | 1.04 |
| linalg.svd 50 | 254 us | 245 us | 1.04 |
| fft.rfft 1e5 | 434 us | 417 us | 1.04 |
| signal.resample 1e5 | 698 us | 670 us | 1.04 |
| special.i1 1e5 | 2.27 ms | 2.17 ms | 1.05 |
| integrate.cumulative_trapezoid 1e5 | 281 us | 267 us | 1.05 |
| special.erf 1e3 | 8.14 us | 7.63 us | 1.07 |
| special.roots_hermite 100 | 136 us | 127 us | 1.08 |
| linalg.solve_sylvester 100 | 4.48 ms | 4.14 ms | 1.08 |
| linalg.solve_toeplitz 5000 | 22.3 ms | 20.6 ms | 1.08 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.9 ms | 11.9 ms | 1.09 |
| ndimage.median_filter 128x128 k3 | 218 us | 200 us | 1.09 |
| stats.gamma.cdf(2.5) 1e5 | 6.11 ms | 5.61 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.4 ms | 10.5 ms | 1.09 |
| optimize.linear_sum_assignment 500 | 696 us | 638 us | 1.09 |
| special.gammaincinv(2.5) 1e5 | 26.7 ms | 24.4 ms | 1.09 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 1.11 ms | 1.10 |
| special.i0 1e5 | 2.37 ms | 2.15 ms | 1.10 |
| linalg.solve_toeplitz 1000 | 904 us | 819 us | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 27.1 ms | 24.5 ms | 1.11 |
| sparse.kron 100 | 211 us | 190 us | 1.11 |
| spatial.KDTree query_pairs 2000 | 404 us | 363 us | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.14 ms | 2.82 ms | 1.12 |
| sparse.bicgstab 2d 100x100 | 11 ms | 9.86 ms | 1.12 |
| fft.ifft 1e5 | 773 us | 691 us | 1.12 |
| spatial.pdist cityblock 1000x10 | 774 us | 691 us | 1.12 |
| special.j1 1e5 | 878 us | 783 us | 1.12 |
| linalg.polar 200 | 11.8 ms | 10.4 ms | 1.13 |
| ndimage.shift 256x256 | 2.71 ms | 2.4 ms | 1.13 |
| special.loggamma 1e5 | 709 us | 628 us | 1.13 |
| spatial.pdist sqeuclidean 1000x10 | 778 us | 688 us | 1.13 |
| special.ellipe 1e5 | 669 us | 592 us | 1.13 |
| sparse.minres 2d 100x100 | 7.1 ms | 6.28 ms | 1.13 |
| special.spence 1e5 | 1.01 ms | 890 us | 1.13 |
| stats.chi2.ppf(4) 1e5 | 20.8 ms | 18.3 ms | 1.14 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33 ms | 28.9 ms | 1.14 |
| signal.sosfiltfilt 1e5 | 1.02 ms | 895 us | 1.14 |
| ndimage.median_filter 512x512 k3 | 3.56 ms | 3.1 ms | 1.15 |
| interpolate.pchip construct 1e5 | 909 us | 791 us | 1.15 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 453 us | 394 us | 1.15 |
| linalg.eigh 200 | 9.12 ms | 7.92 ms | 1.15 |
| special.sici 1e5 | 1.19 ms | 1.03 ms | 1.15 |
| optimize.isotonic_regression 1e5 | 167 us | 144 us | 1.16 |
| special.j0 1e5 | 900 us | 773 us | 1.16 |
| linalg.solve_banded 1e3 | 18.5 us | 15.8 us | 1.17 |
| linalg.solve_continuous_lyapunov 100 | 2.95 ms | 2.52 ms | 1.17 |
| special.gammaln 1e5 | 693 us | 586 us | 1.18 |
| special.gammaln 1e6 | 6.9 ms | 5.81 ms | 1.19 |
| special.gamma 1e5 | 491 us | 411 us | 1.20 |
| signal.lfilter 1e3 | 5.96 us | 4.98 us | 1.20 |
| sparse.cg 2d 100x100 | 7.54 ms | 6.29 ms | 1.20 |
| linalg.sqrtm 200 | 17.2 ms | 14.4 ms | 1.20 |
| linalg.eig 50 | 239 us | 199 us | 1.20 |
| special.log_ndtr 1e5 | 1.25 ms | 1.04 ms | 1.20 |
| special.y1 1e5 | 1.15 ms | 957 us | 1.21 |
| stats.t.pdf(5) 1e5 | 2.5 ms | 2.05 ms | 1.22 |
| interpolate.akima construct 1e5 | 1.04 ms | 850 us | 1.23 |
| linalg.eigvalsh 200 | 1.5 ms | 1.22 ms | 1.23 |
| sparse.coo tocsr 8e4 | 286 us | 231 us | 1.24 |
| linalg.cholesky 200 | 339 us | 273 us | 1.24 |
| spatial.KDTree query 300 of 3000 | 291 us | 234 us | 1.25 |
| optimize.linear_sum_assignment 100 | 35 us | 27.9 us | 1.26 |
| special.y0 1e5 | 1.17 ms | 917 us | 1.28 |
| special.gammaln 1e3 | 7.67 us | 5.96 us | 1.29 |
| linalg.norm 200 | 20.1 us | 15.6 us | 1.29 |
| stats.yeojohnson 1e4 | 2.35 ms | 1.8 ms | 1.30 |
| fft.rfft 1e3 | 4.35 us | 3.33 us | 1.31 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 418 ms | 314 ms | 1.33 |
| ndimage.zoom 128x128 x2 | 2.14 ms | 1.61 ms | 1.33 |
| linalg.inv 50 | 41.3 us | 30.7 us | 1.34 |
| linalg.eigvals 200 | 7.22 ms | 5.34 ms | 1.35 |
| special.gamma 1e3 | 5.6 us | 4.14 us | 1.35 |
| linalg.eigh 500 | 88.5 ms | 64.8 ms | 1.37 |
| special.psi 1e5 | 678 us | 495 us | 1.37 |
| spatial.KDTree query 1e4 of 1e4 | 8.26 ms | 6.02 ms | 1.37 |
| linalg.eigvalsh 500 | 18.6 ms | 13.3 ms | 1.40 |
| signal.wiener 1e4 | 66.4 us | 46.9 us | 1.42 |
| stats.norm.ppf 1e5 | 1.06 ms | 740 us | 1.43 |
| stats.wasserstein_distance 1e5 | 17.8 ms | 12.4 ms | 1.44 |
| linalg.cholesky 500 | 4.69 ms | 3.26 ms | 1.44 |
| stats.energy_distance 1e5 | 17.8 ms | 12.4 ms | 1.44 |
| signal.fftconvolve 1e3x1e2 | 26.3 us | 18.2 us | 1.44 |
| cluster.whiten 1e5 | 2.3 ms | 1.59 ms | 1.45 |
| stats.norm.sf 1e5 | 1.12 ms | 771 us | 1.45 |
| special.jn_zeros 200 | 1.66 ms | 1.14 ms | 1.46 |
| linalg.solve_discrete_lyapunov 100 | 4.59 ms | 3.14 ms | 1.46 |
| signal.decimate 1e5 | 1.32 ms | 886 us | 1.48 |
| special.ellipk 1e5 | 693 us | 466 us | 1.49 |
| cluster.fcluster maxclust 500 | 58 us | 38.9 us | 1.49 |
| optimize.lsq_linear 200x100 | 972 us | 648 us | 1.50 |
| stats.kruskal 1e4 | 1.63 ms | 1.06 ms | 1.53 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 964 us | 1.53 |
| special.hyp1f1(1.5,2.5) 1e5 | 6.01 ms | 3.93 ms | 1.53 |
| stats.norm.cdf 1e5 | 1.12 ms | 731 us | 1.53 |
| stats.gamma.pdf(2.5) 1e5 | 1.72 ms | 1.12 ms | 1.53 |
| special.fresnel 1e5 | 2.56 ms | 1.65 ms | 1.55 |
| sparse.spsolve 2d 60x60 | 3.44 ms | 2.22 ms | 1.55 |
| special.exp1 1e5 | 16.7 ms | 10.7 ms | 1.55 |
| linalg.svdvals 200 | 3.72 ms | 2.38 ms | 1.56 |
| ndimage.distance_transform_edt 128x128 | 301 us | 191 us | 1.58 |
| stats.tukey_hsd 1e3 | 25.5 ms | 16.1 ms | 1.58 |
| stats.sigmaclip 1e5 | 120 us | 75.9 us | 1.59 |
| signal.savgol_filter 1e5 | 483 us | 303 us | 1.59 |
| linalg.eig 200 | 15.5 ms | 9.66 ms | 1.60 |
| stats.mannwhitneyu 1e5 | 12.6 ms | 7.6 ms | 1.66 |
| special.expi 1e5 | 8.33 ms | 4.99 ms | 1.67 |
| linalg.logm 100 | 10.6 ms | 6.31 ms | 1.68 |
| stats.iqr 1e5 | 447 us | 262 us | 1.70 |
| stats.norm.pdf 1e5 | 533 us | 313 us | 1.71 |
| special.logsumexp 1e5 | 213 us | 124 us | 1.72 |
| cluster.optimal_leaf_ordering 200 | 5.68 ms | 3.29 ms | 1.73 |
| linalg.solve pos 200 | 453 us | 261 us | 1.74 |
| optimize.root hybr 50 | 575 us | 330 us | 1.74 |
| linalg.svd 200 | 8.17 ms | 4.67 ms | 1.75 |
| integrate.romb 65537 | 66.4 us | 37.6 us | 1.77 |
| linalg.schur 200 | 13.3 ms | 7.54 ms | 1.77 |
| integrate.simpson 1e5 | 80.9 us | 45.2 us | 1.79 |
| linalg.null_space 200 | 8.24 ms | 4.6 ms | 1.79 |
| stats.laplace.pdf 1e5 | 499 us | 275 us | 1.81 |
| sparse.csgraph.dijkstra all 1000 | 80.6 ms | 44.3 ms | 1.82 |
| ndimage.gaussian_filter1d 512x512 | 1.08 ms | 588 us | 1.83 |
| stats.norm.cdf 1e6 | 14.1 ms | 7.71 ms | 1.84 |
| spatial.KDTree build 1e4 | 1.36 ms | 740 us | 1.84 |
| stats.expon.ppf 1e5 | 773 us | 417 us | 1.85 |
| ndimage.gaussian_filter 128x128 | 150 us | 80.4 us | 1.86 |
| linalg.lstsq 400x200 | 7.91 ms | 4.25 ms | 1.86 |
| stats.pearsonr 1e5 | 360 us | 193 us | 1.87 |
| optimize.least_squares exp 1000 | 493 us | 263 us | 1.87 |
| special.beta(2.5) 1e5 | 2.48 ms | 1.3 ms | 1.90 |
| linalg.qr 200 | 2.75 ms | 1.43 ms | 1.92 |
| stats.siegelslopes 1e3 | 6.45 ms | 3.34 ms | 1.93 |
| ndimage.sum_labels 256x256 | 195 us | 99.2 us | 1.96 |
| linalg.expm 50 | 378 us | 192 us | 1.96 |
| sparse.csgraph.johnson 300 | 7.42 ms | 3.73 ms | 1.99 |
| linalg.solve 50 | 30.6 us | 15.3 us | 2.00 |
| signal.convolve2d 128x128 | 471 us | 233 us | 2.02 |
| signal.convolve2d 512x512 | 7.24 ms | 3.57 ms | 2.03 |
| linalg.hessenberg 200 | 4.72 ms | 2.32 ms | 2.03 |
| linalg.solve pos 500 | 6.51 ms | 3.2 ms | 2.03 |
| special.zeta 1e5 | 1.25 ms | 605 us | 2.07 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.75 ms | 1.32 ms | 2.09 |
| linalg.svd 500 | 110 ms | 52.3 ms | 2.10 |
| linalg.svdvals 500 | 46.9 ms | 22.2 ms | 2.11 |
| special.zetac 1e5 | 1.23 ms | 580 us | 2.12 |
| stats.logistic.cdf 1e5 | 739 us | 341 us | 2.17 |
| linalg.sinm 100 | 11.2 ms | 5.17 ms | 2.17 |
| stats.linregress 1e5 | 337 us | 153 us | 2.21 |
| stats.binned_statistic 1e5 | 979 us | 419 us | 2.33 |
| special.logsumexp 1e6 | 4.98 ms | 2.11 ms | 2.36 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.07 ms | 1.29 ms | 2.39 |
| stats.rankdata 1e5 | 5.32 ms | 2.22 ms | 2.40 |
| linalg.det 200 | 677 us | 282 us | 2.40 |
| stats.ks_2samp 1e5 | 21 ms | 8.65 ms | 2.43 |
| linalg.expm 500 | 422 ms | 174 ms | 2.43 |
| linalg.lu_factor 200 | 676 us | 276 us | 2.44 |
| spatial.cdist euclidean 500x400 | 292 us | 119 us | 2.45 |
| stats.ranksums 1e5 | 12 ms | 4.9 ms | 2.46 |
| ndimage.gaussian_laplace 256x256 | 1.3 ms | 526 us | 2.47 |
| spatial.ConvexHull 1e5 | 7.09 ms | 2.86 ms | 2.48 |
| linalg.qr 500 | 46.2 ms | 18.4 ms | 2.51 |
| spatial.pdist euclidean 2000x3 | 2.82 ms | 1.12 ms | 2.51 |
| spatial.KDTree count_neighbors 2000 | 750 us | 297 us | 2.52 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.38 ms | 546 us | 2.53 |
| spatial.pdist 500x3 | 186 us | 72.5 us | 2.57 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.12 ms | 432 us | 2.60 |
| sparse.cg tridiagonal 2000 | 240 us | 91.8 us | 2.61 |
| signal.firwin 1001 | 61 us | 23.3 us | 2.62 |
| special.jv 1e5 | 32.3 ms | 12.3 ms | 2.63 |
| stats.zscore 1e6 | 1.59 ms | 596 us | 2.67 |
| stats.spearmanr 1e5 | 12.3 ms | 4.58 ms | 2.68 |
| special.jv(2.5) 1e3 | 327 us | 121 us | 2.70 |
| ndimage.correlate1d 512x512 | 595 us | 217 us | 2.74 |
| stats.shapiro 4000 | 145 us | 52.3 us | 2.76 |
| interpolate.splev 1e5 | 2.61 ms | 933 us | 2.80 |
| stats.median_abs_deviation 1e5 | 891 us | 318 us | 2.80 |
| linalg.expm 200 | 28.1 ms | 10 ms | 2.81 |
| interpolate.BSpline eval 1e5 | 2.64 ms | 929 us | 2.84 |
| ndimage.correlate 256x256 | 435 us | 149 us | 2.92 |
| ndimage.convolve 256x256 | 437 us | 149 us | 2.92 |
| linalg.solve 200 | 818 us | 278 us | 2.94 |
| interpolate.BarycentricInterpolator 200 | 6.12 ms | 2.08 ms | 2.95 |
| stats.mood 1e4 | 1.02 ms | 345 us | 2.97 |
| stats.hmean 1e5 | 161 us | 52.7 us | 3.06 |
| sparse.spsolve 2d 30x30 | 719 us | 230 us | 3.13 |
| linalg.det 500 | 9.15 ms | 2.92 ms | 3.13 |
| sparse.splu 2d 30x30 | 724 us | 230 us | 3.14 |
| linalg.lu_factor 500 | 9.2 ms | 2.93 ms | 3.14 |
| signal.welch 1e6 | 23.2 ms | 7.31 ms | 3.17 |
| signal.correlate 1e4x1e2 | 262 us | 81.9 us | 3.20 |
| stats.norm.cdf 1e3 | 24.8 us | 7.73 us | 3.20 |
| signal.convolve 1e4x1e2 | 262 us | 81.7 us | 3.21 |
| linalg.inv 200 | 2.08 ms | 646 us | 3.21 |
| stats.zscore 1e5 | 196 us | 59.5 us | 3.30 |
| linalg.solve 500 | 9.83 ms | 2.97 ms | 3.31 |
| stats.ks_1samp 1e5 | 5.31 ms | 1.59 ms | 3.35 |
| linalg.inv 500 | 27.7 ms | 8.24 ms | 3.36 |
| spatial.Delaunay 2000 | 2.56 ms | 716 us | 3.58 |
| stats.theilslopes 1e3 | 32.4 ms | 8.91 ms | 3.64 |
| ndimage.gaussian_filter 1024x1024 | 14.8 ms | 3.79 ms | 3.89 |
| ndimage.gaussian_filter 512x512 | 3.43 ms | 852 us | 4.03 |
| spatial.ConvexHull 1e4 | 740 us | 183 us | 4.04 |
| signal.coherence 1e5 | 24 ms | 5.64 ms | 4.26 |
| stats.boxcox 1e4 | 5.79 ms | 1.33 ms | 4.35 |
| special.roots_hermite 500 | 1.11 ms | 249 us | 4.47 |
| stats.sem 1e5 | 139 us | 30.5 us | 4.55 |
| differentiate.hessian 4 | 7.51 ms | 1.63 ms | 4.61 |
| spatial.distance_matrix 500x400 | 3.04 ms | 649 us | 4.68 |
| stats.variation 1e5 | 189 us | 39.9 us | 4.73 |
| stats.ttest_rel 1e5 | 268 us | 56.5 us | 4.75 |
| stats.levene 1e4 | 327 us | 65.5 us | 4.99 |
| stats.ttest_ind 1e5 | 434 us | 81.9 us | 5.30 |
| stats.ttest_ind welch 1e5 | 431 us | 81 us | 5.33 |
| stats.f_oneway 1e4 | 196 us | 33 us | 5.96 |
| ndimage.laplace 512x512 | 2.09 ms | 334 us | 6.25 |
| signal.csd 1e5 | 11.9 ms | 1.89 ms | 6.28 |
| interpolate.make_smoothing_spline 300 | 1.51 ms | 233 us | 6.48 |
| stats.ttest_1samp 1e5 | 265 us | 40.5 us | 6.55 |
| sparse.spsolve tridiagonal 2000 | 249 us | 38 us | 6.56 |
| stats.norm.logpdf 1e5 | 525 us | 77.4 us | 6.78 |
| signal.welch 2e4 | 1.27 ms | 187 us | 6.82 |
| ndimage.binary_dilation 512x512 | 652 us | 94.9 us | 6.87 |
| spatial.Delaunay 200 | 241 us | 34 us | 7.08 |
| ndimage.uniform_filter 1024x1024 | 11 ms | 1.54 ms | 7.09 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.3 ms | 1.65 ms | 7.45 |
| stats.shapiro 1e3 | 90.6 us | 12.1 us | 7.49 |
| interpolate.griddata linear 2000 eval 1e4 | 12.3 ms | 1.6 ms | 7.72 |
| ndimage.binary_erosion 512x512 | 735 us | 94.3 us | 7.79 |
| optimize.direct rosen 2 | 3.95 ms | 497 us | 7.94 |
| ndimage.uniform_filter 512x512 | 2.5 ms | 308 us | 8.10 |
| ndimage.prewitt 512x512 | 1.89 ms | 232 us | 8.14 |
| ndimage.binary_opening 512x512 | 1.65 ms | 189 us | 8.72 |
| signal.periodogram 1e5 | 5.07 ms | 556 us | 9.12 |
| ndimage.sobel 512x512 | 2.21 ms | 235 us | 9.41 |
| stats.wilcoxon 1e3 | 208 us | 19.2 us | 10.83 |
| integrate.fixed_quad 100 | 8.97 us | 784 ns | 11.44 |
| differentiate.jacobian 5 | 484 us | 41.6 us | 11.65 |
| integrate.odeint 200 | 2.75 ms | 224 us | 12.26 |
| signal.firwin 101 | 30.7 us | 2.37 us | 12.93 |
| stats.skew 1e6 | 36 ms | 2.37 ms | 15.21 |
| optimize.root hybr 10 | 158 us | 9.08 us | 17.41 |
| integrate.quad oscillatory | 344 us | 15.4 us | 22.33 |
| integrate.quad sin | 278 us | 11.3 us | 24.49 |
| stats.bartlett 1e4 | 223 us | 8.41 us | 26.50 |
| stats.describe 1e5 | 7.51 ms | 276 us | 27.21 |
| optimize.BFGS rosen_der 10 | 1.5 ms | 53.8 us | 27.87 |
| integrate.dblquad exp | 151 us | 4.9 us | 30.80 |
| stats.skew 1e5 | 3.65 ms | 116 us | 31.45 |
| stats.normaltest 1e5 | 7.3 ms | 222 us | 32.91 |
| stats.kurtosis 1e5 | 3.66 ms | 105 us | 34.86 |
| integrate.tanhsinh exp | 505 us | 13.7 us | 36.84 |
| cluster.leaves_list 500 | 61.8 us | 1.56 us | 39.57 |
| stats.jarque_bera 1e5 | 7.27 ms | 130 us | 56.08 |
| optimize.linprog 100x200 | 5.76 ms | 86.2 us | 66.86 |
| integrate.solve_ivp Radau vdp | 44.2 ms | 655 us | 67.52 |
| optimize.brenth | 5.72 us | 83 ns | 68.93 |
| optimize.brentq | 5.91 us | 84 ns | 70.38 |
| optimize.bisect | 27.1 us | 376 ns | 71.99 |
| integrate.solve_ivp DOP853 | 23.8 ms | 287 us | 83.14 |
| optimize.ridder | 8.13 us | 97 ns | 83.86 |
| signal.bessel sos order 8 | 727 us | 8.66 us | 84.00 |
| integrate.solve_ivp RK45 | 25 ms | 281 us | 88.88 |
| integrate.solve_ivp RK23 | 53.5 ms | 592 us | 90.30 |
| optimize.BFGS rosen 10 | 5.73 ms | 61.1 us | 93.68 |
| special.struve(1.5) 1e5 | 394 ms | 3.79 ms | 104.03 |
| optimize.Nelder-Mead rosen 5 | 2.41 ms | 20.5 us | 117.77 |
| integrate.solve_ivp BDF vdp | 33.1 ms | 281 us | 117.77 |
| optimize.fminbound | 32.4 us | 245 ns | 132.31 |
| optimize.linprog 30x50 | 1.07 ms | 7.71 us | 138.33 |
| signal.ellip sos order 8 | 285 us | 1.89 us | 150.45 |
| integrate.quad_vec 3 | 223 us | 1.46 us | 152.96 |
| optimize.minimize_scalar brent | 23.6 us | 153 ns | 154.13 |
| signal.butter bandpass sos order 4 | 253 us | 1.58 us | 159.65 |
| signal.cheby1 sos order 8 | 242 us | 1.18 us | 204.20 |
| optimize.L-BFGS-B rosen 10 | 3.77 ms | 18.4 us | 205.23 |
| signal.butter sos order 8 | 236 us | 1.15 us | 205.85 |
| signal.cheby2 sos order 8 | 256 us | 1.2 us | 214.31 |
| differentiate.derivative sin 1 | 298 us | 1.36 us | 219.27 |
| signal.butter ba order 8 | 72.8 us | 301 ns | 241.96 |
| optimize.CG rosen 10 | 39.2 ms | 98.1 us | 399.11 |
| optimize.Powell rosen 5 | 7.97 ms | 18.3 us | 436.47 |
| optimize.newton | 26.8 us | 56 ns | 478.32 |
