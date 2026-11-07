447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **2.03**; sci-rs is faster in 301 cases, slower in 146.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| sparse.csgraph.connected_components 1e4 | 28.6 us | 116 us | 0.25 |
| sparse.eigsh 2d 30x30 | 5.39 ms | 16.8 ms | 0.32 |
| interpolate.splrep 1000 | 67.3 us | 201 us | 0.33 |
| linalg.solve_triangular 500 | 73.6 us | 219 us | 0.34 |
| interpolate.make_interp_spline 1000 | 67.6 us | 198 us | 0.34 |
| sparse.reverse_cuthill_mckee 1e4 | 159 us | 443 us | 0.36 |
| ndimage.median_filter 256x256 k5 | 1.9 ms | 5.09 ms | 0.37 |
| ndimage.rank_filter 256x256 | 1.93 ms | 5.1 ms | 0.38 |
| ndimage.percentile_filter 256x256 | 1.84 ms | 4.78 ms | 0.39 |
| signal.freqz 8192 | 152 us | 395 us | 0.39 |
| fft.dctn 512x512 | 735 us | 1.86 ms | 0.39 |
| signal.remez 101 | 153 us | 375 us | 0.41 |
| signal.medfilt 1e5 | 731 us | 1.78 ms | 0.41 |
| sparse.svds 2d 30x30 | 7.4 ms | 18 ms | 0.41 |
| stats.trim_mean 1e5 | 640 us | 1.55 ms | 0.41 |
| stats.t.ppf(5) 1e5 | 17.3 ms | 40.4 ms | 0.43 |
| special.betainc(2,3) 1e6 | 18.6 ms | 42.8 ms | 0.43 |
| signal.sosfreqz 8192 | 603 us | 1.35 ms | 0.45 |
| stats.gaussian_kde 500x2 | 1.25 ms | 2.8 ms | 0.45 |
| special.softmax 1e6 | 971 us | 2.13 ms | 0.45 |
| special.betainc 1e5 | 1.9 ms | 4.18 ms | 0.46 |
| signal.oaconvolve 1e6x1e3 | 10.3 ms | 22.2 ms | 0.47 |
| special.betainc(2,3) 1e3 | 19.4 us | 41.3 us | 0.47 |
| stats.gaussian_kde 1000 | 4.58 ms | 9.61 ms | 0.48 |
| interpolate.UnivariateSpline 500 | 1.35 ms | 2.78 ms | 0.49 |
| optimize.curve_fit exp 1000 | 173 us | 354 us | 0.49 |
| stats.beta.cdf(2,3) 1e5 | 2.26 ms | 4.32 ms | 0.52 |
| signal.spectrogram 1e5 | 529 us | 1e+03 us | 0.53 |
| cluster.linkage complete 1000 | 3.11 ms | 5.79 ms | 0.54 |
| interpolate.CubicSpline eval 1e6 | 4.21 ms | 7.82 ms | 0.54 |
| special.erfcx 1e5 | 210 us | 382 us | 0.55 |
| signal.medfilt2d 256x256 | 2.89 ms | 5.25 ms | 0.55 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.41 ms | 9.61 ms | 0.56 |
| stats.weibull_min.cdf(1.5) 1e5 | 852 us | 1.52 ms | 0.56 |
| cluster.linkage ward 1000 | 3.68 ms | 6.41 ms | 0.57 |
| cluster.cophenet 500 | 169 us | 295 us | 0.58 |
| cluster.linkage average 1000 | 3.26 ms | 5.65 ms | 0.58 |
| sparse.csgraph.floyd_warshall 300 | 8.28 ms | 14.3 ms | 0.58 |
| spatial.Voronoi 1000 | 2.36 ms | 4.07 ms | 0.58 |
| stats.f.cdf(4,6) 1e5 | 2.38 ms | 4.09 ms | 0.58 |
| ndimage.maximum_filter 512x512 | 2.15 ms | 3.65 ms | 0.59 |
| ndimage.minimum_filter 512x512 | 2.18 ms | 3.68 ms | 0.59 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.66 ms | 4.49 ms | 0.59 |
| spatial.squareform 1000 | 258 us | 426 us | 0.61 |
| interpolate.CubicSpline construct 1e5 | 1.55 ms | 2.55 ms | 0.61 |
| special.roots_laguerre 500 | 3.48 ms | 5.67 ms | 0.61 |
| special.roots_legendre 1000 | 14.3 ms | 22.9 ms | 0.62 |
| special.voigt_profile(1,0.5) 1e5 | 5.97 ms | 9.56 ms | 0.62 |
| fft.dct type1 1e5 | 2.27 ms | 3.61 ms | 0.63 |
| signal.find_peaks 1e5 | 167 us | 264 us | 0.63 |
| fft.dct type2 1e6 | 6.43 ms | 10.1 ms | 0.64 |
| linalg.solve_banded 1e5 | 1.02 ms | 1.59 ms | 0.64 |
| sparse.csr tocsc 1e4 | 57.9 us | 90.1 us | 0.64 |
| fftpack.shift 1e5 | 846 us | 1.31 ms | 0.64 |
| spatial.pdist correlation 1000x10 | 822 us | 1.26 ms | 0.65 |
| spatial.pdist cosine 1000x10 | 803 us | 1.23 ms | 0.65 |
| special.betaincinv(2,3) 1e5 | 36.1 ms | 55.2 ms | 0.65 |
| integrate.cumulative_trapezoid 1e6 | 3 ms | 4.59 ms | 0.65 |
| fft.fft2 256x256 | 153 us | 228 us | 0.67 |
| special.log_softmax 1e5 | 92.6 us | 138 us | 0.67 |
| special.softmax 1e5 | 98.4 us | 146 us | 0.67 |
| special.dawsn 1e5 | 259 us | 386 us | 0.67 |
| differentiate.derivative sin 1e3 | 1.09 ms | 1.6 ms | 0.68 |
| ndimage.label 512x512 | 634 us | 934 us | 0.68 |
| stats.beta.ppf(2,3) 1e5 | 37.3 ms | 54.8 ms | 0.68 |
| ndimage.spline_filter 256x256 | 712 us | 1.04 ms | 0.68 |
| cluster.linkage ward 300 | 393 us | 572 us | 0.69 |
| signal.upfirdn 1e4 | 51.8 us | 74.7 us | 0.69 |
| cluster.vq 1e5 | 1.97 ms | 2.84 ms | 0.69 |
| sparse.csr transpose 1e4 | 63.5 us | 90.9 us | 0.70 |
| fftpack.dst 1e5 | 472 us | 666 us | 0.71 |
| interpolate.CubicSpline 2000 eval 1e5 | 539 us | 757 us | 0.71 |
| fft.dst type2 1e5 | 482 us | 670 us | 0.72 |
| cluster.linkage centroid 1000 | 4.26 ms | 5.87 ms | 0.73 |
| special.erfinv 1e5 | 607 us | 836 us | 0.73 |
| fft.fftn 64x64x64 | 805 us | 1.11 ms | 0.73 |
| ndimage.zoom order1 256x256 x2 | 2.29 ms | 3.07 ms | 0.75 |
| optimize.nnls 200x100 | 14.1 us | 18.9 us | 0.75 |
| special.stdtr(5) 1e5 | 7.35 ms | 9.77 ms | 0.75 |
| signal.lfilter 1e6 | 3.81 ms | 5.02 ms | 0.76 |
| stats.gmean 1e5 | 146 us | 192 us | 0.76 |
| special.roots_laguerre 100 | 167 us | 219 us | 0.76 |
| signal.lfilter 1e5 | 378 us | 492 us | 0.77 |
| integrate.trapezoid 1e6 | 567 us | 733 us | 0.77 |
| fftpack.cs_diff 1e5 | 834 us | 1.07 ms | 0.78 |
| ndimage.grey_erosion 256x256 | 469 us | 594 us | 0.79 |
| ndimage.white_tophat 256x256 | 950 us | 1.2 ms | 0.79 |
| integrate.simpson 1e6 | 448 us | 560 us | 0.80 |
| ndimage.grey_opening 256x256 | 953 us | 1.19 ms | 0.80 |
| signal.filtfilt 1e5 | 832 us | 1.03 ms | 0.80 |
| ndimage.affine_transform 256x256 | 3.22 ms | 4 ms | 0.81 |
| special.roots_legendre 100 | 181 us | 224 us | 0.81 |
| stats.t.cdf(5) 1e5 | 9.81 ms | 12 ms | 0.82 |
| fft.idct type2 1e5 | 474 us | 577 us | 0.82 |
| special.expit 1e5 | 321 us | 390 us | 0.82 |
| fftpack.dct 1e5 | 458 us | 554 us | 0.83 |
| fft.dct type3 1e5 | 454 us | 549 us | 0.83 |
| stats.lognorm.cdf(0.5) 1e5 | 1.27 ms | 1.54 ms | 0.83 |
| signal.resample_poly 1e4 | 128 us | 154 us | 0.83 |
| fft.dct 1e5 | 466 us | 560 us | 0.83 |
| fftpack.diff 1e5 | 828 us | 993 us | 0.83 |
| fftpack.rfft 1e6 | 5.12 ms | 6.13 ms | 0.84 |
| fftpack.irfft 1e5 | 424 us | 506 us | 0.84 |
| sparse.csr matmul 1e4 | 414 us | 492 us | 0.84 |
| linalg.sqrtm 100 | 2.07 ms | 2.45 ms | 0.84 |
| spatial.pdist minkowski3 1000x10 | 35 ms | 41.5 ms | 0.84 |
| sparse.csr matvec 1e4 | 16.9 us | 20 us | 0.84 |
| special.logit 1e5 | 352 us | 417 us | 0.84 |
| ndimage.rotate 128x128 | 895 us | 1.06 ms | 0.84 |
| fftpack.tilbert 1e5 | 842 us | 992 us | 0.85 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 233 us | 0.85 |
| spatial.procrustes 1000x3 | 59.1 us | 69.4 us | 0.85 |
| fftpack.rfft 1e5 | 413 us | 478 us | 0.86 |
| fft.fft2 1024x1024 | 3.43 ms | 3.96 ms | 0.87 |
| special.yv(1.5) 1e5 | 9.96 ms | 11.4 ms | 0.87 |
| fft.rfft2 256x256 | 129 us | 147 us | 0.88 |
| cluster.kmeans 1e4 | 2.4 ms | 2.71 ms | 0.88 |
| stats.kendalltau 2000 | 158 us | 178 us | 0.88 |
| fft.fft2 512x512 | 650 us | 734 us | 0.89 |
| ndimage.morphological_gradient 256x256 | 911 us | 1.03 ms | 0.89 |
| special.airy 1e5 | 17.6 ms | 19.7 ms | 0.89 |
| special.kv(2.5) 1e5 | 7.12 ms | 7.97 ms | 0.89 |
| ndimage.map_coordinates 128x128 2e4 | 930 us | 1.04 ms | 0.89 |
| cluster.kmeans2 1e4 | 1.33 ms | 1.48 ms | 0.90 |
| special.roots_jacobi 200 | 889 us | 991 us | 0.90 |
| fftpack.hilbert 1e5 | 833 us | 928 us | 0.90 |
| fft.rfft2 512x512 | 568 us | 627 us | 0.91 |
| integrate.trapezoid 1e5 | 61.5 us | 65 us | 0.95 |
| special.ndtri 1e5 | 608 us | 640 us | 0.95 |
| linalg.norm 500 | 123 us | 128 us | 0.96 |
| special.erfcinv 1e5 | 784 us | 818 us | 0.96 |
| sparse.csgraph.breadth_first_order 1e4 | 31 us | 32.3 us | 0.96 |
| sparse.diags 1e5 | 412 us | 430 us | 0.96 |
| fft.fft 1e6 | 5.86 ms | 6.1 ms | 0.96 |
| special.erf 1e5 | 750 us | 771 us | 0.97 |
| fft.fft 1e5 | 450 us | 462 us | 0.97 |
| fft.rfft2 1024x1024 | 2.66 ms | 2.72 ms | 0.98 |
| fft.fht 1e4 | 540 us | 551 us | 0.98 |
| signal.hilbert 1e5 | 1.26 ms | 1.29 ms | 0.98 |
| stats.ecdf 1e5 | 1.55 ms | 1.58 ms | 0.98 |
| fftpack.fft 1e5 | 457 us | 463 us | 0.99 |
| linalg.pinv 200 | 10.6 ms | 10.7 ms | 0.99 |
| interpolate.interp1d linear eval 1e6 | 1.85 ms | 1.86 ms | 0.99 |
| fft.irfft 1e5 | 445 us | 446 us | 1.00 |
| special.erf 1e6 | 7.61 ms | 7.63 ms | 1.00 |
| ndimage.binary_fill_holes 256x256 | 523 us | 524 us | 1.00 |
| special.expn(2) 1e5 | 11.8 ms | 11.7 ms | 1.00 |
| special.iv(2.5) 1e5 | 8.09 ms | 8.05 ms | 1.00 |
| signal.detrend 1e5 | 1.11 ms | 1.1 ms | 1.01 |
| special.ndtr 1e5 | 788 us | 776 us | 1.02 |
| special.erfc 1e5 | 690 us | 677 us | 1.02 |
| sparse.gmres 2d 100x100 | 108 ms | 106 ms | 1.02 |
| signal.fftconvolve 1e5x1e3 | 1.52 ms | 1.49 ms | 1.02 |
| special.gammaincc(2.5) 1e5 | 5.66 ms | 5.49 ms | 1.03 |
| signal.resample 1e5 | 692 us | 671 us | 1.03 |
| special.erfi 1e5 | 601 us | 582 us | 1.03 |
| fft.dct type4 1e5 | 450 us | 435 us | 1.03 |
| fft.rfft 1e5 | 432 us | 417 us | 1.04 |
| special.k0 1e5 | 2.22 ms | 2.14 ms | 1.04 |
| special.gammainc(2.5) 1e6 | 58 ms | 55.5 ms | 1.05 |
| special.k1 1e5 | 2.25 ms | 2.15 ms | 1.05 |
| special.gammainc(2.5) 1e5 | 5.84 ms | 5.56 ms | 1.05 |
| linalg.svd 50 | 258 us | 245 us | 1.05 |
| signal.sosfilt 1e5 | 442 us | 417 us | 1.06 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 13.1 ms | 12.3 ms | 1.07 |
| special.i0e 1e5 | 2.06 ms | 1.93 ms | 1.07 |
| fft.rfft 1e6 | 5.36 ms | 5.01 ms | 1.07 |
| integrate.cumulative_trapezoid 1e5 | 288 us | 269 us | 1.07 |
| cluster.linkage single 1000 | 1.12 ms | 1.05 ms | 1.07 |
| ndimage.median_filter 128x128 k3 | 218 us | 203 us | 1.08 |
| linalg.solve_sylvester 100 | 4.47 ms | 4.15 ms | 1.08 |
| special.erf 1e3 | 8.22 us | 7.61 us | 1.08 |
| fft.dct type2 1e3 | 4.81 us | 4.45 us | 1.08 |
| special.roots_hermite 100 | 142 us | 131 us | 1.08 |
| special.polygamma(2) 1e5 | 11.6 ms | 10.7 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.2 ms | 5.71 ms | 1.09 |
| sparse.bicgstab 2d 100x100 | 10.8 ms | 9.96 ms | 1.09 |
| optimize.linear_sum_assignment 500 | 700 us | 644 us | 1.09 |
| special.i1 1e5 | 2.37 ms | 2.17 ms | 1.09 |
| special.gammaincinv(2.5) 1e5 | 27.2 ms | 24.9 ms | 1.09 |
| interpolate.RBFInterpolator 500 eval 1e4 | 32.8 ms | 29.8 ms | 1.10 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 1.1 ms | 1.10 |
| fft.fft 10007 | 294 us | 266 us | 1.11 |
| ndimage.shift 256x256 | 2.69 ms | 2.42 ms | 1.11 |
| special.j1 1e5 | 890 us | 796 us | 1.12 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 452 us | 404 us | 1.12 |
| spatial.KDTree query_pairs 2000 | 403 us | 360 us | 1.12 |
| sparse.minres 2d 100x100 | 7.28 ms | 6.49 ms | 1.12 |
| spatial.pdist cityblock 1000x10 | 777 us | 691 us | 1.12 |
| stats.gamma.ppf(2.5) 1e5 | 27.8 ms | 24.7 ms | 1.12 |
| ndimage.median_filter 512x512 k3 | 3.56 ms | 3.15 ms | 1.13 |
| linalg.polar 200 | 12 ms | 10.6 ms | 1.13 |
| fft.ifft 1e5 | 773 us | 682 us | 1.13 |
| spatial.pdist sqeuclidean 1000x10 | 781 us | 689 us | 1.13 |
| special.ellipe 1e5 | 673 us | 590 us | 1.14 |
| special.spence 1e5 | 1.01 ms | 888 us | 1.14 |
| special.i0 1e5 | 2.46 ms | 2.14 ms | 1.15 |
| stats.chi2.cdf(4) 1e5 | 3.29 ms | 2.87 ms | 1.15 |
| special.j0 1e5 | 915 us | 785 us | 1.16 |
| linalg.sqrtm 200 | 17.4 ms | 14.9 ms | 1.17 |
| special.sici 1e5 | 1.21 ms | 1.03 ms | 1.17 |
| interpolate.pchip construct 1e5 | 917 us | 780 us | 1.18 |
| stats.chi2.ppf(4) 1e5 | 21.6 ms | 18.4 ms | 1.18 |
| optimize.isotonic_regression 1e5 | 170 us | 144 us | 1.18 |
| linalg.solve_continuous_lyapunov 100 | 2.94 ms | 2.49 ms | 1.18 |
| signal.sosfiltfilt 1e5 | 1.05 ms | 884 us | 1.18 |
| special.loggamma 1e5 | 717 us | 604 us | 1.19 |
| linalg.solve_banded 1e3 | 18.8 us | 15.8 us | 1.19 |
| sparse.cg 2d 100x100 | 7.57 ms | 6.34 ms | 1.19 |
| interpolate.akima construct 1e5 | 1.04 ms | 870 us | 1.19 |
| special.gammaln 1e5 | 692 us | 579 us | 1.20 |
| linalg.eigh 200 | 9.48 ms | 7.92 ms | 1.20 |
| special.gammaln 1e6 | 7.01 ms | 5.82 ms | 1.21 |
| fft.fft 1e3 | 4.41 us | 3.65 us | 1.21 |
| signal.lfilter 1e3 | 6.02 us | 4.97 us | 1.21 |
| special.gamma 1e5 | 510 us | 419 us | 1.22 |
| special.log_ndtr 1e5 | 1.28 ms | 1.04 ms | 1.23 |
| special.y1 1e5 | 1.19 ms | 969 us | 1.23 |
| stats.t.pdf(5) 1e5 | 2.53 ms | 2.04 ms | 1.24 |
| sparse.coo tocsr 8e4 | 284 us | 229 us | 1.24 |
| linalg.eig 50 | 247 us | 199 us | 1.24 |
| linalg.eigvalsh 200 | 1.53 ms | 1.23 ms | 1.24 |
| optimize.linear_sum_assignment 100 | 35 us | 28 us | 1.25 |
| linalg.cholesky 200 | 343 us | 274 us | 1.25 |
| special.y0 1e5 | 1.21 ms | 944 us | 1.28 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 419 ms | 323 ms | 1.30 |
| spatial.KDTree query 300 of 3000 | 300 us | 230 us | 1.31 |
| stats.yeojohnson 1e4 | 2.39 ms | 1.81 ms | 1.33 |
| special.gammaln 1e3 | 7.75 us | 5.83 us | 1.33 |
| linalg.inv 50 | 42 us | 31.4 us | 1.34 |
| fft.rfft 1e3 | 4.44 us | 3.3 us | 1.35 |
| linalg.norm 200 | 20.9 us | 15.5 us | 1.35 |
| linalg.eigvals 200 | 7.28 ms | 5.38 ms | 1.35 |
| special.gamma 1e3 | 5.72 us | 4.22 us | 1.36 |
| sparse.kron 100 | 210 us | 153 us | 1.38 |
| spatial.KDTree query 1e4 of 1e4 | 8.29 ms | 6.01 ms | 1.38 |
| ndimage.zoom 128x128 x2 | 2.23 ms | 1.61 ms | 1.39 |
| linalg.solve_toeplitz 5000 | 22.5 ms | 16.1 ms | 1.39 |
| special.psi 1e5 | 696 us | 500 us | 1.39 |
| linalg.eigvalsh 500 | 18.7 ms | 13.4 ms | 1.40 |
| special.jn_zeros 200 | 1.67 ms | 1.19 ms | 1.41 |
| linalg.eigh 500 | 91.8 ms | 64.7 ms | 1.42 |
| signal.wiener 1e4 | 66.6 us | 46.9 us | 1.42 |
| linalg.solve_toeplitz 1000 | 908 us | 638 us | 1.42 |
| cluster.whiten 1e5 | 2.26 ms | 1.58 ms | 1.43 |
| stats.norm.sf 1e5 | 1.13 ms | 784 us | 1.44 |
| linalg.solve_discrete_lyapunov 100 | 4.54 ms | 3.14 ms | 1.45 |
| signal.fftconvolve 1e3x1e2 | 26.6 us | 18.3 us | 1.45 |
| stats.norm.ppf 1e5 | 1.1 ms | 759 us | 1.45 |
| optimize.lsq_linear 200x100 | 987 us | 666 us | 1.48 |
| stats.energy_distance 1e5 | 18.5 ms | 12.5 ms | 1.48 |
| linalg.cholesky 500 | 4.83 ms | 3.25 ms | 1.48 |
| special.ellipk 1e5 | 693 us | 467 us | 1.49 |
| signal.decimate 1e5 | 1.33 ms | 890 us | 1.49 |
| stats.wasserstein_distance 1e5 | 18.6 ms | 12.4 ms | 1.50 |
| special.hyp1f1(1.5,2.5) 1e5 | 6.07 ms | 4.02 ms | 1.51 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 708 us | 1.51 |
| stats.gamma.pdf(2.5) 1e5 | 1.73 ms | 1.15 ms | 1.51 |
| ndimage.distance_transform_edt 128x128 | 293 us | 192 us | 1.53 |
| spatial.pdist chebyshev 1000x10 | 1.48 ms | 966 us | 1.53 |
| cluster.fcluster maxclust 500 | 59.1 us | 38.6 us | 1.53 |
| stats.norm.cdf 1e5 | 1.14 ms | 731 us | 1.56 |
| sparse.spsolve 2d 60x60 | 3.41 ms | 2.18 ms | 1.57 |
| stats.kruskal 1e4 | 1.67 ms | 1.06 ms | 1.57 |
| special.fresnel 1e5 | 2.62 ms | 1.66 ms | 1.58 |
| stats.sigmaclip 1e5 | 123 us | 76.4 us | 1.61 |
| signal.savgol_filter 1e5 | 488 us | 303 us | 1.61 |
| stats.tukey_hsd 1e3 | 25.9 ms | 16.1 ms | 1.61 |
| linalg.logm 100 | 10.8 ms | 6.66 ms | 1.61 |
| special.exp1 1e5 | 17.4 ms | 10.8 ms | 1.62 |
| linalg.svdvals 200 | 3.91 ms | 2.4 ms | 1.63 |
| linalg.eig 200 | 15.8 ms | 9.71 ms | 1.63 |
| stats.norm.pdf 1e5 | 536 us | 316 us | 1.70 |
| stats.mannwhitneyu 1e5 | 13.1 ms | 7.63 ms | 1.71 |
| special.expi 1e5 | 8.72 ms | 4.99 ms | 1.75 |
| cluster.optimal_leaf_ordering 200 | 5.73 ms | 3.25 ms | 1.76 |
| integrate.romb 65537 | 66.6 us | 37.7 us | 1.76 |
| linalg.solve pos 200 | 464 us | 263 us | 1.77 |
| optimize.root hybr 50 | 581 us | 328 us | 1.77 |
| special.logsumexp 1e5 | 221 us | 124 us | 1.77 |
| linalg.schur 200 | 13.5 ms | 7.6 ms | 1.78 |
| integrate.simpson 1e5 | 82 us | 46 us | 1.78 |
| linalg.svd 200 | 8.3 ms | 4.64 ms | 1.79 |
| stats.iqr 1e5 | 466 us | 260 us | 1.79 |
| sparse.csgraph.dijkstra all 1000 | 83.2 ms | 46.3 ms | 1.80 |
| linalg.null_space 200 | 8.43 ms | 4.64 ms | 1.81 |
| stats.laplace.pdf 1e5 | 506 us | 276 us | 1.83 |
| stats.norm.cdf 1e6 | 14.4 ms | 7.83 ms | 1.84 |
| stats.siegelslopes 1e3 | 6.16 ms | 3.32 ms | 1.86 |
| ndimage.gaussian_filter 128x128 | 149 us | 80.2 us | 1.86 |
| stats.expon.ppf 1e5 | 777 us | 416 us | 1.87 |
| spatial.KDTree build 1e4 | 1.37 ms | 729 us | 1.88 |
| ndimage.correlate1d 512x512 | 594 us | 314 us | 1.89 |
| linalg.lstsq 400x200 | 8.18 ms | 4.32 ms | 1.89 |
| optimize.least_squares exp 1000 | 498 us | 262 us | 1.90 |
| stats.pearsonr 1e5 | 368 us | 193 us | 1.90 |
| sparse.csgraph.johnson 300 | 7.5 ms | 3.92 ms | 1.91 |
| linalg.expm 50 | 383 us | 196 us | 1.95 |
| special.beta(2.5) 1e5 | 2.54 ms | 1.3 ms | 1.96 |
| linalg.solve 50 | 30.6 us | 15.3 us | 2.00 |
| ndimage.sum_labels 256x256 | 195 us | 97.8 us | 2.00 |
| linalg.qr 200 | 2.84 ms | 1.42 ms | 2.00 |
| linalg.hessenberg 200 | 4.66 ms | 2.33 ms | 2.00 |
| signal.convolve2d 512x512 | 7.47 ms | 3.67 ms | 2.03 |
| signal.convolve2d 128x128 | 484 us | 235 us | 2.06 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.77 ms | 1.33 ms | 2.08 |
| special.zeta 1e5 | 1.26 ms | 604 us | 2.09 |
| linalg.solve pos 500 | 6.69 ms | 3.18 ms | 2.10 |
| linalg.svd 500 | 114 ms | 53.6 ms | 2.12 |
| special.zetac 1e5 | 1.24 ms | 577 us | 2.14 |
| stats.logistic.cdf 1e5 | 740 us | 339 us | 2.18 |
| linalg.svdvals 500 | 48.7 ms | 22 ms | 2.22 |
| linalg.sinm 100 | 11.4 ms | 5.03 ms | 2.28 |
| linalg.det 200 | 646 us | 282 us | 2.29 |
| stats.linregress 1e5 | 351 us | 152 us | 2.30 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.18 ms | 1.34 ms | 2.37 |
| special.logsumexp 1e6 | 5.13 ms | 2.16 ms | 2.38 |
| linalg.expm 500 | 426 ms | 179 ms | 2.38 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.39 ms | 576 us | 2.40 |
| stats.rankdata 1e5 | 5.45 ms | 2.26 ms | 2.41 |
| spatial.cdist euclidean 500x400 | 292 us | 120 us | 2.43 |
| ndimage.gaussian_laplace 256x256 | 1.33 ms | 543 us | 2.45 |
| linalg.lu_factor 200 | 683 us | 278 us | 2.46 |
| stats.ks_2samp 1e5 | 21.5 ms | 8.74 ms | 2.46 |
| spatial.KDTree count_neighbors 2000 | 744 us | 301 us | 2.47 |
| stats.binned_statistic 1e5 | 1 ms | 405 us | 2.47 |
| spatial.pdist euclidean 2000x3 | 2.87 ms | 1.13 ms | 2.53 |
| stats.ranksums 1e5 | 12.4 ms | 4.88 ms | 2.54 |
| sparse.cg tridiagonal 2000 | 239 us | 92.5 us | 2.58 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.13 ms | 438 us | 2.58 |
| signal.firwin 1001 | 61.1 us | 23.6 us | 2.59 |
| linalg.qr 500 | 47.8 ms | 18.2 ms | 2.62 |
| special.jv 1e5 | 33 ms | 12.6 ms | 2.63 |
| spatial.pdist 500x3 | 191 us | 72 us | 2.65 |
| spatial.ConvexHull 1e5 | 7.24 ms | 2.7 ms | 2.68 |
| special.jv(2.5) 1e3 | 330 us | 121 us | 2.73 |
| stats.spearmanr 1e5 | 12.9 ms | 4.69 ms | 2.74 |
| stats.shapiro 4000 | 147 us | 53.5 us | 2.75 |
| stats.zscore 1e6 | 1.64 ms | 595 us | 2.76 |
| linalg.expm 200 | 28.7 ms | 10.2 ms | 2.82 |
| ndimage.correlate 256x256 | 441 us | 157 us | 2.82 |
| interpolate.BarycentricInterpolator 200 | 6.08 ms | 2.16 ms | 2.82 |
| interpolate.splev 1e5 | 2.61 ms | 922 us | 2.84 |
| linalg.solve 200 | 808 us | 281 us | 2.87 |
| interpolate.BSpline eval 1e5 | 2.65 ms | 920 us | 2.88 |
| stats.median_abs_deviation 1e5 | 923 us | 316 us | 2.93 |
| ndimage.convolve 256x256 | 459 us | 155 us | 2.96 |
| linalg.inv 500 | 28.3 ms | 9.3 ms | 3.05 |
| linalg.det 500 | 9.24 ms | 2.98 ms | 3.10 |
| stats.mood 1e4 | 1.06 ms | 337 us | 3.14 |
| stats.hmean 1e5 | 167 us | 53.4 us | 3.14 |
| sparse.splu 2d 30x30 | 734 us | 231 us | 3.18 |
| linalg.lu_factor 500 | 9.41 ms | 2.95 ms | 3.19 |
| stats.norm.cdf 1e3 | 25.3 us | 7.88 us | 3.21 |
| sparse.spsolve 2d 30x30 | 733 us | 227 us | 3.23 |
| signal.correlate 1e4x1e2 | 271 us | 83.5 us | 3.24 |
| linalg.inv 200 | 2.13 ms | 650 us | 3.28 |
| signal.convolve 1e4x1e2 | 269 us | 81.7 us | 3.29 |
| signal.welch 1e6 | 24.2 ms | 7.28 ms | 3.33 |
| linalg.solve 500 | 10 ms | 2.98 ms | 3.37 |
| stats.ks_1samp 1e5 | 5.44 ms | 1.59 ms | 3.41 |
| stats.zscore 1e5 | 208 us | 59.7 us | 3.49 |
| spatial.Delaunay 2000 | 2.51 ms | 710 us | 3.54 |
| stats.theilslopes 1e3 | 33.4 ms | 8.82 ms | 3.79 |
| spatial.ConvexHull 1e4 | 751 us | 184 us | 4.08 |
| ndimage.gaussian_filter 512x512 | 3.71 ms | 889 us | 4.17 |
| ndimage.gaussian_filter 1024x1024 | 14.5 ms | 3.38 ms | 4.28 |
| special.roots_hermite 500 | 1.13 ms | 258 us | 4.39 |
| stats.boxcox 1e4 | 5.85 ms | 1.32 ms | 4.42 |
| signal.coherence 1e5 | 24.9 ms | 5.56 ms | 4.47 |
| differentiate.hessian 4 | 7.71 ms | 1.68 ms | 4.59 |
| stats.sem 1e5 | 142 us | 30.3 us | 4.67 |
| spatial.distance_matrix 500x400 | 3.04 ms | 648 us | 4.70 |
| stats.variation 1e5 | 192 us | 40.5 us | 4.75 |
| stats.ttest_rel 1e5 | 276 us | 57.3 us | 4.81 |
| stats.levene 1e4 | 339 us | 64.5 us | 5.25 |
| stats.ttest_ind 1e5 | 449 us | 82.8 us | 5.42 |
| stats.ttest_ind welch 1e5 | 449 us | 81.8 us | 5.49 |
| interpolate.make_smoothing_spline 300 | 1.49 ms | 236 us | 6.30 |
| stats.ttest_1samp 1e5 | 269 us | 41 us | 6.55 |
| signal.csd 1e5 | 12.3 ms | 1.87 ms | 6.58 |
| sparse.spsolve tridiagonal 2000 | 254 us | 38.2 us | 6.64 |
| stats.norm.logpdf 1e5 | 530 us | 79 us | 6.71 |
| stats.f_oneway 1e4 | 202 us | 29.3 us | 6.90 |
| ndimage.binary_dilation 512x512 | 661 us | 95.1 us | 6.95 |
| ndimage.laplace 512x512 | 2.62 ms | 368 us | 7.11 |
| signal.welch 2e4 | 1.31 ms | 183 us | 7.13 |
| spatial.Delaunay 200 | 237 us | 32.9 us | 7.21 |
| ndimage.uniform_filter 1024x1024 | 10.9 ms | 1.47 ms | 7.39 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.4 ms | 1.67 ms | 7.43 |
| stats.shapiro 1e3 | 92.1 us | 12.3 us | 7.46 |
| interpolate.griddata linear 2000 eval 1e4 | 12.4 ms | 1.61 ms | 7.68 |
| ndimage.binary_erosion 512x512 | 733 us | 94.3 us | 7.77 |
| ndimage.prewitt 512x512 | 1.91 ms | 245 us | 7.79 |
| ndimage.uniform_filter 512x512 | 2.74 ms | 336 us | 8.18 |
| optimize.direct rosen 2 | 4.07 ms | 493 us | 8.24 |
| ndimage.sobel 512x512 | 2 ms | 222 us | 9.00 |
| ndimage.binary_opening 512x512 | 1.8 ms | 191 us | 9.42 |
| signal.periodogram 1e5 | 5.36 ms | 558 us | 9.61 |
| integrate.odeint 200 | 2.62 ms | 237 us | 11.04 |
| integrate.fixed_quad 100 | 9.04 us | 789 ns | 11.46 |
| stats.wilcoxon 1e3 | 216 us | 18.8 us | 11.46 |
| differentiate.jacobian 5 | 497 us | 41.8 us | 11.90 |
| signal.firwin 101 | 30.8 us | 2.44 us | 12.64 |
| stats.skew 1e6 | 38.4 ms | 2.3 ms | 16.72 |
| optimize.root hybr 10 | 160 us | 9.01 us | 17.75 |
| integrate.quad oscillatory | 345 us | 15.3 us | 22.57 |
| integrate.quad sin | 283 us | 11.4 us | 24.86 |
| stats.bartlett 1e4 | 227 us | 8.31 us | 27.26 |
| stats.describe 1e5 | 7.89 ms | 279 us | 28.25 |
| optimize.BFGS rosen_der 10 | 1.49 ms | 52.6 us | 28.40 |
| integrate.dblquad exp | 151 us | 5.01 us | 30.12 |
| stats.skew 1e5 | 3.85 ms | 117 us | 32.93 |
| stats.normaltest 1e5 | 7.68 ms | 218 us | 35.20 |
| stats.kurtosis 1e5 | 3.86 ms | 106 us | 36.51 |
| cluster.leaves_list 500 | 61.4 us | 1.65 us | 37.28 |
| integrate.tanhsinh exp | 507 us | 13.6 us | 37.30 |
| stats.jarque_bera 1e5 | 7.63 ms | 131 us | 58.38 |
| optimize.brenth | 5.68 us | 83 ns | 68.45 |
| integrate.solve_ivp Radau vdp | 45.3 ms | 654 us | 69.27 |
| optimize.linprog 100x200 | 5.8 ms | 83.3 us | 69.61 |
| optimize.brentq | 5.97 us | 84 ns | 71.05 |
| optimize.bisect | 26.8 us | 376 ns | 71.30 |
| integrate.solve_ivp DOP853 | 23.9 ms | 294 us | 81.13 |
| optimize.ridder | 8.25 us | 98 ns | 84.18 |
| signal.bessel sos order 8 | 738 us | 8.49 us | 86.92 |
| integrate.solve_ivp RK23 | 53.4 ms | 600 us | 89.10 |
| integrate.solve_ivp RK45 | 25.2 ms | 281 us | 89.53 |
| optimize.BFGS rosen 10 | 5.89 ms | 61.1 us | 96.37 |
| special.struve(1.5) 1e5 | 407 ms | 3.78 ms | 107.85 |
| optimize.Nelder-Mead rosen 5 | 2.44 ms | 20 us | 121.86 |
| integrate.solve_ivp BDF vdp | 34.1 ms | 265 us | 128.65 |
| optimize.fminbound | 32.1 us | 246 ns | 130.52 |
| optimize.linprog 30x50 | 1.08 ms | 7.51 us | 143.61 |
| signal.ellip sos order 8 | 291 us | 1.95 us | 149.58 |
| optimize.minimize_scalar brent | 23.1 us | 153 ns | 150.88 |
| integrate.quad_vec 3 | 223 us | 1.45 us | 153.41 |
| signal.butter bandpass sos order 4 | 257 us | 1.53 us | 167.98 |
| signal.cheby1 sos order 8 | 240 us | 1.2 us | 200.69 |
| optimize.L-BFGS-B rosen 10 | 3.79 ms | 18.8 us | 201.18 |
| signal.cheby2 sos order 8 | 261 us | 1.23 us | 212.31 |
| differentiate.derivative sin 1 | 300 us | 1.39 us | 215.86 |
| signal.butter sos order 8 | 243 us | 1.06 us | 229.38 |
| signal.butter ba order 8 | 73.6 us | 298 ns | 246.85 |
| optimize.CG rosen 10 | 39.4 ms | 93.7 us | 420.53 |
| optimize.Powell rosen 5 | 8 ms | 17.1 us | 467.50 |
| optimize.newton | 27 us | 56 ns | 481.54 |
