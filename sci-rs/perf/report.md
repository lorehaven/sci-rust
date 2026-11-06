447 cases compared. The factor is SciPy's time over sci-rs's: above 1 sci-rs is faster.

Geometric mean of the factor: **1.40**; sci-rs is faster in 245 cases, slower in 202.

| case | SciPy | sci-rs | factor |
| --- | ---: | ---: | ---: |
| cluster.fcluster maxclust 500 | 57.9 us | 1.82 ms | 0.03 |
| integrate.fixed_quad 100 | 8.96 us | 218 us | 0.04 |
| spatial.KDTree query_ball_point 1e3 of 1e4 | 1.14 ms | 18.4 ms | 0.06 |
| sparse.csr tocsc 1e4 | 57.3 us | 799 us | 0.07 |
| stats.kendalltau 2000 | 151 us | 2.02 ms | 0.07 |
| sparse.csr transpose 1e4 | 62.8 us | 803 us | 0.08 |
| sparse.csgraph.connected_components 1e4 | 27.2 us | 341 us | 0.08 |
| spatial.pdist correlation 1000x10 | 821 us | 10.3 ms | 0.08 |
| stats.t.ppf(5) 1e5 | 16.7 ms | 188 ms | 0.09 |
| fft.dctn 512x512 | 740 us | 6.76 ms | 0.11 |
| sparse.csgraph.breadth_first_order 1e4 | 29.5 us | 251 us | 0.12 |
| spatial.KDTree query_pairs 2000 | 400 us | 3.18 ms | 0.13 |
| ndimage.correlate 256x256 | 442 us | 3.45 ms | 0.13 |
| ndimage.convolve 256x256 | 444 us | 3.44 ms | 0.13 |
| fft.fftn 64x64x64 | 796 us | 5.74 ms | 0.14 |
| sparse.diags 1e5 | 416 us | 2.87 ms | 0.14 |
| stats.iqr 1e5 | 451 us | 3.04 ms | 0.15 |
| interpolate.RectBivariateSpline 60x60 grid 120x120 | 198 us | 1.32 ms | 0.15 |
| optimize.lsq_linear 200x100 | 978 us | 6.48 ms | 0.15 |
| fft.dct type1 1e5 | 2.26 ms | 14.8 ms | 0.15 |
| fft.dct type4 1e5 | 451 us | 2.92 ms | 0.15 |
| spatial.KDTree count_neighbors 2000 | 761 us | 4.28 ms | 0.18 |
| ndimage.binary_opening 512x512 | 1.66 ms | 8.75 ms | 0.19 |
| ndimage.label 512x512 | 633 us | 3.32 ms | 0.19 |
| optimize.linear_sum_assignment 500 | 696 us | 3.65 ms | 0.19 |
| ndimage.zoom order1 256x256 x2 | 2.31 ms | 12.1 ms | 0.19 |
| signal.wiener 1e4 | 66.2 us | 341 us | 0.19 |
| cluster.linkage single 1000 | 1.1 ms | 5.57 ms | 0.20 |
| spatial.pdist cosine 1000x10 | 810 us | 4.04 ms | 0.20 |
| signal.savgol_filter 1e5 | 484 us | 2.41 ms | 0.20 |
| sparse.csr matmul 1e4 | 416 us | 2.06 ms | 0.20 |
| fft.dct type3 1e5 | 458 us | 2.22 ms | 0.21 |
| fft.fht 1e4 | 534 us | 2.55 ms | 0.21 |
| fft.idct type2 1e5 | 471 us | 2.21 ms | 0.21 |
| linalg.solve_banded 1e5 | 985 us | 4.35 ms | 0.23 |
| fft.fft2 1024x1024 | 3.06 ms | 12.4 ms | 0.25 |
| ndimage.zoom 128x128 x2 | 2.2 ms | 8.88 ms | 0.25 |
| ndimage.median_filter 256x256 k5 | 1.87 ms | 7.48 ms | 0.25 |
| fft.rfft2 1024x1024 | 2.54 ms | 10.1 ms | 0.25 |
| ndimage.percentile_filter 256x256 | 1.79 ms | 7.07 ms | 0.25 |
| ndimage.rank_filter 256x256 | 1.9 ms | 7.46 ms | 0.25 |
| ndimage.binary_erosion 512x512 | 715 us | 2.8 ms | 0.26 |
| ndimage.binary_dilation 512x512 | 646 us | 2.46 ms | 0.26 |
| signal.medfilt2d 256x256 | 2.9 ms | 10.9 ms | 0.27 |
| interpolate.griddata nearest 2000 eval 1e4 | 3.02 ms | 11.2 ms | 0.27 |
| ndimage.shift 256x256 | 2.66 ms | 9.7 ms | 0.27 |
| interpolate.interp1d linear eval 1e6 | 1.87 ms | 6.79 ms | 0.28 |
| interpolate.CubicSpline construct 1e5 | 1.51 ms | 5.27 ms | 0.29 |
| signal.oaconvolve 1e6x1e3 | 9.05 ms | 31.5 ms | 0.29 |
| optimize.isotonic_regression 1e5 | 169 us | 581 us | 0.29 |
| stats.median_abs_deviation 1e5 | 887 us | 3.05 ms | 0.29 |
| fft.fft2 512x512 | 657 us | 2.22 ms | 0.30 |
| special.betainc(2,3) 1e6 | 18.1 ms | 61.3 ms | 0.30 |
| fft.fft2 256x256 | 160 us | 540 us | 0.30 |
| linalg.solve_triangular 500 | 73.1 us | 245 us | 0.30 |
| signal.sosfilt 1e5 | 433 us | 1.45 ms | 0.30 |
| fft.rfft2 256x256 | 131 us | 437 us | 0.30 |
| ndimage.map_coordinates 128x128 2e4 | 869 us | 2.84 ms | 0.31 |
| signal.medfilt 1e5 | 733 us | 2.39 ms | 0.31 |
| sparse.eigsh 2d 30x30 | 5.02 ms | 16.2 ms | 0.31 |
| ndimage.sum_labels 256x256 | 196 us | 630 us | 0.31 |
| special.betainc(2,3) 1e3 | 19 us | 60.6 us | 0.31 |
| special.betainc 1e5 | 1.86 ms | 5.9 ms | 0.32 |
| signal.remez 101 | 152 us | 464 us | 0.33 |
| interpolate.make_interp_spline 1000 | 67.1 us | 201 us | 0.33 |
| interpolate.splrep 1000 | 67.1 us | 201 us | 0.33 |
| ndimage.affine_transform 256x256 | 3.2 ms | 9.54 ms | 0.33 |
| ndimage.rotate 128x128 | 886 us | 2.59 ms | 0.34 |
| spatial.Delaunay 2000 | 2.5 ms | 7.24 ms | 0.35 |
| fft.dct type2 1e6 | 6.12 ms | 17.7 ms | 0.35 |
| signal.sosfiltfilt 1e5 | 1.03 ms | 2.97 ms | 0.35 |
| fft.rfft2 512x512 | 572 us | 1.64 ms | 0.35 |
| fftpack.dct 1e5 | 456 us | 1.3 ms | 0.35 |
| fftpack.dst 1e5 | 471 us | 1.32 ms | 0.36 |
| fft.dct 1e5 | 457 us | 1.27 ms | 0.36 |
| spatial.cdist cityblock 1000x800 | 1.22 ms | 3.34 ms | 0.36 |
| stats.beta.cdf(2,3) 1e5 | 2.23 ms | 6.1 ms | 0.37 |
| fft.dst type2 1e5 | 470 us | 1.29 ms | 0.37 |
| sparse.reverse_cuthill_mckee 1e4 | 157 us | 426 us | 0.37 |
| signal.freqz 8192 | 149 us | 392 us | 0.38 |
| special.softmax 1e6 | 905 us | 2.35 ms | 0.38 |
| stats.f.cdf(4,6) 1e5 | 2.29 ms | 5.72 ms | 0.40 |
| spatial.pdist cityblock 1000x10 | 773 us | 1.92 ms | 0.40 |
| fft.dct type2 1e3 | 4.84 us | 12 us | 0.40 |
| stats.trim_mean 1e5 | 617 us | 1.52 ms | 0.41 |
| spatial.Voronoi 1000 | 2.34 ms | 5.61 ms | 0.42 |
| linalg.solve_banded 1e3 | 18.3 us | 42.8 us | 0.43 |
| spatial.pdist sqeuclidean 1000x10 | 778 us | 1.79 ms | 0.43 |
| stats.gaussian_kde 500x2 | 1.22 ms | 2.81 ms | 0.44 |
| stats.siegelslopes 1e3 | 5.99 ms | 13.7 ms | 0.44 |
| spatial.cdist euclidean 500x400 | 288 us | 647 us | 0.44 |
| sparse.svds 2d 30x30 | 7.7 ms | 17.3 ms | 0.45 |
| signal.decimate 1e5 | 1.31 ms | 2.95 ms | 0.45 |
| signal.sosfreqz 8192 | 600 us | 1.35 ms | 0.45 |
| interpolate.UnivariateSpline 500 | 1.33 ms | 2.91 ms | 0.46 |
| stats.gaussian_kde 1000 | 4.53 ms | 9.62 ms | 0.47 |
| optimize.curve_fit exp 1000 | 172 us | 352 us | 0.49 |
| fft.fft 1e6 | 5.66 ms | 11.4 ms | 0.50 |
| cluster.linkage ward 1000 | 3.53 ms | 7.01 ms | 0.50 |
| fftpack.shift 1e5 | 836 us | 1.66 ms | 0.51 |
| ndimage.median_filter 128x128 k3 | 219 us | 429 us | 0.51 |
| cluster.linkage average 1000 | 3.2 ms | 6.25 ms | 0.51 |
| cluster.linkage complete 1000 | 3.24 ms | 6.25 ms | 0.52 |
| optimize.linear_sum_assignment 100 | 35.1 us | 67 us | 0.52 |
| fftpack.irfft 1e5 | 422 us | 800 us | 0.53 |
| ndimage.median_filter 512x512 k3 | 3.55 ms | 6.73 ms | 0.53 |
| ndimage.binary_fill_holes 256x256 | 529 us | 996 us | 0.53 |
| signal.spectrogram 1e5 | 530 us | 992 us | 0.53 |
| interpolate.CubicSpline eval 1e6 | 4.22 ms | 7.79 ms | 0.54 |
| special.erfcx 1e5 | 208 us | 383 us | 0.54 |
| stats.weibull_min.cdf(1.5) 1e5 | 843 us | 1.52 ms | 0.55 |
| fft.fft 10007 | 292 us | 525 us | 0.56 |
| spatial.pdist euclidean 2000x3 | 2.83 ms | 5.07 ms | 0.56 |
| interpolate.RegularGridInterpolator linear 50^3 eval 1e5 | 5.38 ms | 9.62 ms | 0.56 |
| fft.irfft 1e5 | 445 us | 789 us | 0.56 |
| sparse.csgraph.floyd_warshall 300 | 8.11 ms | 14.1 ms | 0.58 |
| special.betaincinv(2,3) 1e5 | 35.2 ms | 60.6 ms | 0.58 |
| stats.beta.ppf(2,3) 1e5 | 36.1 ms | 61.1 ms | 0.59 |
| spatial.pdist 500x3 | 187 us | 315 us | 0.59 |
| cluster.linkage ward 300 | 392 us | 659 us | 0.59 |
| spatial.squareform 1000 | 256 us | 429 us | 0.60 |
| fftpack.cs_diff 1e5 | 830 us | 1.39 ms | 0.60 |
| interpolate.RegularGridInterpolator nearest 50^3 eval 1e5 | 2.65 ms | 4.44 ms | 0.60 |
| cluster.cophenet 500 | 168 us | 279 us | 0.60 |
| special.roots_laguerre 500 | 3.32 ms | 5.44 ms | 0.61 |
| ndimage.gaussian_filter1d 512x512 | 1.07 ms | 1.75 ms | 0.61 |
| special.stdtr(5) 1e5 | 7.24 ms | 11.8 ms | 0.61 |
| fftpack.diff 1e5 | 824 us | 1.34 ms | 0.61 |
| special.roots_legendre 1000 | 13.6 ms | 22.1 ms | 0.62 |
| signal.find_peaks 1e5 | 161 us | 258 us | 0.62 |
| special.voigt_profile(1,0.5) 1e5 | 5.84 ms | 9.22 ms | 0.63 |
| interpolate.CubicSpline 2000 eval 1e5 | 529 us | 816 us | 0.65 |
| fftpack.tilbert 1e5 | 843 us | 1.28 ms | 0.66 |
| differentiate.derivative sin 1e3 | 1.07 ms | 1.62 ms | 0.66 |
| ndimage.spline_filter 256x256 | 694 us | 1.03 ms | 0.68 |
| fftpack.hilbert 1e5 | 826 us | 1.22 ms | 0.68 |
| special.log_softmax 1e5 | 92.7 us | 135 us | 0.69 |
| special.softmax 1e5 | 98.4 us | 142 us | 0.69 |
| cluster.linkage centroid 1000 | 4.39 ms | 6.34 ms | 0.69 |
| fftpack.fft 1e5 | 447 us | 642 us | 0.70 |
| signal.upfirdn 1e4 | 51.4 us | 73.6 us | 0.70 |
| stats.t.cdf(5) 1e5 | 9.59 ms | 13.7 ms | 0.70 |
| special.dawsn 1e5 | 271 us | 385 us | 0.70 |
| fft.fft 1e5 | 449 us | 638 us | 0.70 |
| special.erfinv 1e5 | 590 us | 837 us | 0.70 |
| cluster.vq 1e5 | 1.99 ms | 2.81 ms | 0.71 |
| ndimage.morphological_gradient 256x256 | 897 us | 1.27 ms | 0.71 |
| spatial.KDTree build 1e4 | 1.35 ms | 1.91 ms | 0.71 |
| integrate.simpson 1e6 | 421 us | 579 us | 0.73 |
| integrate.trapezoid 1e6 | 549 us | 739 us | 0.74 |
| ndimage.white_tophat 256x256 | 925 us | 1.24 ms | 0.75 |
| optimize.nnls 200x100 | 14.1 us | 18.8 us | 0.75 |
| special.roots_laguerre 100 | 159 us | 212 us | 0.75 |
| ndimage.grey_opening 256x256 | 926 us | 1.23 ms | 0.75 |
| signal.lfilter 1e5 | 374 us | 494 us | 0.76 |
| signal.lfilter 1e6 | 3.69 ms | 4.87 ms | 0.76 |
| signal.filtfilt 1e5 | 797 us | 1.03 ms | 0.77 |
| stats.gmean 1e5 | 146 us | 189 us | 0.77 |
| ndimage.grey_erosion 256x256 | 461 us | 595 us | 0.78 |
| ndimage.correlate1d 512x512 | 593 us | 764 us | 0.78 |
| signal.fftconvolve 1e5x1e3 | 1.48 ms | 1.89 ms | 0.78 |
| ndimage.minimum_filter 512x512 | 2.27 ms | 2.89 ms | 0.79 |
| special.roots_legendre 100 | 173 us | 219 us | 0.79 |
| ndimage.maximum_filter 512x512 | 2.14 ms | 2.72 ms | 0.79 |
| spatial.pdist chebyshev 1000x10 | 1.47 ms | 1.84 ms | 0.80 |
| stats.lognorm.cdf(0.5) 1e5 | 1.23 ms | 1.53 ms | 0.80 |
| special.expit 1e5 | 319 us | 388 us | 0.82 |
| fftpack.rfft 1e6 | 4.86 ms | 5.89 ms | 0.82 |
| sparse.csr matvec 1e4 | 16.9 us | 20.3 us | 0.83 |
| linalg.norm 500 | 120 us | 144 us | 0.84 |
| special.logit 1e5 | 346 us | 415 us | 0.84 |
| special.roots_jacobi 200 | 842 us | 1 ms | 0.84 |
| signal.resample_poly 1e4 | 127 us | 152 us | 0.84 |
| linalg.sqrtm 100 | 2.02 ms | 2.4 ms | 0.84 |
| spatial.pdist minkowski3 1000x10 | 34.8 ms | 41.2 ms | 0.84 |
| fftpack.rfft 1e5 | 405 us | 475 us | 0.85 |
| stats.levene 1e4 | 326 us | 382 us | 0.85 |
| integrate.cumulative_trapezoid 1e6 | 2.99 ms | 3.49 ms | 0.86 |
| special.yv(1.5) 1e5 | 9.68 ms | 11.3 ms | 0.86 |
| special.airy 1e5 | 16.8 ms | 19.5 ms | 0.87 |
| signal.resample 1e5 | 699 us | 803 us | 0.87 |
| special.kv(2.5) 1e5 | 6.99 ms | 8.03 ms | 0.87 |
| spatial.procrustes 1000x3 | 58.3 us | 66.5 us | 0.88 |
| cluster.kmeans 1e4 | 2.42 ms | 2.71 ms | 0.89 |
| cluster.kmeans2 1e4 | 1.32 ms | 1.48 ms | 0.89 |
| ndimage.gaussian_filter 128x128 | 149 us | 165 us | 0.90 |
| signal.hilbert 1e5 | 1.26 ms | 1.4 ms | 0.90 |
| fft.fft 1e3 | 4.39 us | 4.63 us | 0.95 |
| integrate.trapezoid 1e5 | 61.4 us | 64.4 us | 0.95 |
| stats.ecdf 1e5 | 1.49 ms | 1.55 ms | 0.96 |
| special.ndtri 1e5 | 617 us | 642 us | 0.96 |
| special.iv(2.5) 1e5 | 7.82 ms | 8.08 ms | 0.97 |
| special.erf 1e6 | 7.38 ms | 7.62 ms | 0.97 |
| special.erfcinv 1e5 | 792 us | 815 us | 0.97 |
| linalg.pinv 200 | 10.4 ms | 10.7 ms | 0.98 |
| special.erf 1e5 | 740 us | 756 us | 0.98 |
| ndimage.gaussian_filter 512x512 | 3.48 ms | 3.55 ms | 0.98 |
| special.expn(2) 1e5 | 11.3 ms | 11.5 ms | 0.99 |
| special.ndtr 1e5 | 765 us | 774 us | 0.99 |
| sparse.gmres 2d 100x100 | 106 ms | 107 ms | 0.99 |
| special.k0 1e5 | 2.13 ms | 2.14 ms | 1.00 |
| special.k1 1e5 | 2.16 ms | 2.16 ms | 1.00 |
| special.erfi 1e5 | 589 us | 587 us | 1.00 |
| ndimage.gaussian_laplace 256x256 | 1.3 ms | 1.27 ms | 1.02 |
| special.i1 1e5 | 2.25 ms | 2.2 ms | 1.03 |
| special.gammainc(2.5) 1e5 | 5.69 ms | 5.53 ms | 1.03 |
| special.erfc 1e5 | 697 us | 675 us | 1.03 |
| special.gammainc(2.5) 1e6 | 57.2 ms | 55.3 ms | 1.03 |
| linalg.svd 50 | 257 us | 248 us | 1.03 |
| special.gammaincc(2.5) 1e5 | 5.57 ms | 5.38 ms | 1.04 |
| ndimage.gaussian_gradient_magnitude 256x256 | 1.35 ms | 1.3 ms | 1.04 |
| special.i0e 1e5 | 1.99 ms | 1.91 ms | 1.04 |
| fft.rfft 1e5 | 433 us | 415 us | 1.04 |
| fft.rfft 1e6 | 5.23 ms | 4.98 ms | 1.05 |
| special.erf 1e3 | 8.02 us | 7.58 us | 1.06 |
| special.roots_hermite 100 | 136 us | 128 us | 1.06 |
| signal.detrend 1e5 | 1.11 ms | 1.04 ms | 1.06 |
| integrate.cumulative_trapezoid 1e5 | 283 us | 265 us | 1.07 |
| special.hyp2f1(1.5,2.5,3.5) 1e5 | 12.8 ms | 11.9 ms | 1.08 |
| ndimage.gaussian_filter 1024x1024 | 14.7 ms | 13.6 ms | 1.08 |
| stats.gamma.cdf(2.5) 1e5 | 6.06 ms | 5.63 ms | 1.08 |
| linalg.solve_sylvester 100 | 4.47 ms | 4.14 ms | 1.08 |
| linalg.polar 200 | 11.5 ms | 10.6 ms | 1.09 |
| special.polygamma(2) 1e5 | 11.3 ms | 10.3 ms | 1.10 |
| stats.gamma.ppf(2.5) 1e5 | 26.9 ms | 24.4 ms | 1.10 |
| special.gammaincinv(2.5) 1e5 | 26.6 ms | 24.2 ms | 1.10 |
| sparse.bicgstab 2d 100x100 | 10.9 ms | 9.84 ms | 1.10 |
| special.i0 1e5 | 2.37 ms | 2.14 ms | 1.11 |
| sparse.minres 2d 100x100 | 7.14 ms | 6.42 ms | 1.11 |
| fft.ifft 1e5 | 773 us | 696 us | 1.11 |
| sparse.csgraph.minimum_spanning_tree 1e4 | 458 us | 412 us | 1.11 |
| stats.chi2.cdf(4) 1e5 | 3.15 ms | 2.81 ms | 1.12 |
| interpolate.pchip construct 1e5 | 893 us | 793 us | 1.13 |
| interpolate.RBFInterpolator 500 eval 1e4 | 33.3 ms | 29.5 ms | 1.13 |
| special.j1 1e5 | 880 us | 777 us | 1.13 |
| stats.chi2.ppf(4) 1e5 | 20.8 ms | 18.3 ms | 1.14 |
| special.ellipe 1e5 | 669 us | 588 us | 1.14 |
| special.spence 1e5 | 995 us | 871 us | 1.14 |
| linalg.eigh 200 | 9.09 ms | 7.91 ms | 1.15 |
| special.sici 1e5 | 1.18 ms | 1.02 ms | 1.15 |
| linalg.solve_continuous_lyapunov 100 | 2.94 ms | 2.54 ms | 1.15 |
| special.j0 1e5 | 897 us | 771 us | 1.16 |
| special.loggamma 1e5 | 701 us | 602 us | 1.16 |
| special.gammaln 1e5 | 681 us | 581 us | 1.17 |
| special.gammaln 1e6 | 6.8 ms | 5.77 ms | 1.18 |
| signal.lfilter 1e3 | 5.87 us | 4.96 us | 1.18 |
| linalg.sqrtm 200 | 17 ms | 14.3 ms | 1.19 |
| interpolate.akima construct 1e5 | 1.02 ms | 854 us | 1.20 |
| special.log_ndtr 1e5 | 1.24 ms | 1.03 ms | 1.20 |
| sparse.cg 2d 100x100 | 7.52 ms | 6.24 ms | 1.20 |
| special.y1 1e5 | 1.15 ms | 954 us | 1.21 |
| special.gamma 1e5 | 495 us | 408 us | 1.21 |
| linalg.eigvalsh 200 | 1.5 ms | 1.23 ms | 1.22 |
| linalg.eig 50 | 239 us | 196 us | 1.22 |
| sparse.coo tocsr 8e4 | 281 us | 227 us | 1.24 |
| linalg.cholesky 200 | 338 us | 273 us | 1.24 |
| stats.t.pdf(5) 1e5 | 2.48 ms | 1.99 ms | 1.25 |
| linalg.norm 200 | 20.1 us | 15.9 us | 1.27 |
| spatial.KDTree query 300 of 3000 | 288 us | 226 us | 1.28 |
| special.y0 1e5 | 1.18 ms | 917 us | 1.28 |
| special.gammaln 1e3 | 7.52 us | 5.84 us | 1.29 |
| fft.rfft 1e3 | 4.32 us | 3.33 us | 1.30 |
| stats.yeojohnson 1e4 | 2.34 ms | 1.79 ms | 1.30 |
| linalg.inv 50 | 41 us | 31.2 us | 1.32 |
| interpolate.RBFInterpolator 2000 eval 1e4 | 415 ms | 313 ms | 1.33 |
| special.gamma 1e3 | 5.62 us | 4.15 us | 1.36 |
| linalg.eigvals 200 | 7.29 ms | 5.36 ms | 1.36 |
| linalg.eigh 500 | 88.6 ms | 64.5 ms | 1.37 |
| linalg.eigvalsh 500 | 18.6 ms | 13.5 ms | 1.38 |
| linalg.solve_toeplitz 5000 | 22.4 ms | 16.2 ms | 1.38 |
| linalg.solve_toeplitz 1000 | 899 us | 648 us | 1.39 |
| special.psi 1e5 | 678 us | 489 us | 1.39 |
| spatial.KDTree query 1e4 of 1e4 | 8.22 ms | 5.87 ms | 1.40 |
| linalg.cholesky 500 | 4.63 ms | 3.26 ms | 1.42 |
| linalg.solve_discrete_lyapunov 100 | 4.48 ms | 3.15 ms | 1.42 |
| cluster.whiten 1e5 | 2.25 ms | 1.58 ms | 1.43 |
| stats.wasserstein_distance 1e5 | 17.7 ms | 12.4 ms | 1.43 |
| stats.norm.ppf 1e5 | 1.06 ms | 735 us | 1.44 |
| special.jn_zeros 200 | 1.64 ms | 1.14 ms | 1.44 |
| stats.energy_distance 1e5 | 17.8 ms | 12.4 ms | 1.44 |
| signal.fftconvolve 1e3x1e2 | 26.5 us | 18.2 us | 1.46 |
| stats.norm.sf 1e5 | 1.11 ms | 765 us | 1.46 |
| sparse.kron 100 | 211 us | 144 us | 1.47 |
| interpolate.LinearNDInterpolator 2000 eval 1e4 | 12.2 ms | 8.18 ms | 1.49 |
| interpolate.griddata linear 2000 eval 1e4 | 12.1 ms | 8.09 ms | 1.50 |
| stats.gamma.pdf(2.5) 1e5 | 1.7 ms | 1.13 ms | 1.51 |
| linalg.svdvals 200 | 3.69 ms | 2.43 ms | 1.52 |
| stats.norm.cdf 1e5 | 1.11 ms | 720 us | 1.54 |
| special.hyp1f1(1.5,2.5) 1e5 | 5.97 ms | 3.88 ms | 1.54 |
| stats.kruskal 1e4 | 1.62 ms | 1.05 ms | 1.54 |
| special.exp1 1e5 | 16.6 ms | 10.7 ms | 1.55 |
| ndimage.distance_transform_edt 128x128 | 296 us | 191 us | 1.55 |
| special.fresnel 1e5 | 2.54 ms | 1.64 ms | 1.55 |
| stats.sigmaclip 1e5 | 120 us | 76.4 us | 1.58 |
| stats.tukey_hsd 1e3 | 25.3 ms | 16 ms | 1.58 |
| linalg.logm 100 | 10.5 ms | 6.64 ms | 1.58 |
| linalg.eig 200 | 15.4 ms | 9.68 ms | 1.59 |
| stats.mannwhitneyu 1e5 | 12.5 ms | 7.7 ms | 1.62 |
| sparse.spsolve 2d 60x60 | 3.42 ms | 2.1 ms | 1.63 |
| special.expi 1e5 | 8.33 ms | 4.96 ms | 1.68 |
| stats.norm.pdf 1e5 | 527 us | 310 us | 1.70 |
| special.logsumexp 1e5 | 211 us | 124 us | 1.71 |
| linalg.schur 200 | 13 ms | 7.58 ms | 1.71 |
| linalg.solve pos 200 | 455 us | 263 us | 1.73 |
| cluster.optimal_leaf_ordering 200 | 5.69 ms | 3.29 ms | 1.73 |
| integrate.simpson 1e5 | 79.7 us | 46 us | 1.73 |
| special.ellipk 1e5 | 808 us | 465 us | 1.74 |
| linalg.null_space 200 | 8.13 ms | 4.67 ms | 1.74 |
| integrate.romb 65537 | 65.4 us | 37.5 us | 1.74 |
| linalg.svd 200 | 8.21 ms | 4.65 ms | 1.77 |
| signal.convolve2d 128x128 | 477 us | 269 us | 1.77 |
| signal.convolve2d 512x512 | 7.36 ms | 4.13 ms | 1.78 |
| optimize.root hybr 50 | 584 us | 326 us | 1.79 |
| sparse.csgraph.dijkstra all 1000 | 81.5 ms | 45.3 ms | 1.80 |
| stats.laplace.pdf 1e5 | 498 us | 274 us | 1.82 |
| linalg.lstsq 400x200 | 7.86 ms | 4.31 ms | 1.82 |
| stats.norm.cdf 1e6 | 14 ms | 7.66 ms | 1.82 |
| stats.expon.ppf 1e5 | 766 us | 417 us | 1.84 |
| stats.pearsonr 1e5 | 360 us | 194 us | 1.86 |
| optimize.least_squares exp 1000 | 492 us | 260 us | 1.89 |
| linalg.qr 200 | 2.71 ms | 1.42 ms | 1.91 |
| special.beta(2.5) 1e5 | 2.47 ms | 1.28 ms | 1.93 |
| linalg.hessenberg 200 | 4.55 ms | 2.35 ms | 1.94 |
| sparse.csgraph.johnson 300 | 7.47 ms | 3.82 ms | 1.95 |
| linalg.expm 50 | 372 us | 190 us | 1.95 |
| linalg.solve 50 | 30.2 us | 15.4 us | 1.97 |
| stats.theilslopes 1e3 | 32.3 ms | 16.3 ms | 1.98 |
| special.logsumexp 1e6 | 4.81 ms | 2.41 ms | 2.00 |
| linalg.solve pos 500 | 6.65 ms | 3.22 ms | 2.06 |
| special.zeta 1e5 | 1.24 ms | 600 us | 2.07 |
| linalg.svdvals 500 | 47.7 ms | 22.9 ms | 2.08 |
| linalg.svd 500 | 110 ms | 52.7 ms | 2.08 |
| signal.firwin 1001 | 60.3 us | 28.8 us | 2.09 |
| interpolate.interp1d cubic 1000 eval 1e5 | 2.75 ms | 1.31 ms | 2.10 |
| special.zetac 1e5 | 1.22 ms | 574 us | 2.12 |
| linalg.sinm 100 | 11.2 ms | 5.16 ms | 2.17 |
| stats.logistic.cdf 1e5 | 734 us | 338 us | 2.17 |
| linalg.det 200 | 639 us | 293 us | 2.18 |
| stats.linregress 1e5 | 341 us | 153 us | 2.23 |
| linalg.lu_factor 200 | 678 us | 290 us | 2.34 |
| ndimage.prewitt 512x512 | 1.91 ms | 807 us | 2.37 |
| stats.ks_2samp 1e5 | 20.8 ms | 8.71 ms | 2.39 |
| stats.rankdata 1e5 | 5.32 ms | 2.23 ms | 2.39 |
| ndimage.uniform_filter 512x512 | 2.59 ms | 1.08 ms | 2.40 |
| stats.binned_statistic 1e5 | 977 us | 404 us | 2.42 |
| stats.ranksums 1e5 | 12.1 ms | 4.99 ms | 2.42 |
| ndimage.sobel 512x512 | 2.01 ms | 826 us | 2.43 |
| linalg.expm 500 | 421 ms | 172 ms | 2.45 |
| linalg.qr 500 | 45.5 ms | 18.6 ms | 2.45 |
| spatial.ConvexHull 1e5 | 7.05 ms | 2.88 ms | 2.45 |
| ndimage.uniform_filter 1024x1024 | 11 ms | 4.48 ms | 2.45 |
| sparse.cg tridiagonal 2000 | 236 us | 91 us | 2.60 |
| stats.spearmanr 1e5 | 12.3 ms | 4.64 ms | 2.65 |
| special.jv 1e5 | 32.2 ms | 12.2 ms | 2.65 |
| spatial.Delaunay 200 | 236 us | 87.9 us | 2.68 |
| linalg.solve 200 | 784 us | 290 us | 2.70 |
| special.jv(2.5) 1e3 | 325 us | 120 us | 2.71 |
| sparse.spsolve tridiagonal 2000 | 247 us | 90.5 us | 2.73 |
| stats.zscore 1e6 | 1.62 ms | 593 us | 2.74 |
| linalg.expm 200 | 27.6 ms | 10.1 ms | 2.74 |
| ndimage.laplace 512x512 | 2.66 ms | 963 us | 2.76 |
| interpolate.BarycentricInterpolator 200 | 5.94 ms | 2.13 ms | 2.79 |
| stats.shapiro 4000 | 147 us | 52.4 us | 2.80 |
| interpolate.splev 1e5 | 2.6 ms | 927 us | 2.80 |
| interpolate.BSpline eval 1e5 | 2.63 ms | 924 us | 2.85 |
| stats.mood 1e4 | 1.04 ms | 341 us | 3.06 |
| linalg.inv 200 | 2.05 ms | 666 us | 3.08 |
| stats.hmean 1e5 | 163 us | 52.4 us | 3.10 |
| signal.convolve 1e4x1e2 | 261 us | 82.4 us | 3.17 |
| stats.norm.cdf 1e3 | 24.5 us | 7.69 us | 3.19 |
| sparse.spsolve 2d 30x30 | 713 us | 222 us | 3.20 |
| linalg.solve 500 | 9.81 ms | 3.04 ms | 3.22 |
| sparse.splu 2d 30x30 | 721 us | 223 us | 3.24 |
| signal.welch 1e6 | 23.6 ms | 7.26 ms | 3.25 |
| linalg.inv 500 | 27.7 ms | 8.36 ms | 3.31 |
| stats.ks_1samp 1e5 | 5.3 ms | 1.59 ms | 3.33 |
| stats.zscore 1e5 | 202 us | 59.2 us | 3.42 |
| linalg.det 500 | 10.3 ms | 3.01 ms | 3.44 |
| linalg.lu_factor 500 | 10.3 ms | 2.99 ms | 3.45 |
| signal.correlate 1e4x1e2 | 262 us | 73.1 us | 3.59 |
| spatial.ConvexHull 1e4 | 736 us | 186 us | 3.96 |
| signal.coherence 1e5 | 23.8 ms | 5.59 ms | 4.25 |
| differentiate.hessian 4 | 7.47 ms | 1.73 ms | 4.31 |
| special.roots_hermite 500 | 1.1 ms | 252 us | 4.35 |
| stats.boxcox 1e4 | 5.81 ms | 1.33 ms | 4.38 |
| stats.sem 1e5 | 139 us | 30.6 us | 4.55 |
| stats.ttest_rel 1e5 | 265 us | 57.6 us | 4.60 |
| stats.variation 1e5 | 189 us | 40.8 us | 4.63 |
| spatial.distance_matrix 500x400 | 3.04 ms | 646 us | 4.71 |
| stats.ttest_ind welch 1e5 | 433 us | 82.5 us | 5.25 |
| stats.ttest_ind 1e5 | 439 us | 82.6 us | 5.32 |
| interpolate.make_smoothing_spline 300 | 1.46 ms | 235 us | 6.20 |
| signal.csd 1e5 | 11.8 ms | 1.89 ms | 6.26 |
| stats.ttest_1samp 1e5 | 266 us | 40.8 us | 6.53 |
| stats.f_oneway 1e4 | 195 us | 29.5 us | 6.62 |
| stats.norm.logpdf 1e5 | 522 us | 77.2 us | 6.77 |
| signal.welch 2e4 | 1.24 ms | 183 us | 6.78 |
| stats.shapiro 1e3 | 90.3 us | 12.1 us | 7.48 |
| optimize.direct rosen 2 | 3.91 ms | 470 us | 8.33 |
| signal.periodogram 1e5 | 5.04 ms | 552 us | 9.14 |
| stats.wilcoxon 1e3 | 206 us | 20.9 us | 9.85 |
| differentiate.jacobian 5 | 494 us | 44.8 us | 11.03 |
| integrate.odeint 200 | 2.57 ms | 228 us | 11.28 |
| stats.skew 1e6 | 36.1 ms | 3.04 ms | 11.91 |
| signal.firwin 101 | 30.5 us | 2.38 us | 12.80 |
| optimize.root hybr 10 | 161 us | 9.33 us | 17.23 |
| integrate.quad sin | 243 us | 11.3 us | 21.57 |
| integrate.quad oscillatory | 348 us | 15.3 us | 22.69 |
| stats.bartlett 1e4 | 221 us | 8.42 us | 26.20 |
| stats.describe 1e5 | 7.49 ms | 281 us | 26.70 |
| optimize.BFGS rosen_der 10 | 1.5 ms | 54 us | 27.85 |
| integrate.dblquad exp | 138 us | 4.93 us | 28.02 |
| stats.skew 1e5 | 3.67 ms | 119 us | 30.81 |
| stats.normaltest 1e5 | 7.28 ms | 224 us | 32.52 |
| stats.kurtosis 1e5 | 3.67 ms | 107 us | 34.12 |
| integrate.tanhsinh exp | 509 us | 13.5 us | 37.61 |
| cluster.leaves_list 500 | 61.5 us | 1.62 us | 37.87 |
| stats.jarque_bera 1e5 | 7.4 ms | 129 us | 57.20 |
| optimize.linprog 100x200 | 5.78 ms | 91.2 us | 63.34 |
| integrate.solve_ivp Radau vdp | 44.4 ms | 655 us | 67.76 |
| optimize.brenth | 5.65 us | 83 ns | 68.11 |
| optimize.brentq | 5.8 us | 84 ns | 69.05 |
| optimize.bisect | 26.9 us | 377 ns | 71.28 |
| integrate.solve_ivp DOP853 | 23.2 ms | 300 us | 77.26 |
| signal.bessel sos order 8 | 721 us | 8.59 us | 83.92 |
| optimize.ridder | 8.18 us | 97 ns | 84.37 |
| integrate.solve_ivp RK45 | 24.1 ms | 279 us | 86.30 |
| integrate.solve_ivp RK23 | 53 ms | 593 us | 89.37 |
| optimize.BFGS rosen 10 | 5.7 ms | 61.6 us | 92.55 |
| special.struve(1.5) 1e5 | 396 ms | 3.78 ms | 104.76 |
| optimize.Nelder-Mead rosen 5 | 2.37 ms | 19.9 us | 119.25 |
| integrate.solve_ivp BDF vdp | 33.4 ms | 274 us | 121.89 |
| optimize.fminbound | 31.8 us | 244 ns | 130.27 |
| optimize.linprog 30x50 | 1.08 ms | 7.99 us | 135.67 |
| optimize.minimize_scalar brent | 23.2 us | 153 ns | 151.46 |
| signal.ellip sos order 8 | 285 us | 1.85 us | 153.86 |
| signal.butter bandpass sos order 4 | 250 us | 1.6 us | 155.99 |
| integrate.quad_vec 3 | 228 us | 1.41 us | 161.56 |
| signal.cheby1 sos order 8 | 234 us | 1.2 us | 195.64 |
| differentiate.derivative sin 1 | 292 us | 1.44 us | 203.39 |
| optimize.L-BFGS-B rosen 10 | 3.75 ms | 18.4 us | 204.03 |
| signal.cheby2 sos order 8 | 257 us | 1.18 us | 217.30 |
| signal.butter sos order 8 | 233 us | 1.05 us | 220.98 |
| signal.butter ba order 8 | 70.5 us | 299 ns | 235.91 |
| optimize.CG rosen 10 | 38.9 ms | 96.1 us | 404.44 |
| optimize.Powell rosen 5 | 7.94 ms | 17.9 us | 443.73 |
| optimize.newton | 26.5 us | 55 ns | 481.24 |
