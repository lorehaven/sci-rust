# sci-rs

SciPy in Rust, on [num-rs](../num-rs) (NumPy) and [lapack-rs](../lapack-rs) (LAPACK). The layout is SciPy's:
`scipy.constants.c` is `sci_rs::constants::c`, `scipy.linalg.toeplitz` is `sci_rs::linalg::toeplitz`, so a SciPy name is found under
the same name (the [scipy-tracker](../external/scipy-tracker) reads it that way and says what is still missing).

```rust
use sci_rs::constants;

assert_eq!(constants::c, 299_792_458.0);
assert_eq!(constants::value("Boltzmann constant").unwrap(), 1.380649e-23);
```

## What is there

| module | routines |
|---|---|
| `constants` | every constant of `scipy.constants` (the same doubles, derived with SciPy's arithmetic), `physical_constants` with all 445 entries of CODATA 2002 to 2022, `value`, `unit`, `precision`, `find`, `convert_temperature`, `lambda2nu`, `nu2lambda` |
| `special` | the gamma family (`gammaln`, `gamma`, `loggamma`, `psi`, `zeta`, `polygamma`, `beta`, `poch`, `multigammaln`), the error functions (`erf`, `erfc`, `erfcx`, `erfi`, `dawsn`, `erfinv`, `ndtr`, `ndtri`, `fresnel`), incomplete gamma and beta functions and their inverses, the elliptic integrals (`ellipk`, `ellipe`, `ellipj`, Carlson's `elliprc` to `elliprj`), the Bessel family (`jv`, `yv`, `iv`, `kv`, the integer orders, the scaled, derivative and spherical forms, `airy`), the exponential integrals (`exp1`, `expi`, `expn`, `sici`, `shichi`, `spence`, `lambertw`), the distribution functions of `scipy.special` (`bdtr`, `pdtr`, `chdtr`, `fdtr`, `stdtr`, `nbdtr`, `kolmogorov`), the elementary extras (`expit`, `logit`, `xlogy`, `entr`, `huber`, `boxcox`, `sindg`, `comb`, `perm`, `factorial`), the orthogonal polynomials (every `eval_*` and `roots_*`), the hypergeometric functions `hyp0f1`, `hyp1f1`, `hyp2f1`, the associated Legendre function `lpmv`, spherical harmonics `sph_harm_y` the Faddeeva function `wofz`, the Kelvin functions `ber`, `bei`, `ker`, `kei` and the Struve functions `struve`, `modstruve` (series: about a dozen digits to x = 8), `lqn`, and the zeros of Bessel functions (`jn_zeros`, `jnp_zeros`, `yn_zeros`, `ynp_zeros`) |
| `differentiate` | `derivative` (the adaptive finite-difference scheme of SciPy, iteration for iteration, central and one-sided) and `jacobian` |
| `fft` | the `numpy.fft` transforms (re-exported), `dct`/`dst` and their inverses of types 1 to 4 in every norm, the n-dimensional forms, `next_fast_len`, `prev_fast_len` |
| `integrate` | `quad` (QUADPACK's `qags` and `qagi`), `dblquad`, `tplquad`, `nquad`, `fixed_quad`, `trapezoid`, `simpson`, `romb`, `cumulative_trapezoid`, `cumulative_simpson`, `odeint` (DOP853 or Radau, chosen by the caller), and `solve_ivp` with `RK23`, `RK45`, `DOP853`, `Radau` and `BDF` (step for step as SciPy takes them, numerical Jacobian included) |
| `optimize` | the scalar root finders (`bisect`, `ridder`, `brentq`, `brenth`, `newton`) and minimisers (`brent`, `golden`, `fminbound`, `bracket`); the multivariate `nelder_mead`, `powell`, `bfgs`, `cg` (SciPy's iterations, evaluation counts included) and `lbfgsb` (a projected quasi-Newton method that reaches the same minimiser); `least_squares`, `leastsq`, `curve_fit`, `fsolve`, `nnls`, `lsq_linear`, `linprog`, `linear_sum_assignment`, `isotonic_regression`, `rosen`; constrained minimisation (`minimize_constrained`, an augmented Lagrangian that reaches the minimiser of SLSQP) and `differential_evolution` |
| `interpolate` | `PPoly`, `cubic_spline` (every boundary condition), `cubic_hermite_spline`, `pchip`, `akima` (and `makima`), `BSpline`, `make_interp_spline`, `make_lsq_spline`, `design_matrix`, `Interp1d` (all kinds), `lagrange`, `BarycentricInterpolator`, `KroghInterpolator`, `RegularGridInterpolator`, `RbfInterpolator`, and the FITPACK functions for interpolating splines (`splrep` with `s = 0`, `splev`, `splint`, `splder`, `splantider`, `sproot`) |
| `stats` | 25 continuous and 7 discrete distributions with `pdf`/`cdf`/`ppf`/`sf`/`isf`/`logpdf`/`stats`/`entropy`/`moment`/`interval`/`expect`, the descriptive statistics (`describe`, `skew`, `kurtosis`, `moment`, `mode`, `zscore`, the means, trimmed statistics, `iqr`, `rankdata`, percentiles, `entropy`, circular statistics), the t-tests, `chisquare`, `chi2_contingency`, `fisher_exact`, `pearsonr`, `spearmanr`, `kendalltau`, `linregress`, `mannwhitneyu`, `wilcoxon`, `kruskal`, `f_oneway`, `bartlett`, `levene`, `normaltest`, `jarque_bera`, `shapiro`, `friedmanchisquare`, `theilslopes`, `siegelslopes`, `ranksums`, `mood`, `fligner`, `pointbiserialr`, `wasserstein_distance`, `energy_distance`, `qmc` (`halton`, `scale`, `discrepancy`), `binomtest`, `ks_1samp`, `ks_2samp` |
| `signal` | the windows of `scipy.signal.windows` and `get_window`; `lfilter`, `lfilter_zi`, `filtfilt`, `sosfilt`, `sosfilt_zi`, `sosfiltfilt`, `convolve`, `correlate`, `fftconvolve`, `deconvolve`, `freqz`; IIR design (`butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirfilter`, the `lp2*_zpk` and `bilinear_zpk` transforms, `zpk2tf`, `tf2zpk`, `zpk2sos`, `tf2sos`, `sos2zpk`) and `firwin`; `find_peaks`, `peak_prominences`, `peak_widths`; `savgol_coeffs`, `savgol_filter`, `detrend`, `hilbert`, `medfilt`, `resample`, `decimate`, `welch`, `periodogram`, `csd`, `coherence`, `spectrogram`, `lombscargle`, `firwin2`, `kaiserord`, `kaiser_beta`, `kaiser_atten`, `freqs`, `tf2ss`, `ss2tf`, the waveform generators |
| `spatial` | every distance of `scipy.spatial.distance` (`pdist`, `cdist`, `squareform`, `distance_matrix`), `KdTree` (`query`, `query_ball_point`, `query_pairs`, `count_neighbors`), `Rotation` and `Slerp`, the planar `ConvexHull` and `Delaunay`, `procrustes`, `directed_hausdorff` and `geometric_slerp` |
| `cluster` | `vq`, `whiten`, `kmeans`, `kmeans2` from given centroids; `linkage` (all seven methods), `fcluster`, `cut_tree`, `leaves_list`, `cophenet` |
| `io` | Matrix Market: `mmread` and `mmwrite` for real and integer matrices, dense and coordinate, general, symmetric and skew-symmetric (symmetry detected as SciPy does), and `wavfile::read`/`write` for `uint8`, `int16`, `int32`, `float32`, `float64` in memory |
| `ndimage` | the filters (`correlate`, `convolve`, the 1-D forms, `gaussian_filter`, `uniform_filter`, `sobel`, `prewitt`, `laplace`, the rank filters), the interpolation (`spline_filter`, `map_coordinates`, `affine_transform`, `shift`, `zoom`, `rotate`; orders 0 to 5, every boundary mode), binary morphology, grey-scale morphology over odd footprints (`grey_erosion` to `black_tophat`, `morphological_gradient`, `morphological_laplace`), `gaussian_laplace`, `gaussian_gradient_magnitude`, `label`, `distance_transform_edt`, and the measurements (including `standard_deviation`, `median`, `extrema`, `histogram`) |
| `sparse` | COO, CSR and CSC matrices, `spsolve`, the iterative solvers `cg`, `bicgstab`, `gmres`, and `eigsh`, `svds` (Lanczos) and `eigs` (Arnoldi, eigenvalues only) |
| `linalg` | the special matrices (`toeplitz`, `circulant`, `hankel`, `hadamard`, `leslie`, `block_diag`, `companion`, `helmert`, `hilbert`, `invhilbert`, `pascal`, `invpascal`, `dft`, `fiedler`, `fiedler_companion`, `convolution_matrix`); LU and Cholesky (`lu`, `lu_factor`, `lu_solve`, `cholesky`, `cho_factor`, `cho_solve`), `solve` (general, symmetric, positive definite), `solve_triangular`, `inv`, `det`; `svd`, `svdvals`, `diagsvd`, `orth`, `null_space`, `pinv`, `lstsq`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `qr` (also with pivoting), `rq`, `polar`, `norm`; `schur`, `rsf2csf`, `hessenberg`; the matrix functions `expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `sqrtm`, `funm`, `signm`; `logm`, `fractional_matrix_power`, `expm_frechet`, `expm_cond`; `qz`, `ordqz`; the equations `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are`; the banded and tridiagonal routines `solve_banded`, `solveh_banded`, `cholesky_banded`, `cho_solve_banded`, `eig_banded`, `eigvals_banded`, `eigh_tridiagonal`, `eigvalsh_tridiagonal`; `solve_toeplitz`, `solve_circulant`, `matmul_toeplitz`, `matrix_balance`, `ldl`, `pinvh`, `cdf2rdf`, `ishermitian`, `subspace_angles`, `orthogonal_procrustes`, `khatri_rao`, `issymmetric`, `bandwidth` |

Each routine is checked against SciPy by `tests/golden/generate.py` (SciPy's results for each case, as Python prints them) and
`tests/test_suite/*_parity.rs` (the same case in Rust): the construction-only routines (constants, special matrices) must give the same doubles bit for bit, signed zeros included; the LAPACK-backed ones are compared to ten significant digits, as `num-rs` does for `linalg` (the last digits depend on the BLAS); the special functions to a relative 1e-11, the distributions and interpolants to 1e-9, and the iterative optimisers to the tolerances of their own stopping rules.
`python3 tests/golden/generate.py` rewrites `scipy_cases.tsv` (with the SciPy named in its first line);
`tools/gen_codata.py` rewrites `src/constants/codata.rs` from SciPy's table; `tools/gen_gk.py` and `tools/gen_dop853.py` write the Gauss-Kronrod nodes and the Dormand-Prince coefficients. The nightly stage `scipy-parity` regenerates the cases
and runs the tests.

No `unsafe`, no C or Fortran: the linear algebra runs on `lapack-rs`.

## Speed

`benches/catalog.rs` and `benches/catalog.py` time the same 23 cases on the same inputs (`cargo bench -p sci-rs --bench catalog`,
`python3 benches/catalog.py`); `tools/bench_report.py` merges the two. The committed run (`perf/report.md`) has a geometric mean of
2.7 over SciPy: faster for the ODE solver, quadrature, the filters' design, the optimisers, `welch`, `expm`, `jv` and the conjugate
gradients; slower, by up to five times, for `betainc` and `gammaln` (SciPy uses Boost there), `dct`, the Ward linkage and the
Gaussian filter. The nightly stage `scipy-bench` runs it.

