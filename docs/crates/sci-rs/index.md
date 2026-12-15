---
title: sci-rs
parent: Crates
nav_order: 7
has_children: true
---

# sci-rs

SciPy in Rust.

## What and why

The layout is SciPy's: `scipy.constants.c` is `sci_rs::constants::c`, `scipy.linalg.toeplitz` is `sci_rs::linalg::toeplitz`, so a SciPy name is found under the same name. The crate is built on `num-rs` (the arrays) and `lapack-rs` (the linear algebra), with no C and no Fortran. What is ported: `scipy.constants`; nearly all of `scipy.linalg` (apart from the low-level `lapack`/`blas` wrappers (the `lapack-rs` crate), the randomised `estimate_rank` and the complex and generalised-eigenproblem forms); a large part of `scipy.special` (the gamma, error, incomplete, elliptic, Bessel, Airy, exponential-integral, hypergeometric, Kelvin, Struve and distribution functions, the orthogonal polynomials and their quadrature rules, `lpmv`, spherical harmonics, `wofz`); `scipy.differentiate` (`derivative`, `jacobian`); `scipy.fft` (the transforms of `numpy.fft` and the cosine and sine transforms); `scipy.fftpack` (the legacy names, packed real transforms and the pseudo-differential operators); `scipy.integrate` (`quad` and the multiple integrals, the rules for sampled data, `solve_ivp` with `RK23`, `RK45`, `DOP853`, `Radau` and `BDF`); `scipy.optimize` (scalar and multivariate minimisation and root finding, constrained minimisation by an augmented Lagrangian, `differential_evolution`, least squares, `linprog`, assignment); `scipy.interpolate` (splines, B-splines, the interpolating FITPACK functions, `interp1d`, polynomial and radial-basis interpolation, grids); `scipy.stats` (the common distributions, descriptive statistics and the usual tests); `scipy.signal` (windows, filtering, the Butterworth, Chebyshev, elliptic and Bessel filter designs, peak finding, spectral estimates); `scipy.spatial` (distances, nearest-neighbour search, rotations, the planar convex hull and Delaunay triangulation); `scipy.cluster` (vector quantisation and hierarchical clustering); `scipy.ndimage` (filters, interpolation, morphology, labelling, measurements); `scipy.io` (Matrix Market and WAV files in memory); `scipy.sparse` (the three formats, direct and iterative solvers, `eigsh`, `svds`, `eigs`). Not ported yet: `differentiate.hessian`, `io` beyond Matrix Market and WAV (so no MATLAB files), `odr`, `misc`, LSODA (`odeint` is there, with the method chosen by the caller), smoothing splines (`splrep` with `s > 0`, `UnivariateSpline`), the eigenvectors of `eigs`, and the Qhull routines beyond two dimensions.

## Facts

| | |
|---|---|
| Version | 0.1.0, edition 2024, MIT |
| Dependencies | `lapack-rs`, `num-core`, `num-rs` (dev: `python-array`) |
| Unsafe | forbidden by default; opt-in `unsafe` feature |
| Checked against | SciPy 1.18.1: 6582 cases; construction-only routines equal bit for bit (signed zeros included), LAPACK-backed ones to ten significant digits, special functions to 1e-11, distributions and interpolants to 1e-9 |

## Speed

The benchmark catalog (`sci-rs/benches/catalog.rs` against `catalog.py`, 447 cases on the same inputs) has a geometric mean of 2.60 for sci-rs over SciPy (SciPy's time over sci-rs's): ahead for the optimisers, integration, differentiation, the signal functions, statistics, `ndimage`, linear algebra, interpolation, `spatial`, clustering, `sparse` and `special` functions, behind for FFTs (`fft` and `fftpack`); [Performance](../../performance/sci-rs.md) has every case and the groups. The nightly stage `scipy-bench` reruns it.

## Example

```rust
use sci_rs::constants;

assert_eq!(constants::c, 299_792_458.0);
assert_eq!(constants::value("elementary charge").unwrap(), 1.602176634e-19);
assert_eq!(constants::unit("proton mass").unwrap(), "kg");
```

## Where next

- [API reference](api.md): every function, grouped by module.
- [Parity and testing](../../guides/parity-and-testing.md): how agreement with the original is checked.
