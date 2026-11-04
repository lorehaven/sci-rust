---
title: Conventions
parent: Guides
nav_order: 3
---

# Conventions

## NumPy names in num-rs

The layout follows NumPy's: `numpy.zeros` is `num_rs::zeros`, `numpy.ndarray` is `num_rs::ndarray::NdArray`, `numpy.fft.fft` is `num_rs::fft::fft`, `numpy.linalg.solve` is `num_rs::linalg::solve`, `numpy.random` is `num_rs::random`, `numpy.ma` is `num_rs::ma`, `numpy.strings` is `num_rs::strings`. Everything common is also in `num_rs::prelude`.

- **dtypes are Rust types.** `NdArray<f64>`, `NdArray<i32>`, `NdArray<bool>`, `NdArray<Complex<f64>>` replace NumPy's runtime `dtype`. Mixed-type operations use the promotion rules of NumPy through the `ResultType` trait.
- **Methods and functions both exist** where NumPy has both: `a.sum(None)` and `sum(&a, None)`.
- **Axes are `Option<isize>`**: `None` is NumPy's `axis=None`, negative counts from the end.
- **Keyword arguments** become plain arguments or small option structs; defaults are stated in each function's page.
- **Errors are values.** Anything NumPy raises is a `Result`; the error type is in [`error`](../crates/num-rs/api-error.md) with NumPy's exception names in [`exceptions`](../crates/num-rs/api-exceptions.md). Invalid input is reported as an error, not a panic.
- **Views share.** Basic slicing, `reshape` of contiguous data, `transpose`, `broadcast_to` return views over the same buffer; see [Arrays](arrays.md).

## LAPACK names in lapack-rs

A Fortran routine `DGESV` is `lapack_rs::gesv::dgesv`: module = the routine without its precision letter, function = the Fortran name in lower case. Every routine has the four variants `s`, `d`, `c`, `z`. BLAS routines are under `lapack_rs::blas::`.

- **Arguments follow Fortran** in order and meaning (`n`, `nrhs`, `a`, `lda`, `ipiv`, ...), so the LAPACK Users' Guide applies line by line. Arrays are `FortranArray` (1-based, column-major); sizes, leading dimensions and pivots are `i32`, as Fortran's `INTEGER`.
- **`INFO` is split in two.** A negative `INFO` (illegal argument) is `Err(LapackError)`. A positive `INFO` (numerical failure such as a singular matrix) is returned as `Ok(info)`, exactly as the Fortran routine reports it.
- **Workspace is the caller's.** Where Fortran takes `WORK`, the Rust function takes a `work: &mut FortranArray<_>` argument, in the same place. The `*_work_size` function of the routine (for example `dgeqrf_work_size(m, n)`) returns the size the reference's `LWORK = -1` query would have reported.
- **Results are bit-for-bit** those of the Fortran reference. Where reference LAPACK's behaviour is surprising, the Rust matches it.

Routine families: `ge` general, `sy`/`he` symmetric/Hermitian, `po` positive definite, `tr` triangular, `gb` general band, `gg` generalized, `bd` bidiagonal and so on, as in LAPACK's own naming scheme. The API reference groups the 472 modules the same way.
