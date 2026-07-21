//! Symmetric / Hermitian band matrix-vector product: `sbmv` and `hbmv`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform the matrix-vector operation
//!
//! ```text
//! y := alpha * A * x + beta * y,
//! ```
//!
//! where `A` is an `n` by `n` symmetric ([`ssbmv`]/[`dsbmv`]) or Hermitian
//! ([`chbmv`]/[`zhbmv`]) band matrix with `k` super-diagonals (and, by
//! symmetry, `k` sub-diagonals). The Hermitian variant conjugates the
//! reflected off-diagonal entries and takes a real diagonal.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `k`: The number of super-diagonals. Must be `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `a`: The band matrix, column-major (as in [`crate::blas::tbmv`]).
//! - `lda`: Leading dimension of `a`. Must be at least `k + 1`.
//! - `x`: The vector `x`, length `1 + (n - 1)*abs(incx)`.
//! - `incx`: Increment for `x`. Must not be zero.
//! - `y`: The vector `y` (mutable), length `1 + (n - 1)*abs(incy)`.
//! - `incy`: Increment for `y`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric band matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssbmv(
    uplo: Uplo,
    n: i32,
    k: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &FortranArray<f32>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) -> Result<()> {
    sbmv(false, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy)
}

/// Real Double Precision symmetric band matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsbmv(
    uplo: Uplo,
    n: i32,
    k: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    x: &FortranArray<f64>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) -> Result<()> {
    sbmv(false, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Single Precision Hermitian band matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn chbmv(
    uplo: Uplo,
    n: i32,
    k: i32,
    alpha: num::complex::Complex<f32>,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    x: &FortranArray<num::complex::Complex<f32>>,
    incx: i32,
    beta: num::complex::Complex<f32>,
    y: &mut FortranArray<num::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    sbmv(true, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision Hermitian band matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zhbmv(
    uplo: Uplo,
    n: i32,
    k: i32,
    alpha: num::complex::Complex<f64>,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    x: &FortranArray<num::complex::Complex<f64>>,
    incx: i32,
    beta: num::complex::Complex<f64>,
    y: &mut FortranArray<num::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    sbmv(true, uplo, n, k, alpha, a, lda, x, incx, beta, y, incy)
}

#[allow(clippy::too_many_arguments)]
fn sbmv<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    k: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    x: &FortranArray<N>,
    incx: i32,
    beta: N,
    y: &mut FortranArray<N>,
    incy: i32,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(3, "K must be non-negative"));
    }
    if lda < k + 1 {
        return Err(LapackError::invalid_argument(6, "LDA must be at least K+1"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(8, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(11, "INCY must not be zero"));
    }

    if n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    let mut kx = start_index(n, incx);
    let mut ky = start_index(n, incy);

    if beta != N::one() {
        let mut iy = ky;
        for _ in 1..=n {
            y[iy] = if beta == N::zero() {
                N::zero()
            } else {
                beta * y[iy]
            };
            iy += incy;
        }
    }
    if alpha == N::zero() {
        return Ok(());
    }

    let off = |v: N| if hermitian { v.conjugate() } else { v };
    let diag = |v: N| {
        if hermitian {
            N::from_real(v.real_part())
        } else {
            v
        }
    };

    let mut jx = kx;
    let mut jy = ky;
    if uplo == Uplo::Upper {
        let kplus1 = k + 1;
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            let mut ix = kx;
            let mut iy = ky;
            let l = kplus1 - j;
            for i in 1.max(j - k)..j {
                y[iy] += temp1 * a[(l + i, j)];
                temp2 += off(a[(l + i, j)]) * x[ix];
                ix += incx;
                iy += incy;
            }
            y[jy] += temp1 * diag(a[(kplus1, j)]);
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
            if j > k {
                kx += incx;
                ky += incy;
            }
        }
    } else {
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            y[jy] += temp1 * diag(a[(1, j)]);
            let l = 1 - j;
            let mut ix = jx;
            let mut iy = jy;
            for i in j + 1..=n.min(j + k) {
                ix += incx;
                iy += incy;
                y[iy] += temp1 * a[(l + i, j)];
                temp2 += off(a[(l + i, j)]) * x[ix];
            }
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
        }
    }

    Ok(())
}
