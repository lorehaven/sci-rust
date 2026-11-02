//! Symmetric / Hermitian matrix-vector product: `symv` and `hemv`.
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
//! where `alpha` and `beta` are scalars, `x` and `y` are `n`-element vectors and
//! `A` is an `n` by `n` matrix that is either symmetric ([`ssymv`]/[`dsymv`]/
//! [`csymv`]/[`zsymv`]) or Hermitian ([`chemv`]/[`zhemv`]). Only the triangle
//! named by `uplo` is referenced.
//!
//! The two forms share one kernel: the Hermitian variant conjugates the
//! off-diagonal entries when it accumulates the reflected contribution and
//! takes only the real part of the diagonal (a Hermitian matrix has a real
//! diagonal). For real element types both are no-ops, so `ssymv`/`dsymv` are
//! just the symmetric kernel at a real type.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`.
//! - `a`: The `n` by `n` matrix, column-major; only the `uplo` triangle is read.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, n)`.
//! - `x`: The vector `x`, of length `1 + (n - 1) * abs(incx)`.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//! - `beta`: The scalar `beta`. When zero, `y` need not be set on input.
//! - `y`: The vector `y` (mutable), of length `1 + (n - 1) * abs(incy)`. On exit,
//!   overwritten with the updated vector.
//! - `incy`: Increment between elements of `y`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssymv(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    a: &impl AsMat<f32>,
    lda: i32,
    x: &impl AsMat<f32>,
    incx: i32,
    beta: f32,
    y: &mut impl AsMatMut<f32>,
    incy: i32,
) -> Result<()> {
    symv(false, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Real Double Precision symmetric matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsymv(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    a: &impl AsMat<f64>,
    lda: i32,
    x: &impl AsMat<f64>,
    incx: i32,
    beta: f64,
    y: &mut impl AsMatMut<f64>,
    incy: i32,
) -> Result<()> {
    symv(false, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Single Precision symmetric matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn csymv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    symv(false, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision symmetric matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zsymv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    symv(false, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Single Precision Hermitian matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn chemv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    symv(true, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

/// Complex Double Precision Hermitian matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zhemv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    symv(true, uplo, n, alpha, a, lda, x, incx, beta, y, incy)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn symv<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    x: &impl AsMat<N>,
    incx: i32,
    beta: N,
    y: &mut impl AsMatMut<N>,
    incy: i32,
) -> Result<()> {
    let x = &x.as_mat();
    let y = &mut y.as_mat_mut();
    let a = &a.as_mat();
    // Argument validation. The reference also checks UPLO (argument 1); that
    // check is absent because the `Uplo` enum makes it unconstructible.
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(7, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(10, "INCY must not be zero"));
    }

    // Quick return if possible.
    if n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    let kx = start_index(n, incx);
    let ky = start_index(n, incy);

    // First form y := beta*y. Elementwise, so the strided traversal is
    // bit-for-bit identical to the reference's unit-stride fast path.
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

    // The reflected off-diagonal entry: conjugated for Hermitian, plain for
    // symmetric. The diagonal: real part only for Hermitian.
    let off = |v: N| if hermitian { v.conjugate() } else { v };
    let diag = |v: N| {
        if hermitian {
            N::from_real(v.real_part())
        } else {
            v
        }
    };

    if incx == 1 && incy == 1 {
        // Unit-stride fast path: column j of A, x and y are contiguous. The
        // per-row work is an element-wise AXPY into y plus a sequential
        // reduction into `temp2`; the AXPY vectorises and the reduction keeps
        // its order, so the result is bit-for-bit identical to the strided loop.
        let ldau = lda.unsigned_abs() as usize;
        let nu = n.unsigned_abs() as usize;
        let a_data = a.get_data();
        let x_data = x.get_data();
        let y_data = y.get_data_mut();
        if uplo == Uplo::Upper {
            for jj in 0..nu {
                let ja = jj * ldau;
                let temp1 = alpha * x_data[jj];
                let mut temp2 = N::zero();
                let a_head = &a_data[ja..ja + jj];
                let x_head = &x_data[..jj];
                let (y_head, y_rest) = y_data.split_at_mut(jj);
                for ((yi, &aij), &xi) in y_head.iter_mut().zip(a_head).zip(x_head) {
                    *yi += temp1 * aij;
                    temp2 += off(aij) * xi;
                }
                y_rest[0] += temp1 * diag(a_data[ja + jj]);
                y_rest[0] += alpha * temp2;
            }
        } else {
            for jj in 0..nu {
                let ja = jj * ldau;
                let temp1 = alpha * x_data[jj];
                let mut temp2 = N::zero();
                let (y_lo, y_hi) = y_data.split_at_mut(jj + 1);
                y_lo[jj] += temp1 * diag(a_data[ja + jj]);
                let a_tail = &a_data[ja + jj + 1..ja + nu];
                let x_tail = &x_data[jj + 1..nu];
                for ((yi, &aij), &xi) in y_hi.iter_mut().zip(a_tail).zip(x_tail) {
                    *yi += temp1 * aij;
                    temp2 += off(aij) * xi;
                }
                y_lo[jj] += alpha * temp2;
            }
        }
        return Ok(());
    }

    let mut jx = kx;
    let mut jy = ky;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            let mut ix = kx;
            let mut iy = ky;
            for i in 1..j {
                y[iy] += temp1 * a[(i, j)];
                temp2 += off(a[(i, j)]) * x[ix];
                ix += incx;
                iy += incy;
            }
            y[jy] += temp1 * diag(a[(j, j)]);
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
        }
    } else {
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            y[jy] += temp1 * diag(a[(j, j)]);
            let mut ix = jx;
            let mut iy = jy;
            for i in j + 1..=n {
                ix += incx;
                iy += incy;
                y[iy] += temp1 * a[(i, j)];
                temp2 += off(a[(i, j)]) * x[ix];
            }
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
        }
    }

    Ok(())
}
