//! Symmetric / Hermitian packed matrix-vector product: `spmv` and `hpmv`.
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
//! where `A` is an `n` by `n` symmetric ([`sspmv`]/[`dspmv`]/[`cspmv`]/
//! [`zspmv`]) or Hermitian ([`chpmv`]/[`zhpmv`]) matrix supplied in packed form.
//! The Hermitian variant conjugates the reflected off-diagonal entries and
//! takes a real diagonal; both are no-ops for real element types.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `ap`: The matrix, packed column by column (as in [`crate::blas::tpsv`]).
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

/// Real Single Precision symmetric packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn sspmv(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    ap: &FortranArray<f32>,
    x: &FortranArray<f32>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) -> Result<()> {
    spmv(false, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

/// Real Double Precision symmetric packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dspmv(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    ap: &FortranArray<f64>,
    x: &FortranArray<f64>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) -> Result<()> {
    spmv(false, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

/// Complex Single Precision symmetric packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn cspmv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    x: &FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    spmv(false, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

/// Complex Double Precision symmetric packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zspmv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    x: &FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    spmv(false, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

/// Complex Single Precision Hermitian packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn chpmv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    x: &FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
) -> Result<()> {
    spmv(true, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

/// Complex Double Precision Hermitian packed matrix-vector product.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zhpmv(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    x: &FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
) -> Result<()> {
    spmv(true, uplo, n, alpha, ap, x, incx, beta, y, incy)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spmv<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    alpha: N,
    ap: &impl AsMat<N>,
    x: &impl AsMat<N>,
    incx: i32,
    beta: N,
    y: &mut FortranArray<N>,
    incy: i32,
) -> Result<()> {
    let (ap, x) = (&ap.as_mat(), &x.as_mat());
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(6, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(9, "INCY must not be zero"));
    }

    if n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    let kx = start_index(n, incx);
    let ky = start_index(n, incy);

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

    if incx == 1 && incy == 1 {
        // Unit-stride fast path: packed column j is contiguous, so the per-row
        // work is an element-wise AXPY into y plus a sequential reduction into
        // `temp2`; both keep the reference's order, so the result is unchanged.
        let ap_data = ap.get_data();
        let x_data = x.get_data();
        let y_data = y.get_data_mut();
        let mut kku = 1usize;
        if uplo == Uplo::Upper {
            for j in 1..=n {
                let jj = (j - 1).unsigned_abs() as usize;
                let temp1 = alpha * x_data[jj];
                let mut temp2 = N::zero();
                let ap_head = &ap_data[kku - 1..kku - 1 + jj];
                let x_head = &x_data[..jj];
                let (y_head, y_rest) = y_data.split_at_mut(jj);
                for ((yi, &api), &xi) in y_head.iter_mut().zip(ap_head).zip(x_head) {
                    *yi += temp1 * api;
                    temp2 += off(api) * xi;
                }
                y_rest[0] += temp1 * diag(ap_data[kku - 1 + jj]);
                y_rest[0] += alpha * temp2;
                kku += j.unsigned_abs() as usize;
            }
        } else {
            for j in 1..=n {
                let jj = (j - 1).unsigned_abs() as usize;
                let temp1 = alpha * x_data[jj];
                let mut temp2 = N::zero();
                let cnt = (n - j).unsigned_abs() as usize;
                let (y_lo, y_hi) = y_data.split_at_mut(jj + 1);
                y_lo[jj] += temp1 * diag(ap_data[kku - 1]);
                let ap_tail = &ap_data[kku..kku + cnt];
                let x_tail = &x_data[jj + 1..jj + 1 + cnt];
                for ((yi, &api), &xi) in y_hi.iter_mut().zip(ap_tail).zip(x_tail) {
                    *yi += temp1 * api;
                    temp2 += off(api) * xi;
                }
                y_lo[jj] += alpha * temp2;
                kku += (n - j + 1).unsigned_abs() as usize;
            }
        }
        return Ok(());
    }

    let mut kk = 1;
    let mut jx = kx;
    let mut jy = ky;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            let mut ix = kx;
            let mut iy = ky;
            for i in 1..j {
                y[iy] += temp1 * ap[kk + i - 1];
                temp2 += off(ap[kk + i - 1]) * x[ix];
                ix += incx;
                iy += incy;
            }
            y[jy] += temp1 * diag(ap[kk + j - 1]);
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
            kk += j;
        }
    } else {
        for j in 1..=n {
            let temp1 = alpha * x[jx];
            let mut temp2 = N::zero();
            y[jy] += temp1 * diag(ap[kk]);
            let mut ix = jx;
            let mut iy = jy;
            for i in j + 1..=n {
                ix += incx;
                iy += incy;
                y[iy] += temp1 * ap[kk + i - j];
                temp2 += off(ap[kk + i - j]) * x[ix];
            }
            y[jy] += alpha * temp2;
            jx += incx;
            jy += incy;
            kk += n - j + 1;
        }
    }

    Ok(())
}
