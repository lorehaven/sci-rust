//! Solves a triangular system with a single right-hand side.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsv` solves one of the systems of equations
//!
//! ```text
//! A * x = b,   or   Aᵀ * x = b,   or   Aᴴ * x = b,
//! ```
//!
//! where `b` and `x` are `n`-element vectors and `A` is an `n` by `n` unit or
//! non-unit, upper or lower triangular matrix. No test for singularity or
//! near-singularity is included; such tests must be performed before calling.
//! The right-hand side `b` is overwritten with the solution `x`.
//!
//! # Arguments
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `trans`: Which system to solve — `A`, `Aᵀ` or `Aᴴ`.
//! - `diag`: Whether `A` is [`Diag::Unit`] or [`Diag::NonUnit`].
//! - `n`: The order of the matrix `A`. Must be `>= 0`.
//! - `a`: The `n` by `n` triangular matrix `A`, column-major.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, n)`.
//! - `x`: On entry the right-hand side `b`, of length `1 + (n - 1) * abs(incx)`;
//!   on exit the solution `x`.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. Every division goes through
//! [`Scalar::fortran_div`] so the complex solves match the reference.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Trans, Uplo};

/// Real Single Precision implementation of trsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn strsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<f32>,
    lda: i32,
    x: &mut impl AsMatMut<f32>,
    incx: i32,
) -> Result<()> {
    trsv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Real Double Precision implementation of trsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtrsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<f64>,
    lda: i32,
    x: &mut impl AsMatMut<f64>,
    incx: i32,
) -> Result<()> {
    trsv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Complex Single Precision implementation of trsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctrsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    trsv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Complex Double Precision implementation of trsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztrsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    trsv(uplo, trans, diag, n, a, lda, x, incx)
}

pub(crate) fn trsv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<N>,
    lda: i32,
    x: &mut impl AsMatMut<N>,
    incx: i32,
) -> Result<()> {
    let x = &mut x.as_mat_mut();
    let a = &a.as_mat();
    // Argument validation. The reference also checks UPLO, TRANS and DIAG
    // (arguments 1, 2 and 3); those checks are absent because the enums make an
    // invalid option impossible to construct. Positions of the remaining checks
    // still match the reference, so `info()` lines up.
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(8, "INCX must not be zero"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    let nounit = diag == Diag::NonUnit;
    let mut kx = if incx <= 0 { 1 - (n - 1) * incx } else { 1 };

    if trans == Trans::NoTranspose {
        // Form x := inv(A)*x.
        if uplo == Uplo::Upper {
            if incx == 1 {
                // Column j of A and the head of x are contiguous; the inner
                // update is an element-wise AXPY (order-independent across i),
                // so slice iteration is bit-for-bit identical.
                let ldau = lda.unsigned_abs() as usize;
                let nu = n.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in (0..nu).rev() {
                    let ja = jj * ldau;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(a_data[ja + jj]);
                    }
                    let temp = x_data[jj];
                    let a_head = &a_data[ja..ja + jj];
                    let (x_head, _) = x_data.split_at_mut(jj);
                    for (xi, &aij) in x_head.iter_mut().zip(a_head).rev() {
                        *xi -= temp * aij;
                    }
                }
            } else {
                let mut jx = kx + (n - 1) * incx;
                for j in (1..=n).rev() {
                    if nounit {
                        x[jx] = x[jx].fortran_div(a[(j, j)]);
                    }
                    let temp = x[jx];
                    let mut ix = jx;
                    for i in (1..j).rev() {
                        ix -= incx;
                        x[ix] -= temp * a[(i, j)];
                    }
                    jx -= incx;
                }
            }
        } else {
            if incx == 1 {
                // Lower triangle: AXPY into the tail of x.
                let ldau = lda.unsigned_abs() as usize;
                let nu = n.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in 0..nu {
                    let ja = jj * ldau;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(a_data[ja + jj]);
                    }
                    let temp = x_data[jj];
                    let a_tail = &a_data[ja + jj + 1..ja + nu];
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    for (xi, &aij) in x_tail.iter_mut().zip(a_tail) {
                        *xi -= temp * aij;
                    }
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    if nounit {
                        x[jx] = x[jx].fortran_div(a[(j, j)]);
                    }
                    let temp = x[jx];
                    let mut ix = jx;
                    for i in j + 1..=n {
                        ix += incx;
                        x[ix] -= temp * a[(i, j)];
                    }
                    jx += incx;
                }
            }
        }
    } else {
        // Form x := inv(Aᵀ)*x or x := inv(Aᴴ)*x.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };

        if uplo == Uplo::Upper {
            if incx == 1 {
                let (ldau, nu) = (lda.unsigned_abs() as usize, n.unsigned_abs() as usize);
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in 0..nu {
                    let ja = jj * ldau;
                    let (x_head, x_rest) = x_data.split_at_mut(jj);
                    let mut temp = x_rest[0];
                    for (&aij, &xi) in a_data[ja..ja + jj].iter().zip(x_head.iter()) {
                        temp -= ca(aij) * xi;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a_data[ja + jj]));
                    }
                    x_rest[0] = temp;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut ix = kx;
                    let mut temp = x[jx];
                    for i in 1..j {
                        temp -= ca(a[(i, j)]) * x[ix];
                        ix += incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(j, j)]));
                    }
                    x[jx] = temp;
                    jx += incx;
                }
            }
        } else {
            if incx == 1 {
                let (ldau, nu) = (lda.unsigned_abs() as usize, n.unsigned_abs() as usize);
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in (0..nu).rev() {
                    let ja = jj * ldau;
                    let (x_lo, x_tail) = x_data.split_at_mut(jj + 1);
                    let mut temp = x_lo[jj];
                    let a_tail = &a_data[ja + jj + 1..ja + nu];
                    for (&aij, &xi) in a_tail.iter().zip(x_tail.iter()).rev() {
                        temp -= ca(aij) * xi;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a_data[ja + jj]));
                    }
                    x_lo[jj] = temp;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut ix = kx;
                    let mut temp = x[jx];
                    for i in (j + 1..=n).rev() {
                        temp -= ca(a[(i, j)]) * x[ix];
                        ix -= incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(j, j)]));
                    }
                    x[jx] = temp;
                    jx -= incx;
                }
            }
        }
    }

    Ok(())
}
