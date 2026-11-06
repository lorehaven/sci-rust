//! Performs a matrix-vector operation with a triangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trmv` performs one of the matrix-vector operations
//!
//! ```text
//! x := A * x,   or   x := Aᵀ * x,   or   x := Aᴴ * x,
//! ```
//!
//! where `x` is an `n`-element vector and `A` is an `n` by `n` unit or non-unit,
//! upper or lower triangular matrix.
//!
//! # Arguments
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `trans`: Which form of `A` to use.
//!   - [`Trans::NoTranspose`]: `x := A*x`.
//!   - [`Trans::Transpose`]: `x := Aᵀ*x`.
//!   - [`Trans::ConjugateTranspose`]: `x := Aᴴ*x` (for real element types this
//!     coincides with [`Trans::Transpose`]).
//! - `diag`: Whether `A` is assumed [`Diag::Unit`] (diagonal all ones, not
//!   referenced) or [`Diag::NonUnit`].
//! - `n`: The order of the matrix `A`. Must be `>= 0`.
//! - `a`: The `n` by `n` triangular matrix `A`, column-major. Only the triangle
//!   named by `uplo` is referenced; with [`Diag::Unit`] the diagonal is not.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, n)`.
//! - `x`: On entry, the vector `x` of length `1 + (n - 1) * abs(incx)`. On exit,
//!   overwritten by the transformed vector.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. Arguments are not referenced when `n = 0`.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Trans, Uplo};

/// Real Single Precision implementation of trmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn strmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<f32>,
    lda: i32,
    x: &mut impl AsMatMut<f32>,
    incx: i32,
) -> Result<()> {
    trmv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Real Double Precision implementation of trmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtrmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<f64>,
    lda: i32,
    x: &mut impl AsMatMut<f64>,
    incx: i32,
) -> Result<()> {
    trmv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Complex Single Precision implementation of trmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctrmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    trmv(uplo, trans, diag, n, a, lda, x, incx)
}

/// Complex Double Precision implementation of trmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztrmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    trmv(uplo, trans, diag, n, a, lda, x, incx)
}

pub(crate) fn trmv<N: Number + Scalar>(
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
    // Set up the start point in X if the increment is not unity. This will be
    // ( N - 1 )*INCX  too small for descending loops.
    let mut kx = if incx <= 0 { 1 - (n - 1) * incx } else { 1 };

    if trans == Trans::NoTranspose {
        // Form x := A*x.
        if uplo == Uplo::Upper {
            if incx == 1 {
                // Column j of A and the head of x are contiguous, so the inner
                // update is an element-wise AXPY the optimiser vectorises; order
                // matches the indexed form, keeping the result bit-for-bit equal.
                let ldau = lda.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in 0..n.unsigned_abs() as usize {
                    let ja = jj * ldau;
                    let temp = x_data[jj];
                    let a_head = &a_data[ja..ja + jj];
                    let (x_head, x_rest) = x_data.split_at_mut(jj);
                    for (xi, &aij) in x_head.iter_mut().zip(a_head) {
                        *xi += temp * aij;
                    }
                    if nounit {
                        x_rest[0] *= a_data[ja + jj];
                    }
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let temp = x[jx];
                    let mut ix = kx;
                    for i in 1..j {
                        x[ix] += temp * a[(i, j)];
                        ix += incx;
                    }
                    if nounit {
                        x[jx] *= a[(j, j)];
                    }
                    jx += incx;
                }
            }
        } else {
            if incx == 1 {
                // Lower triangle: AXPY into the tail of x. The reference walks
                // rows descending, but each x[i] is updated independently, so
                // ascending slice iteration gives the identical values.
                let ldau = lda.unsigned_abs() as usize;
                let nu = n.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in (0..nu).rev() {
                    let ja = jj * ldau;
                    let temp = x_data[jj];
                    if nounit {
                        x_data[jj] *= a_data[ja + jj];
                    }
                    let a_tail = &a_data[ja + jj + 1..ja + nu];
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    for (xi, &aij) in x_tail.iter_mut().zip(a_tail).rev() {
                        *xi += temp * aij;
                    }
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let temp = x[jx];
                    let mut ix = kx;
                    for i in (j + 1..=n).rev() {
                        x[ix] += temp * a[(i, j)];
                        ix -= incx;
                    }
                    if nounit {
                        x[jx] *= a[(j, j)];
                    }
                    jx -= incx;
                }
            }
        }
    } else {
        // TRANS = 'T' transposes; TRANS = 'C' conjugate-transposes. For real
        // element types conjugation is the identity, so the two coincide.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };

        if uplo == Uplo::Upper {
            if incx == 1 {
                // The dot product of column j with x, summed in the reference's order (descending
                // i), over slices instead of indexed elements.
                let ldau = lda.unsigned_abs() as usize;
                let nu = n.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in (0..nu).rev() {
                    let ja = jj * ldau;
                    let mut temp = x_data[jj];
                    if nounit {
                        temp *= ca(a_data[ja + jj]);
                    }
                    for (&aij, &xi) in a_data[ja..ja + jj].iter().zip(&x_data[..jj]).rev() {
                        temp += ca(aij) * xi;
                    }
                    x_data[jj] = temp;
                }
            } else {
                let mut jx = kx + (n - 1) * incx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    let mut ix = jx;
                    if nounit {
                        temp *= ca(a[(j, j)]);
                    }
                    for i in (1..j).rev() {
                        ix -= incx;
                        temp += ca(a[(i, j)]) * x[ix];
                    }
                    x[jx] = temp;
                    jx -= incx;
                }
            }
        } else {
            if incx == 1 {
                let ldau = lda.unsigned_abs() as usize;
                let nu = n.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for jj in 0..nu {
                    let ja = jj * ldau;
                    let mut temp = x_data[jj];
                    if nounit {
                        temp *= ca(a_data[ja + jj]);
                    }
                    for (&aij, &xi) in a_data[ja + jj + 1..ja + nu].iter().zip(&x_data[jj + 1..nu])
                    {
                        temp += ca(aij) * xi;
                    }
                    x_data[jj] = temp;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    let mut ix = jx;
                    if nounit {
                        temp *= ca(a[(j, j)]);
                    }
                    for i in j + 1..=n {
                        ix += incx;
                        temp += ca(a[(i, j)]) * x[ix];
                    }
                    x[jx] = temp;
                    jx += incx;
                }
            }
        }
    }

    Ok(())
}
