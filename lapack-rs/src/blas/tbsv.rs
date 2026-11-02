//! Solves a triangular band system with a single right-hand side.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tbsv` solves one of the systems of equations
//!
//! ```text
//! A * x = b,   or   Aᵀ * x = b,   or   Aᴴ * x = b,
//! ```
//!
//! where `b` and `x` are `n`-element vectors and `A` is an `n` by `n` unit or
//! non-unit, upper or lower triangular band matrix with `k + 1` diagonals. No
//! test for singularity is included; the right-hand side `b` is overwritten
//! with the solution `x`.
//!
//! # Arguments
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `trans`: Which system to solve — `A`, `Aᵀ` or `Aᴴ`.
//! - `diag`: Whether `A` is [`Diag::Unit`] or [`Diag::NonUnit`].
//! - `n`: The order of the matrix `A`. Must be `>= 0`.
//! - `k`: The number of super-diagonals (upper) or sub-diagonals (lower).
//!   Must be `>= 0`.
//! - `a`: The `(k + 1)` by `n` band matrix `A`, stored column-wise (as in
//!   [`crate::blas::tbmv`]).
//! - `lda`: Leading dimension of `a`. Must be at least `k + 1`.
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

/// Real Single Precision implementation of tbsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn stbsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<f32>,
    lda: i32,
    x: &mut FortranArray<f32>,
    incx: i32,
) -> Result<()> {
    tbsv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Real Double Precision implementation of tbsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtbsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<f64>,
    lda: i32,
    x: &mut FortranArray<f64>,
    incx: i32,
) -> Result<()> {
    tbsv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Single Precision implementation of tbsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctbsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    tbsv(uplo, trans, diag, n, k, a, lda, x, incx)
}

/// Complex Double Precision implementation of tbsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztbsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    tbsv(uplo, trans, diag, n, k, a, lda, x, incx)
}

pub(crate) fn tbsv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    k: i32,
    a: &FortranArray<N>,
    lda: i32,
    x: &mut FortranArray<N>,
    incx: i32,
) -> Result<()> {
    // Argument validation. The reference also checks UPLO, TRANS and DIAG
    // (arguments 1, 2 and 3); those checks are absent because the enums make an
    // invalid option impossible to construct.
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(5, "K must be non-negative"));
    }
    if lda < k + 1 {
        return Err(LapackError::invalid_argument(7, "LDA must be at least K+1"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(9, "INCX must not be zero"));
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
            let kplus1 = k + 1;
            if incx == 1 {
                // Unit-stride fast path: the referenced band of column j is
                // contiguous, so the inner update is an element-wise AXPY into
                // the head of x (bit-exact).
                let ldau = lda.unsigned_abs() as usize;
                let ku = k.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for j in (1..=n).rev() {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let l = kplus1 - j;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(a_data[jj * ldau + ku]);
                    }
                    let temp = x_data[jj];
                    let istart = 1.max(j - k);
                    let cnt = (j - istart).unsigned_abs() as usize;
                    let off_idx = (istart - 1).unsigned_abs() as usize;
                    let a_off = jj * ldau + (l + istart - 1).unsigned_abs() as usize;
                    let (x_head, _) = x_data.split_at_mut(jj);
                    for (xi, &ai) in x_head[off_idx..off_idx + cnt]
                        .iter_mut()
                        .zip(&a_data[a_off..a_off + cnt])
                    {
                        *xi -= temp * ai;
                    }
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    kx -= incx;
                    let mut ix = kx;
                    let l = kplus1 - j;
                    if nounit {
                        x[jx] = x[jx].fortran_div(a[(kplus1, j)]);
                    }
                    let temp = x[jx];
                    for i in (1.max(j - k)..j).rev() {
                        x[ix] -= temp * a[(l + i, j)];
                        ix -= incx;
                    }
                    jx -= incx;
                }
            }
        } else {
            if incx == 1 {
                // Lower band: AXPY into the tail of x.
                let ldau = lda.unsigned_abs() as usize;
                let a_data = a.get_data();
                let x_data = x.get_data_mut();
                for j in 1..=n {
                    let jj = (j - 1).unsigned_abs() as usize;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(a_data[jj * ldau]);
                    }
                    let temp = x_data[jj];
                    let iend = n.min(j + k);
                    let cnt = (iend - j).unsigned_abs() as usize;
                    let a_off = jj * ldau + 1;
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    crate::blas::dots::axpy_sub(
                        &mut x_tail[..cnt],
                        temp,
                        &a_data[a_off..a_off + cnt],
                    );
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    kx += incx;
                    let mut ix = kx;
                    let l = 1 - j;
                    if nounit {
                        x[jx] = x[jx].fortran_div(a[(1, j)]);
                    }
                    let temp = x[jx];
                    for i in j + 1..=n.min(j + k) {
                        x[ix] -= temp * a[(l + i, j)];
                        ix += incx;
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
            let kplus1 = k + 1;
            if incx == 1 {
                for j in 1..=n {
                    let mut temp = x[j];
                    let l = kplus1 - j;
                    for i in 1.max(j - k)..j {
                        temp -= ca(a[(l + i, j)]) * x[i];
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(kplus1, j)]));
                    }
                    x[j] = temp;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    let mut ix = kx;
                    let l = kplus1 - j;
                    for i in 1.max(j - k)..j {
                        temp -= ca(a[(l + i, j)]) * x[ix];
                        ix += incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(kplus1, j)]));
                    }
                    x[jx] = temp;
                    jx += incx;
                    if j > k {
                        kx += incx;
                    }
                }
            }
        } else {
            if incx == 1 {
                for j in (1..=n).rev() {
                    let mut temp = x[j];
                    let l = 1 - j;
                    for i in (j + 1..=n.min(j + k)).rev() {
                        temp -= ca(a[(l + i, j)]) * x[i];
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(1, j)]));
                    }
                    x[j] = temp;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    let mut ix = kx;
                    let l = 1 - j;
                    for i in (j + 1..=n.min(j + k)).rev() {
                        temp -= ca(a[(l + i, j)]) * x[ix];
                        ix -= incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(a[(1, j)]));
                    }
                    x[jx] = temp;
                    jx -= incx;
                    if (n - j) >= k {
                        kx -= incx;
                    }
                }
            }
        }
    }

    Ok(())
}
