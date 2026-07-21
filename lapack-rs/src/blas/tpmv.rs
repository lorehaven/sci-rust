//! Performs a matrix-vector operation with a triangular packed matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tpmv` performs one of the matrix-vector operations
//!
//! ```text
//! x := A * x,   or   x := Aᵀ * x,   or   x := Aᴴ * x,
//! ```
//!
//! where `x` is an `n`-element vector and `A` is an `n` by `n` unit or non-unit,
//! upper or lower triangular matrix supplied in packed form.
//!
//! # Arguments
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `trans`: Which form of `A` to use — `A`, `Aᵀ` or `Aᴴ`.
//! - `diag`: Whether `A` is [`Diag::Unit`] or [`Diag::NonUnit`].
//! - `n`: The order of the matrix `A`. Must be `>= 0`.
//! - `ap`: The triangular matrix `A`, packed column by column (as in
//!   [`crate::blas::tpsv`]).
//! - `x`: On entry the vector `x`, of length `1 + (n - 1) * abs(incx)`; on exit
//!   the transformed vector.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//!
//! # Notes
//! This is a Level 2 BLAS routine. Arguments are not referenced when `n = 0`.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Trans, Uplo};

/// Real Single Precision implementation of tpmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn stpmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<f32>,
    x: &mut FortranArray<f32>,
    incx: i32,
) -> Result<()> {
    tpmv(uplo, trans, diag, n, ap, x, incx)
}

/// Real Double Precision implementation of tpmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtpmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<f64>,
    x: &mut FortranArray<f64>,
    incx: i32,
) -> Result<()> {
    tpmv(uplo, trans, diag, n, ap, x, incx)
}

/// Complex Single Precision implementation of tpmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctpmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<num::complex::Complex<f32>>,
    x: &mut FortranArray<num::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    tpmv(uplo, trans, diag, n, ap, x, incx)
}

/// Complex Double Precision implementation of tpmv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztpmv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<num::complex::Complex<f64>>,
    x: &mut FortranArray<num::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    tpmv(uplo, trans, diag, n, ap, x, incx)
}

fn tpmv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<N>,
    x: &mut FortranArray<N>,
    incx: i32,
) -> Result<()> {
    // UPLO, TRANS and DIAG (arguments 1-3) are unconstructible via the enums.
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(7, "INCX must not be zero"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(());
    }

    let nounit = diag == Diag::NonUnit;
    let mut kx = if incx <= 0 { 1 - (n - 1) * incx } else { 1 };

    if trans == Trans::NoTranspose {
        // Form x := A*x.
        if uplo == Uplo::Upper {
            let mut kk = 1;
            if incx == 1 {
                for j in 1..=n {
                    let temp = x[j];
                    for i in 1..j {
                        x[i] += temp * ap[kk + i - 1];
                    }
                    if nounit {
                        x[j] *= ap[kk + j - 1];
                    }
                    kk += j;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let temp = x[jx];
                    let mut ix = kx;
                    for kidx in kk..=kk + j - 2 {
                        x[ix] += temp * ap[kidx];
                        ix += incx;
                    }
                    if nounit {
                        x[jx] *= ap[kk + j - 1];
                    }
                    jx += incx;
                    kk += j;
                }
            }
        } else {
            let mut kk = n * (n + 1) / 2;
            if incx == 1 {
                for j in (1..=n).rev() {
                    let temp = x[j];
                    for i in (j + 1..=n).rev() {
                        x[i] += temp * ap[kk - n + i];
                    }
                    if nounit {
                        x[j] *= ap[kk - n + j];
                    }
                    kk -= n - j + 1;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let temp = x[jx];
                    let mut ix = kx;
                    for kidx in (kk - (n - (j + 1))..=kk).rev() {
                        x[ix] += temp * ap[kidx];
                        ix -= incx;
                    }
                    if nounit {
                        x[jx] *= ap[kk - n + j];
                    }
                    jx -= incx;
                    kk -= n - j + 1;
                }
            }
        }
    } else {
        // Form x := Aᵀ*x or x := Aᴴ*x.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };

        if uplo == Uplo::Upper {
            let mut kk = n * (n + 1) / 2;
            if incx == 1 {
                for j in (1..=n).rev() {
                    let mut temp = x[j];
                    if nounit {
                        temp *= ca(ap[kk]);
                    }
                    for i in (1..j).rev() {
                        temp += ca(ap[kk - j + i]) * x[i];
                    }
                    x[j] = temp;
                    kk -= j;
                }
            } else {
                let mut jx = kx + (n - 1) * incx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    let mut ix = jx;
                    if nounit {
                        temp *= ca(ap[kk]);
                    }
                    for kidx in (kk - j + 1..kk).rev() {
                        ix -= incx;
                        temp += ca(ap[kidx]) * x[ix];
                    }
                    x[jx] = temp;
                    jx -= incx;
                    kk -= j;
                }
            }
        } else {
            let mut kk = 1;
            if incx == 1 {
                for j in 1..=n {
                    let mut temp = x[j];
                    if nounit {
                        temp *= ca(ap[kk]);
                    }
                    for i in j + 1..=n {
                        temp += ca(ap[kk + i - j]) * x[i];
                    }
                    x[j] = temp;
                    kk += n - j + 1;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    let mut ix = jx;
                    if nounit {
                        temp *= ca(ap[kk]);
                    }
                    for kidx in kk + 1..=kk + n - j {
                        ix += incx;
                        temp += ca(ap[kidx]) * x[ix];
                    }
                    x[jx] = temp;
                    jx += incx;
                    kk += n - j + 1;
                }
            }
        }
    }

    Ok(())
}
