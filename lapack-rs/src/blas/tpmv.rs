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
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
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
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    tpmv(uplo, trans, diag, n, ap, x, incx)
}

pub(crate) fn tpmv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &impl AsMat<N>,
    x: &mut FortranArray<N>,
    incx: i32,
) -> Result<()> {
    let ap = &ap.as_mat();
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
                // Packed column j occupies ap[kk ..= kk+j-1] contiguously; the
                // inner AXPY into the head of x is a slice zip (bit-exact).
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                let mut kku = 1usize;
                for j in 1..=n {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let temp = x_data[jj];
                    let ap_head = &ap_data[kku - 1..kku - 1 + jj];
                    let (x_head, x_rest) = x_data.split_at_mut(jj);
                    for (xi, &aik) in x_head.iter_mut().zip(ap_head) {
                        *xi += temp * aik;
                    }
                    if nounit {
                        x_rest[0] *= ap_data[kku - 1 + jj];
                    }
                    kku += j.unsigned_abs() as usize;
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
                // Packed column j occupies ap[kk-n+j ..= kk] contiguously; the
                // inner AXPY into the tail of x is a slice zip. The diagonal
                // scaling is hoisted before the split (it does not touch the
                // tail and uses the pre-read `temp`), so the result is unchanged.
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                let nu = n.unsigned_abs() as usize;
                let mut kku = (n * (n + 1) / 2).unsigned_abs() as usize;
                for j in (1..=n).rev() {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let ju = j.unsigned_abs() as usize;
                    let temp = x_data[jj];
                    if nounit {
                        x_data[jj] *= ap_data[kku - nu + ju - 1];
                    }
                    let ap_tail = &ap_data[kku - nu + ju..kku];
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    // Walk the column from its end, as the reference does: the whole matrix is then
                    // read as one descending stream, which the prefetcher follows (columns read
                    // upwards inside a descending sweep look like a random walk to it).
                    for (xi, &aik) in x_tail.iter_mut().zip(ap_tail).rev() {
                        *xi += temp * aik;
                    }
                    kku -= (n - j + 1).unsigned_abs() as usize;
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
            let mut kk: i32 = n * (n + 1) / 2;
            if incx == 1 {
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                for j in (1..=n).rev() {
                    let ju = j.unsigned_abs() as usize;
                    let kku = kk.unsigned_abs() as usize;
                    let (x_head, x_rest) = x_data.split_at_mut(ju - 1);
                    let mut temp = x_rest[0];
                    if nounit {
                        temp *= ca(ap_data[kku - 1]);
                    }
                    for (&aik, &xi) in ap_data[kku - ju..kku - 1].iter().zip(x_head.iter()).rev() {
                        temp += ca(aik) * xi;
                    }
                    x_rest[0] = temp;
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
            let mut kk: i32 = 1;
            if incx == 1 {
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                for j in 1..=n {
                    let (ju, nu) = (j.unsigned_abs() as usize, n.unsigned_abs() as usize);
                    let kku = kk.unsigned_abs() as usize;
                    let (x_lo, x_tail) = x_data.split_at_mut(ju);
                    let mut temp = x_lo[ju - 1];
                    if nounit {
                        temp *= ca(ap_data[kku - 1]);
                    }
                    for (&aik, &xi) in ap_data[kku..kku + nu - ju].iter().zip(x_tail.iter()) {
                        temp += ca(aik) * xi;
                    }
                    x_lo[ju - 1] = temp;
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
