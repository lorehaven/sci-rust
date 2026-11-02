//! Solves a triangular packed system with a single right-hand side.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tpsv` solves one of the systems of equations
//!
//! ```text
//! A * x = b,   or   Aᵀ * x = b,   or   Aᴴ * x = b,
//! ```
//!
//! where `b` and `x` are `n`-element vectors and `A` is an `n` by `n` unit or
//! non-unit, upper or lower triangular matrix supplied in packed form. No test
//! for singularity is included; the right-hand side `b` is overwritten with the
//! solution `x`.
//!
//! # Arguments
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `trans`: Which system to solve — `A`, `Aᵀ` or `Aᴴ`.
//! - `diag`: Whether `A` is [`Diag::Unit`] or [`Diag::NonUnit`].
//! - `n`: The order of the matrix `A`. Must be `>= 0`.
//! - `ap`: The triangular matrix `A`, packed column by column: for `Upper`,
//!   `A(i,j)` (`i <= j`) is at `ap[i + j*(j-1)/2]`; for `Lower`, `A(i,j)`
//!   (`i >= j`) is at `ap[i + (2n-j)*(j-1)/2]` (1-based).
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

/// Real Single Precision implementation of tpsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn stpsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<f32>,
    x: &mut FortranArray<f32>,
    incx: i32,
) -> Result<()> {
    tpsv(uplo, trans, diag, n, ap, x, incx)
}

/// Real Double Precision implementation of tpsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtpsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<f64>,
    x: &mut FortranArray<f64>,
    incx: i32,
) -> Result<()> {
    tpsv(uplo, trans, diag, n, ap, x, incx)
}

/// Complex Single Precision implementation of tpsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctpsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
) -> Result<()> {
    tpsv(uplo, trans, diag, n, ap, x, incx)
}

/// Complex Double Precision implementation of tpsv
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztpsv(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
) -> Result<()> {
    tpsv(uplo, trans, diag, n, ap, x, incx)
}

pub(crate) fn tpsv<N: Number + Scalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: i32,
    ap: &impl AsMat<N>,
    x: &mut FortranArray<N>,
    incx: i32,
) -> Result<()> {
    let ap = &ap.as_mat();
    // Argument validation. The reference also checks UPLO, TRANS and DIAG
    // (arguments 1, 2 and 3); those checks are absent because the enums make an
    // invalid option impossible to construct.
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
        // Form x := inv(A)*x.
        if uplo == Uplo::Upper {
            let mut kk = n * (n + 1) / 2;
            if incx == 1 {
                // Packed column j occupies ap[kk-j+1 ..= kk] contiguously, so the
                // inner AXPY into the head of x is a slice zip (bit-exact).
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                let mut kku = kk.unsigned_abs() as usize;
                for j in (1..=n).rev() {
                    let jj = (j - 1).unsigned_abs() as usize;
                    let ju = j.unsigned_abs() as usize;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(ap_data[kku - 1]);
                    }
                    let temp = x_data[jj];
                    let ap_head = &ap_data[kku - ju..kku - 1];
                    let (x_head, _) = x_data.split_at_mut(jj);
                    // descending, as the reference sweeps the column (see tpmv)
                    for (xi, &aik) in x_head.iter_mut().zip(ap_head).rev() {
                        *xi -= temp * aik;
                    }
                    kku -= ju;
                }
            } else {
                let mut jx = kx + (n - 1) * incx;
                for j in (1..=n).rev() {
                    if nounit {
                        x[jx] = x[jx].fortran_div(ap[kk]);
                    }
                    let temp = x[jx];
                    let mut ix = jx;
                    for kidx in (kk - j + 1..kk).rev() {
                        ix -= incx;
                        x[ix] -= temp * ap[kidx];
                    }
                    jx -= incx;
                    kk -= j;
                }
            }
        } else {
            let mut kk = 1;
            if incx == 1 {
                // Packed column j occupies ap[kk ..= kk+n-j] contiguously, so the
                // inner AXPY into the tail of x is a slice zip (bit-exact).
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                let mut kku = 1usize;
                for j in 1..=n {
                    let jj = (j - 1).unsigned_abs() as usize;
                    if nounit {
                        x_data[jj] = x_data[jj].fortran_div(ap_data[kku - 1]);
                    }
                    let temp = x_data[jj];
                    let cnt = (n - j).unsigned_abs() as usize;
                    let ap_tail = &ap_data[kku..kku + cnt];
                    let (_, x_tail) = x_data.split_at_mut(jj + 1);
                    for (xi, &aik) in x_tail.iter_mut().zip(ap_tail) {
                        *xi -= temp * aik;
                    }
                    kku += (n - j + 1).unsigned_abs() as usize;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    if nounit {
                        x[jx] = x[jx].fortran_div(ap[kk]);
                    }
                    let temp = x[jx];
                    let mut ix = jx;
                    for kidx in kk + 1..=kk + n - j {
                        ix += incx;
                        x[ix] -= temp * ap[kidx];
                    }
                    jx += incx;
                    kk += n - j + 1;
                }
            }
        }
    } else {
        // Form x := inv(Aᵀ)*x or x := inv(Aᴴ)*x.
        let noconj = trans == Trans::Transpose;
        let ca = |v: N| if noconj { v } else { v.conjugate() };

        if uplo == Uplo::Upper {
            let mut kk: i32 = 1;
            if incx == 1 {
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                for j in 1..=n {
                    let ju = j.unsigned_abs() as usize;
                    let kku = kk.unsigned_abs() as usize;
                    let (x_head, x_rest) = x_data.split_at_mut(ju - 1);
                    let mut temp = x_rest[0];
                    for (&aik, &xi) in ap_data[kku - 1..kku + ju - 2].iter().zip(x_head.iter()) {
                        temp -= ca(aik) * xi;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(ap_data[kku + ju - 2]));
                    }
                    x_rest[0] = temp;
                    kk += j;
                }
            } else {
                let mut jx = kx;
                for j in 1..=n {
                    let mut temp = x[jx];
                    let mut ix = kx;
                    for kidx in kk..=kk + j - 2 {
                        temp -= ca(ap[kidx]) * x[ix];
                        ix += incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(ap[kk + j - 1]));
                    }
                    x[jx] = temp;
                    jx += incx;
                    kk += j;
                }
            }
        } else {
            let mut kk = n * (n + 1) / 2;
            if incx == 1 {
                let ap_data = ap.get_data();
                let x_data = x.get_data_mut();
                for j in (1..=n).rev() {
                    let ju = j.unsigned_abs() as usize;
                    let nu = n.unsigned_abs() as usize;
                    let base = kk.unsigned_abs() as usize + ju - nu - 1;
                    let (x_lo, x_tail) = x_data.split_at_mut(ju);
                    let mut temp = x_lo[ju - 1];
                    for (&aik, &xi) in ap_data[base + 1..base + 1 + nu - ju]
                        .iter()
                        .zip(x_tail.iter())
                        .rev()
                    {
                        temp -= ca(aik) * xi;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(ap_data[base]));
                    }
                    x_lo[ju - 1] = temp;
                    kk -= n - j + 1;
                }
            } else {
                kx += (n - 1) * incx;
                let mut jx = kx;
                for j in (1..=n).rev() {
                    let mut temp = x[jx];
                    let mut ix = kx;
                    for kidx in (kk - (n - (j + 1))..=kk).rev() {
                        temp -= ca(ap[kidx]) * x[ix];
                        ix -= incx;
                    }
                    if nounit {
                        temp = temp.fortran_div(ca(ap[kk - n + j]));
                    }
                    x[jx] = temp;
                    jx -= incx;
                    kk -= n - j + 1;
                }
            }
        }
    }

    Ok(())
}
