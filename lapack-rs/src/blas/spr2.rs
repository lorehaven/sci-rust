//! Symmetric / Hermitian packed rank-2 update: `spr2` and `hpr2`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform the rank-2 update
//!
//! ```text
//! A := alpha*x*yᵀ + alpha*y*xᵀ + A,        (symmetric: sspr2/dspr2)
//! A := alpha*x*yᴴ + conj(alpha)*y*xᴴ + A,  (Hermitian: chpr2/zhpr2)
//! ```
//!
//! where `A` is an `n` by `n` symmetric or Hermitian matrix in packed form.
//! The Hermitian variant conjugates as shown and forces a real diagonal (even
//! on the skip branch). The two forms share one kernel.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored.
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`: The scalar.
//! - `x`, `y`: The vectors, of length `1 + (n - 1)*abs(inc)`.
//! - `incx`, `incy`: The increments. Must not be zero.
//! - `ap`: The matrix (mutable), packed column by column.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric packed rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn sspr2(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &FortranArray<f32>,
    incx: i32,
    y: &FortranArray<f32>,
    incy: i32,
    ap: &mut FortranArray<f32>,
) -> Result<()> {
    spr2(false, uplo, n, alpha, x, incx, y, incy, ap)
}

/// Real Double Precision symmetric packed rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dspr2(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &FortranArray<f64>,
    incx: i32,
    y: &FortranArray<f64>,
    incy: i32,
    ap: &mut FortranArray<f64>,
) -> Result<()> {
    spr2(false, uplo, n, alpha, x, incx, y, incy, ap)
}

/// Complex Single Precision Hermitian packed rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn chpr2(
    uplo: Uplo,
    n: i32,
    alpha: num::complex::Complex<f32>,
    x: &FortranArray<num::complex::Complex<f32>>,
    incx: i32,
    y: &FortranArray<num::complex::Complex<f32>>,
    incy: i32,
    ap: &mut FortranArray<num::complex::Complex<f32>>,
) -> Result<()> {
    spr2(true, uplo, n, alpha, x, incx, y, incy, ap)
}

/// Complex Double Precision Hermitian packed rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zhpr2(
    uplo: Uplo,
    n: i32,
    alpha: num::complex::Complex<f64>,
    x: &FortranArray<num::complex::Complex<f64>>,
    incx: i32,
    y: &FortranArray<num::complex::Complex<f64>>,
    incy: i32,
    ap: &mut FortranArray<num::complex::Complex<f64>>,
) -> Result<()> {
    spr2(true, uplo, n, alpha, x, incx, y, incy, ap)
}

fn real_diagonal<N: Scalar>(v: N) -> N {
    N::from_real(v.real_part())
}

#[allow(clippy::too_many_arguments)]
fn spr2<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    alpha: N,
    x: &FortranArray<N>,
    incx: i32,
    y: &FortranArray<N>,
    incy: i32,
    ap: &mut FortranArray<N>,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(7, "INCY must not be zero"));
    }

    if n == 0 || alpha == N::zero() {
        return Ok(());
    }

    let kx = start_index(n, incx);
    let ky = start_index(n, incy);

    let temps = |jx: i32, jy: i32| {
        if hermitian {
            (alpha * y[jy].conjugate(), (alpha * x[jx]).conjugate())
        } else {
            (alpha * y[jy], alpha * x[jx])
        }
    };

    let mut kk = 1;
    let mut jx = kx;
    let mut jy = ky;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            if x[jx] != N::zero() || y[jy] != N::zero() {
                let (temp1, temp2) = temps(jx, jy);
                let mut ix = kx;
                let mut iy = ky;
                let iend = if hermitian { j - 1 } else { j };
                for i in 1..=iend {
                    ap[kk + i - 1] += x[ix] * temp1;
                    ap[kk + i - 1] += y[iy] * temp2;
                    ix += incx;
                    iy += incy;
                }
                if hermitian {
                    let d = real_diagonal(ap[kk + j - 1]);
                    ap[kk + j - 1] = d + real_diagonal(x[jx] * temp1 + y[jy] * temp2);
                }
            } else if hermitian {
                ap[kk + j - 1] = real_diagonal(ap[kk + j - 1]);
            }
            jx += incx;
            jy += incy;
            kk += j;
        }
    } else {
        for j in 1..=n {
            if x[jx] != N::zero() || y[jy] != N::zero() {
                let (temp1, temp2) = temps(jx, jy);
                if hermitian {
                    let d = real_diagonal(ap[kk]);
                    ap[kk] = d + real_diagonal(x[jx] * temp1 + y[jy] * temp2);
                    let mut ix = jx;
                    let mut iy = jy;
                    for i in j + 1..=n {
                        ix += incx;
                        iy += incy;
                        ap[kk + i - j] += x[ix] * temp1;
                        ap[kk + i - j] += y[iy] * temp2;
                    }
                } else {
                    let mut ix = jx;
                    let mut iy = jy;
                    for i in j..=n {
                        ap[kk + i - j] += x[ix] * temp1;
                        ap[kk + i - j] += y[iy] * temp2;
                        ix += incx;
                        iy += incy;
                    }
                }
            } else if hermitian {
                ap[kk] = real_diagonal(ap[kk]);
            }
            jx += incx;
            jy += incy;
            kk += n - j + 1;
        }
    }

    Ok(())
}
