//! Rank-1 update of a general matrix: `ger`, `geru` and `gerc`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines all perform the rank-1 update
//!
//! ```text
//! A := alpha * x * yᵀ + A,   or   A := alpha * x * yᴴ + A,
//! ```
//!
//! where `alpha` is a scalar, `x` is an `m`-element vector, `y` is an
//! `n`-element vector and `A` is an `m` by `n` matrix.
//!
//! The three reference families differ only in whether `y` is conjugated:
//! - [`sger`]/[`dger`] — the real update `A := alpha*x*yᵀ + A`.
//! - [`cgeru`]/[`zgeru`] — the complex update using `yᵀ` (no conjugation).
//! - [`cgerc`]/[`zgerc`] — the complex update using `yᴴ` (conjugated `y`).
//!
//! They share a single generic kernel; conjugation is the identity for real
//! types, so `sger`/`dger` are just the non-conjugating kernel instantiated at
//! a real element type.
//!
//! # Arguments
//! - `m`: The number of rows of `A`. Must be `>= 0`.
//! - `n`: The number of columns of `A`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`.
//! - `x`: The vector `x`, of length `1 + (m - 1) * abs(incx)`.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//! - `y`: The vector `y`, of length `1 + (n - 1) * abs(incy)`.
//! - `incy`: Increment between elements of `y`. Must not be zero.
//! - `a`: The `m` by `n` matrix `A` (mutable). On exit, overwritten by the
//!   updated matrix.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, m)`.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};

/// Real Single Precision rank-1 update, `A := alpha*x*yᵀ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn sger(
    m: i32,
    n: i32,
    alpha: f32,
    x: &impl AsMat<f32>,
    incx: i32,
    y: &impl AsMat<f32>,
    incy: i32,
    a: &mut impl AsMatMut<f32>,
    lda: i32,
) -> Result<()> {
    ger(false, m, n, alpha, x, incx, y, incy, a, lda)
}

/// Real Double Precision rank-1 update, `A := alpha*x*yᵀ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dger(
    m: i32,
    n: i32,
    alpha: f64,
    x: &impl AsMat<f64>,
    incx: i32,
    y: &impl AsMat<f64>,
    incy: i32,
    a: &mut impl AsMatMut<f64>,
    lda: i32,
) -> Result<()> {
    ger(false, m, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Single Precision unconjugated rank-1 update, `A := alpha*x*yᵀ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgeru(
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f32>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
) -> Result<()> {
    ger(false, m, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Double Precision unconjugated rank-1 update, `A := alpha*x*yᵀ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgeru(
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f64>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
) -> Result<()> {
    ger(false, m, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Single Precision conjugated rank-1 update, `A := alpha*x*yᴴ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgerc(
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f32>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
) -> Result<()> {
    ger(true, m, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Double Precision conjugated rank-1 update, `A := alpha*x*yᴴ + A`.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgerc(
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f64>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
) -> Result<()> {
    ger(true, m, n, alpha, x, incx, y, incy, a, lda)
}

pub(crate) fn ger<N: Number + Scalar>(
    conj_y: bool,
    m: i32,
    n: i32,
    alpha: N,
    x: &impl AsMat<N>,
    incx: i32,
    y: &impl AsMat<N>,
    incy: i32,
    a: &mut impl AsMatMut<N>,
    lda: i32,
) -> Result<()> {
    let x = &x.as_mat();
    let y = &y.as_mat();
    let a = &mut a.as_mat_mut();
    ger_s(
        conj_y,
        m,
        n,
        alpha,
        x.get_data(),
        0,
        incx,
        y.get_data(),
        0,
        incy,
        a.get_data_mut(),
        0,
        lda,
    )
}

/// [`ger`] on slices: `x` starts at `xo`, `y` at `yo`, `a` at `ao` (leading dimension `lda`).
#[allow(clippy::too_many_arguments)]
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
pub(crate) fn ger_s<N: Number + Scalar>(
    conj_y: bool,
    m: i32,
    n: i32,
    alpha: N,
    xd: &[N],
    xo: usize,
    incx: i32,
    yd: &[N],
    yo: usize,
    incy: i32,
    ad: &mut [N],
    ao: usize,
    lda: i32,
) -> Result<()> {
    // Argument validation, matching the reference's argument numbering.
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(7, "INCY must not be zero"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            9,
            "LDA must be at least max(1, M)",
        ));
    }

    // Quick return if possible.
    if m == 0 || n == 0 || alpha == N::zero() {
        return Ok(());
    }

    if incx == 1 {
        // Unit-stride fast path: column j of A and x are contiguous, so the
        // rank-1 update is an element-wise AXPY the optimiser vectorises. The
        // `yd[yo + (jy - 1) as usize] != 0` guard (which preserves a stored `-0.0`) is kept.
        let mu = m.unsigned_abs() as usize;
        let ldau = lda.unsigned_abs() as usize;
        let x_data = &xd[xo..];
        let a_data = &mut ad[ao..];
        let mut jy = start_index(n, incy);
        for j in 1..=n {
            if yd[yo + (jy - 1) as usize] != N::zero() {
                let temp = if conj_y {
                    alpha * yd[yo + (jy - 1) as usize].conjugate()
                } else {
                    alpha * yd[yo + (jy - 1) as usize]
                };
                let ja = (j - 1).unsigned_abs() as usize * ldau;
                // `temp * xi` equals `xi * temp` bit for bit (both products and sums commute)
                super::dots::axpy_add(&mut a_data[ja..ja + mu], temp, &x_data[..mu]);
            }
            jy += incy;
        }
        return Ok(());
    }

    let mut jy = start_index(n, incy);
    let kx = start_index(m, incx);
    for j in 1..=n {
        // The reference guards on `Y(JY) != 0` and skips the column when it is
        // zero. This is *not* an optimisation that can be dropped: adding
        // `x*0` to a stored `-0.0` would flip it to `+0.0`, whereas skipping
        // leaves A(i,j) exactly as it was.
        if yd[yo + (jy - 1) as usize] != N::zero() {
            let temp = if conj_y {
                alpha * yd[yo + (jy - 1) as usize].conjugate()
            } else {
                alpha * yd[yo + (jy - 1) as usize]
            };
            let mut ix = kx;
            for i in 1..=m {
                ad[ao + (i - 1) as usize + (j - 1) as usize * lda.unsigned_abs() as usize] +=
                    xd[xo + (ix - 1) as usize] * temp;
                ix += incx;
            }
        }
        jy += incy;
    }

    Ok(())
}
