//! Symmetric / Hermitian packed rank-1 update: `spr` and `hpr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform the rank-1 update
//!
//! ```text
//! A := alpha * x * xᵀ + A,   (symmetric: sspr/dspr/cspr/zspr)
//! A := alpha * x * xᴴ + A,   (Hermitian: chpr/zhpr, real alpha)
//! ```
//!
//! where `A` is an `n` by `n` symmetric or Hermitian matrix in packed form.
//! The Hermitian variant conjugates `x`, takes a real `alpha`, and forces a
//! real diagonal (even on the `x == 0` skip branch). The two forms share one
//! kernel.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored.
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`: The scalar (real for `hpr`).
//! - `x`: The vector, of length `1 + (n - 1)*abs(incx)`.
//! - `incx`: The increment. Must not be zero.
//! - `ap`: The matrix (mutable), packed column by column.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric packed rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn sspr(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &FortranArray<f32>,
    incx: i32,
    ap: &mut FortranArray<f32>,
) -> Result<()> {
    spr(false, uplo, n, alpha, x, incx, ap)
}

/// Real Double Precision symmetric packed rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dspr(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &FortranArray<f64>,
    incx: i32,
    ap: &mut FortranArray<f64>,
) -> Result<()> {
    spr(false, uplo, n, alpha, x, incx, ap)
}

/// Complex Single Precision symmetric packed rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn cspr(
    uplo: Uplo,
    n: i32,
    alpha: Complex<f32>,
    x: &FortranArray<Complex<f32>>,
    incx: i32,
    ap: &mut FortranArray<Complex<f32>>,
) -> Result<()> {
    spr(false, uplo, n, alpha, x, incx, ap)
}

/// Complex Double Precision symmetric packed rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zspr(
    uplo: Uplo,
    n: i32,
    alpha: Complex<f64>,
    x: &FortranArray<Complex<f64>>,
    incx: i32,
    ap: &mut FortranArray<Complex<f64>>,
) -> Result<()> {
    spr(false, uplo, n, alpha, x, incx, ap)
}

/// Complex Single Precision Hermitian packed rank-1 update (real `alpha`).
///
/// # Errors
///
/// This function validates its arguments.
pub fn chpr(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &FortranArray<Complex<f32>>,
    incx: i32,
    ap: &mut FortranArray<Complex<f32>>,
) -> Result<()> {
    spr(true, uplo, n, Complex::new(alpha, 0.0), x, incx, ap)
}

/// Complex Double Precision Hermitian packed rank-1 update (real `alpha`).
///
/// # Errors
///
/// This function validates its arguments.
pub fn zhpr(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &FortranArray<Complex<f64>>,
    incx: i32,
    ap: &mut FortranArray<Complex<f64>>,
) -> Result<()> {
    spr(true, uplo, n, Complex::new(alpha, 0.0), x, incx, ap)
}

fn real_diagonal<N: Scalar>(v: N) -> N {
    N::from_real(v.real_part())
}

pub(crate) fn spr<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    alpha: N,
    x: &FortranArray<N>,
    incx: i32,
    ap: &mut impl AsMatMut<N>,
) -> Result<()> {
    let ap = &mut ap.as_mat_mut();
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
    }

    if n == 0 || alpha == N::zero() {
        return Ok(());
    }

    if incx == 1 {
        // Unit-stride fast path: packed column j is contiguous, so the rank-1
        // update is an element-wise AXPY. Guard and Hermitian diagonal kept.
        let nu = n.unsigned_abs() as usize;
        let x_data = x.get_data();
        let ap_data = ap.get_data_mut();
        let mut kku = 1usize;
        if uplo == Uplo::Upper {
            for jj in 0..nu {
                let d_idx = kku - 1 + jj;
                if x_data[jj] != N::zero() {
                    let xj = x_data[jj];
                    let temp = if hermitian {
                        alpha * xj.conjugate()
                    } else {
                        alpha * xj
                    };
                    let iend = if hermitian { jj } else { jj + 1 };
                    for (ai, &xi) in ap_data[kku - 1..kku - 1 + iend]
                        .iter_mut()
                        .zip(&x_data[..iend])
                    {
                        *ai += xi * temp;
                    }
                    if hermitian {
                        let d = real_diagonal(ap_data[d_idx]);
                        ap_data[d_idx] = d + real_diagonal(xj * temp);
                    }
                } else if hermitian {
                    ap_data[d_idx] = real_diagonal(ap_data[d_idx]);
                }
                kku += jj + 1;
            }
        } else {
            for jj in 0..nu {
                if x_data[jj] != N::zero() {
                    let xj = x_data[jj];
                    let temp = if hermitian {
                        alpha * xj.conjugate()
                    } else {
                        alpha * xj
                    };
                    if hermitian {
                        let d = real_diagonal(ap_data[kku - 1]);
                        ap_data[kku - 1] = d + real_diagonal(temp * xj);
                        let cnt = nu - jj - 1;
                        for (ai, &xi) in ap_data[kku..kku + cnt].iter_mut().zip(&x_data[jj + 1..nu])
                        {
                            *ai += xi * temp;
                        }
                    } else {
                        let cnt = nu - jj;
                        for (ai, &xi) in ap_data[kku - 1..kku - 1 + cnt]
                            .iter_mut()
                            .zip(&x_data[jj..nu])
                        {
                            *ai += xi * temp;
                        }
                    }
                } else if hermitian {
                    ap_data[kku - 1] = real_diagonal(ap_data[kku - 1]);
                }
                kku += nu - jj;
            }
        }
        return Ok(());
    }

    let kx = start_index(n, incx);

    let mut kk = 1;
    let mut jx = kx;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            if x[jx] != N::zero() {
                let temp = if hermitian {
                    alpha * x[jx].conjugate()
                } else {
                    alpha * x[jx]
                };
                let mut ix = kx;
                let iend = if hermitian { j - 1 } else { j };
                for i in 1..=iend {
                    ap[kk + i - 1] += x[ix] * temp;
                    ix += incx;
                }
                if hermitian {
                    let d = real_diagonal(ap[kk + j - 1]);
                    ap[kk + j - 1] = d + real_diagonal(x[jx] * temp);
                }
            } else if hermitian {
                ap[kk + j - 1] = real_diagonal(ap[kk + j - 1]);
            }
            jx += incx;
            kk += j;
        }
    } else {
        for j in 1..=n {
            if x[jx] != N::zero() {
                let temp = if hermitian {
                    alpha * x[jx].conjugate()
                } else {
                    alpha * x[jx]
                };
                if hermitian {
                    let d = real_diagonal(ap[kk]);
                    ap[kk] = d + real_diagonal(temp * x[jx]);
                    let mut ix = jx;
                    for i in j + 1..=n {
                        ix += incx;
                        ap[kk + i - j] += x[ix] * temp;
                    }
                } else {
                    let mut ix = jx;
                    for i in j..=n {
                        ap[kk + i - j] += x[ix] * temp;
                        ix += incx;
                    }
                }
            } else if hermitian {
                ap[kk] = real_diagonal(ap[kk]);
            }
            jx += incx;
            kk += n - j + 1;
        }
    }

    Ok(())
}
