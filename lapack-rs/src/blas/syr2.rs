//! Symmetric / Hermitian rank-2 update: `syr2` and `her2`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform the rank-2 update
//!
//! ```text
//! A := alpha*x*yᵀ + alpha*y*xᵀ + A,        (symmetric: ssyr2/dsyr2)
//! A := alpha*x*yᴴ + conj(alpha)*y*xᴴ + A,  (Hermitian: cher2/zher2)
//! ```
//!
//! where `alpha` is a scalar, `x` and `y` are `n`-element vectors and `A` is an
//! `n` by `n` symmetric or Hermitian matrix. Only the triangle named by `uplo`
//! is referenced. The Hermitian variant conjugates as shown and forces a real
//! diagonal (even on the skip branch). The two forms share one kernel.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored.
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`: The scalar.
//! - `x`, `y`: The vectors, of length `1 + (n - 1)*abs(inc)`.
//! - `incx`, `incy`: The increments. Must not be zero.
//! - `a`: The `n` by `n` matrix (mutable), column-major; only `uplo` referenced.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, n)`.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssyr2(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &impl AsMat<f32>,
    incx: i32,
    y: &impl AsMat<f32>,
    incy: i32,
    a: &mut impl AsMatMut<f32>,
    lda: i32,
) -> Result<()> {
    syr2(false, uplo, n, alpha, x, incx, y, incy, a, lda)
}

/// Real Double Precision symmetric rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsyr2(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &impl AsMat<f64>,
    incx: i32,
    y: &impl AsMat<f64>,
    incy: i32,
    a: &mut impl AsMatMut<f64>,
    lda: i32,
) -> Result<()> {
    syr2(false, uplo, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Single Precision Hermitian rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn cher2(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f32>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    lda: i32,
) -> Result<()> {
    syr2(true, uplo, n, alpha, x, incx, y, incy, a, lda)
}

/// Complex Double Precision Hermitian rank-2 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zher2(
    uplo: Uplo,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    y: &impl AsMat<num_core::complex::Complex<f64>>,
    incy: i32,
    a: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    lda: i32,
) -> Result<()> {
    syr2(true, uplo, n, alpha, x, incx, y, incy, a, lda)
}

fn real_diagonal<N: Scalar>(v: N) -> N {
    N::from_real(v.real_part())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn syr2<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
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
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
    }
    if incy == 0 {
        return Err(LapackError::invalid_argument(7, "INCY must not be zero"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDA must be at least max(1, N)",
        ));
    }

    if n == 0 || alpha == N::zero() {
        return Ok(());
    }

    if incx == 1 && incy == 1 {
        // Unit-stride fast path: column j of A, x and y are contiguous. The
        // update is two element-wise AXPYs, kept as two separate accumulations
        // (matching the reference's FP association); the `x,y != 0` guard and the
        // Hermitian real-diagonal handling are preserved.
        let ldau = lda.unsigned_abs() as usize;
        let nu = n.unsigned_abs() as usize;
        let x_data = x.get_data();
        let y_data = y.get_data();
        let a_data = a.get_data_mut();
        let two_temps = |jj: usize| -> (N, N) {
            if hermitian {
                (
                    alpha * y_data[jj].conjugate(),
                    (alpha * x_data[jj]).conjugate(),
                )
            } else {
                (alpha * y_data[jj], alpha * x_data[jj])
            }
        };
        if uplo == Uplo::Upper {
            for jj in 0..nu {
                let ja = jj * ldau;
                if x_data[jj] != N::zero() || y_data[jj] != N::zero() {
                    let (temp1, temp2) = two_temps(jj);
                    let iend = if hermitian { jj } else { jj + 1 };
                    for ((ai, &xi), &yi) in a_data[ja..ja + iend]
                        .iter_mut()
                        .zip(&x_data[..iend])
                        .zip(&y_data[..iend])
                    {
                        *ai += xi * temp1;
                        *ai += yi * temp2;
                    }
                    if hermitian {
                        let ajj = real_diagonal(a_data[ja + jj]);
                        a_data[ja + jj] =
                            ajj + real_diagonal(x_data[jj] * temp1 + y_data[jj] * temp2);
                    }
                } else if hermitian {
                    a_data[ja + jj] = real_diagonal(a_data[ja + jj]);
                }
            }
        } else {
            for jj in 0..nu {
                let ja = jj * ldau;
                if x_data[jj] != N::zero() || y_data[jj] != N::zero() {
                    let (temp1, temp2) = two_temps(jj);
                    let (start, diag_first) = if hermitian {
                        (ja + jj + 1, true)
                    } else {
                        (ja + jj, false)
                    };
                    if diag_first {
                        let ajj = real_diagonal(a_data[ja + jj]);
                        a_data[ja + jj] =
                            ajj + real_diagonal(x_data[jj] * temp1 + y_data[jj] * temp2);
                    }
                    let xoff = start - ja;
                    for ((ai, &xi), &yi) in a_data[start..ja + nu]
                        .iter_mut()
                        .zip(&x_data[xoff..nu])
                        .zip(&y_data[xoff..nu])
                    {
                        *ai += xi * temp1;
                        *ai += yi * temp2;
                    }
                } else if hermitian {
                    a_data[ja + jj] = real_diagonal(a_data[ja + jj]);
                }
            }
        }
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
                    a[(i, j)] += x[ix] * temp1;
                    a[(i, j)] += y[iy] * temp2;
                    ix += incx;
                    iy += incy;
                }
                if hermitian {
                    let ajj = real_diagonal(a[(j, j)]);
                    a[(j, j)] = ajj + real_diagonal(x[jx] * temp1 + y[jy] * temp2);
                }
            } else if hermitian {
                a[(j, j)] = real_diagonal(a[(j, j)]);
            }
            jx += incx;
            jy += incy;
        }
    } else {
        for j in 1..=n {
            if x[jx] != N::zero() || y[jy] != N::zero() {
                let (temp1, temp2) = temps(jx, jy);
                if hermitian {
                    let ajj = real_diagonal(a[(j, j)]);
                    a[(j, j)] = ajj + real_diagonal(x[jx] * temp1 + y[jy] * temp2);
                    let mut ix = jx;
                    let mut iy = jy;
                    for i in j + 1..=n {
                        ix += incx;
                        iy += incy;
                        a[(i, j)] += x[ix] * temp1;
                        a[(i, j)] += y[iy] * temp2;
                    }
                } else {
                    let mut ix = jx;
                    let mut iy = jy;
                    for i in j..=n {
                        a[(i, j)] += x[ix] * temp1;
                        a[(i, j)] += y[iy] * temp2;
                        ix += incx;
                        iy += incy;
                    }
                }
            } else if hermitian {
                a[(j, j)] = real_diagonal(a[(j, j)]);
            }
            jx += incx;
            jy += incy;
        }
    }

    Ok(())
}
