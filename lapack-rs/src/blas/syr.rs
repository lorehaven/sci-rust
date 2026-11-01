//! Symmetric / Hermitian rank-1 update: `syr` and `her`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform the rank-1 update
//!
//! ```text
//! A := alpha * x * xᵀ + A,   (symmetric: ssyr/dsyr/csyr/zsyr)
//! A := alpha * x * xᴴ + A,   (Hermitian: cher/zher)
//! ```
//!
//! where `alpha` is a scalar, `x` is an `n`-element vector and `A` is an `n` by
//! `n` symmetric or Hermitian matrix. Only the triangle named by `uplo` is
//! referenced and updated.
//!
//! For the Hermitian variants `alpha` is real, the reflected term conjugates
//! `x`, and the imaginary part of the diagonal is forced to zero (a Hermitian
//! matrix has a real diagonal) — even when the corresponding `x` element is
//! zero. The two forms share one kernel.
//!
//! # Arguments
//! - `uplo`: Which triangle of `A` is stored, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `n`: The order of `A`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha` (real for `her`).
//! - `x`: The vector `x`, of length `1 + (n - 1) * abs(incx)`.
//! - `incx`: Increment between elements of `x`. Must not be zero.
//! - `a`: The `n` by `n` matrix (mutable), column-major; only the `uplo`
//!   triangle is referenced.
//! - `lda`: Leading dimension of `a`. Must be at least `max(1, n)`.
//!
//! # Notes
//! This is a Level 2 BLAS routine.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use super::start_index;
use crate::error::{LapackError, Result};
use crate::options::Uplo;

/// Real Single Precision symmetric rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssyr(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &FortranArray<f32>,
    incx: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
) -> Result<()> {
    syr(false, uplo, n, alpha, x, incx, a, lda)
}

/// Real Double Precision symmetric rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsyr(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &FortranArray<f64>,
    incx: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
) -> Result<()> {
    syr(false, uplo, n, alpha, x, incx, a, lda)
}

/// Complex Single Precision symmetric rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn csyr(
    uplo: Uplo,
    n: i32,
    alpha: Complex<f32>,
    x: &FortranArray<Complex<f32>>,
    incx: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
) -> Result<()> {
    syr(false, uplo, n, alpha, x, incx, a, lda)
}

/// Complex Double Precision symmetric rank-1 update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn zsyr(
    uplo: Uplo,
    n: i32,
    alpha: Complex<f64>,
    x: &FortranArray<Complex<f64>>,
    incx: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
) -> Result<()> {
    syr(false, uplo, n, alpha, x, incx, a, lda)
}

/// Complex Single Precision Hermitian rank-1 update (real `alpha`).
///
/// # Errors
///
/// This function validates its arguments.
pub fn cher(
    uplo: Uplo,
    n: i32,
    alpha: f32,
    x: &FortranArray<Complex<f32>>,
    incx: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
) -> Result<()> {
    syr(true, uplo, n, Complex::new(alpha, 0.0), x, incx, a, lda)
}

/// Complex Double Precision Hermitian rank-1 update (real `alpha`).
///
/// # Errors
///
/// This function validates its arguments.
pub fn zher(
    uplo: Uplo,
    n: i32,
    alpha: f64,
    x: &FortranArray<Complex<f64>>,
    incx: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
) -> Result<()> {
    syr(true, uplo, n, Complex::new(alpha, 0.0), x, incx, a, lda)
}

/// Forces the imaginary part of a diagonal entry to zero, as the Hermitian
/// variants require.
fn real_diagonal<N: Scalar>(v: N) -> N {
    N::from_real(v.real_part())
}

pub(crate) fn syr<N: Number + Scalar>(
    hermitian: bool,
    uplo: Uplo,
    n: i32,
    alpha: N,
    x: &impl AsMat<N>,
    incx: i32,
    a: &mut impl AsMatMut<N>,
    lda: i32,
) -> Result<()> {
    let x = &x.as_mat();
    let a = &mut a.as_mat_mut();
    // Argument validation. UPLO (argument 1) is unconstructible via the enum.
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if incx == 0 {
        return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, N)",
        ));
    }

    // Quick return if possible.
    if n == 0 || alpha == N::zero() {
        return Ok(());
    }

    if incx == 1 {
        // Unit-stride fast path: column j of A and x are contiguous, so the
        // rank-1 update is an element-wise AXPY. The `x != 0` guard (preserving
        // a stored `-0.0`) and the Hermitian real-diagonal handling are kept.
        let ldau = lda.unsigned_abs() as usize;
        let nu = n.unsigned_abs() as usize;
        let x_data = x.get_data();
        let a_data = a.get_data_mut();
        if uplo == Uplo::Upper {
            for jj in 0..nu {
                let ja = jj * ldau;
                if x_data[jj] != N::zero() {
                    let xj = x_data[jj];
                    let temp = if hermitian {
                        alpha * xj.conjugate()
                    } else {
                        alpha * xj
                    };
                    let iend = if hermitian { jj } else { jj + 1 };
                    for (ai, &xi) in a_data[ja..ja + iend].iter_mut().zip(&x_data[..iend]) {
                        *ai += xi * temp;
                    }
                    if hermitian {
                        let d = real_diagonal(a_data[ja + jj]);
                        a_data[ja + jj] = d + real_diagonal(xj * temp);
                    }
                } else if hermitian {
                    a_data[ja + jj] = real_diagonal(a_data[ja + jj]);
                }
            }
        } else {
            for jj in 0..nu {
                let ja = jj * ldau;
                if x_data[jj] != N::zero() {
                    let xj = x_data[jj];
                    let temp = if hermitian {
                        alpha * xj.conjugate()
                    } else {
                        alpha * xj
                    };
                    if hermitian {
                        let d = real_diagonal(a_data[ja + jj]);
                        a_data[ja + jj] = d + real_diagonal(temp * xj);
                        let s = ja + jj + 1;
                        for (ai, &xi) in a_data[s..ja + nu].iter_mut().zip(&x_data[jj + 1..nu]) {
                            *ai += xi * temp;
                        }
                    } else {
                        for (ai, &xi) in a_data[ja + jj..ja + nu].iter_mut().zip(&x_data[jj..nu]) {
                            *ai += xi * temp;
                        }
                    }
                } else if hermitian {
                    a_data[ja + jj] = real_diagonal(a_data[ja + jj]);
                }
            }
        }
        return Ok(());
    }

    let kx = start_index(n, incx);

    let mut jx = kx;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            // The reference guards on `x != 0` and skips the column, which
            // preserves a stored `-0.0` that `a + x*0` would flip.
            if x[jx] != N::zero() {
                let temp = if hermitian {
                    alpha * x[jx].conjugate()
                } else {
                    alpha * x[jx]
                };
                let mut ix = kx;
                let iend = if hermitian { j - 1 } else { j };
                for i in 1..=iend {
                    a[(i, j)] += x[ix] * temp;
                    ix += incx;
                }
                if hermitian {
                    let ajj = real_diagonal(a[(j, j)]);
                    a[(j, j)] = ajj + real_diagonal(x[jx] * temp);
                }
            } else if hermitian {
                a[(j, j)] = real_diagonal(a[(j, j)]);
            }
            jx += incx;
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
                    let ajj = real_diagonal(a[(j, j)]);
                    a[(j, j)] = ajj + real_diagonal(temp * x[jx]);
                    let mut ix = jx;
                    for i in j + 1..=n {
                        ix += incx;
                        a[(i, j)] += x[ix] * temp;
                    }
                } else {
                    let mut ix = jx;
                    for i in j..=n {
                        a[(i, j)] += x[ix] * temp;
                        ix += incx;
                    }
                }
            } else if hermitian {
                a[(j, j)] = real_diagonal(a[(j, j)]);
            }
            jx += incx;
        }
    }

    Ok(())
}
