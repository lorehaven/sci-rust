//! Symmetric rank-k update: `syrk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `syrk` performs one of the symmetric rank-k operations
//!
//! ```text
//! C := alpha * A * Aᵀ + beta * C,   or   C := alpha * Aᵀ * A + beta * C,
//! ```
//!
//! where `alpha` and `beta` are scalars, `C` is an `n` by `n` symmetric matrix
//! and `A` is `n` by `k` (first form) or `k` by `n` (second form). Only the
//! triangle named by `uplo` is referenced and updated.
//!
//! # Arguments
//! - `uplo`: Which triangle of `C` is written, [`Uplo::Upper`] or [`Uplo::Lower`].
//! - `trans`: [`Trans::NoTranspose`] for `A*Aᵀ`, otherwise `Aᵀ*A`. For the
//!   complex variants [`Trans::ConjugateTranspose`] is rejected (a symmetric —
//!   not Hermitian — update is not defined for it); for the real variants it is
//!   accepted and behaves as [`Trans::Transpose`].
//! - `n`: The order of `C`. Must be `>= 0`.
//! - `k`: The inner dimension (columns of `A` for `N`, rows otherwise). `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `a`: The matrix `A`, column-major.
//! - `lda`: Leading dimension of `a`. At least `max(1, n)` for `N`, else
//!   `max(1, k)`.
//! - `c`: The `n` by `n` symmetric matrix `C` (mutable); only the `uplo`
//!   triangle is referenced.
//! - `ldc`: Leading dimension of `c`. Must be at least `max(1, n)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// Real Single Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn ssyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    beta: f32,
    c: &mut FortranArray<f32>,
    ldc: i32,
) -> Result<()> {
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Real Double Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments.
pub fn dsyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    beta: f64,
    c: &mut FortranArray<f64>,
    ldc: i32,
) -> Result<()> {
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Complex Single Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`), as the reference does for the complex variant.
pub fn csyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num::complex::Complex<f32>,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    beta: num::complex::Complex<f32>,
    c: &mut FortranArray<num::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYRK",
        ));
    }
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Complex Double Precision symmetric rank-k update.
///
/// # Errors
///
/// This function validates its arguments. `trans = ConjugateTranspose` is
/// rejected (`INFO = -2`), as the reference does for the complex variant.
pub fn zsyrk(
    uplo: Uplo,
    trans: Trans,
    n: i32,
    k: i32,
    alpha: num::complex::Complex<f64>,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    beta: num::complex::Complex<f64>,
    c: &mut FortranArray<num::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    if trans == Trans::ConjugateTranspose {
        return Err(LapackError::invalid_argument(
            2,
            "TRANS must be N or T for complex SYRK",
        ));
    }
    syrk(
        trans == Trans::NoTranspose,
        uplo == Uplo::Upper,
        n,
        k,
        alpha,
        a,
        lda,
        beta,
        c,
        ldc,
    )
}

/// Scales the referenced part of column `j` of `C` by `beta`, matching the
/// reference: clear when zero, leave when one, scale otherwise. `lo..=hi` is
/// the row range (`1..=j` for upper, `j..=n` for lower).
fn scale_col<N: Number>(c: &mut FortranArray<N>, lo: i32, hi: i32, j: i32, beta: N) {
    if beta == N::zero() {
        for i in lo..=hi {
            c[(i, j)] = N::zero();
        }
    } else if beta != N::one() {
        for i in lo..=hi {
            c[(i, j)] = beta * c[(i, j)];
        }
    }
}

fn syrk<N: Number + Scalar>(
    nota: bool,
    upper: bool,
    n: i32,
    k: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    beta: N,
    c: &mut FortranArray<N>,
    ldc: i32,
) -> Result<()> {
    let nrowa = if nota { n } else { k };

    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(4, "K must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(7, "LDA is too small for A"));
    }
    if ldc < 1.max(n) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, N)",
        ));
    }

    // Quick return if possible.
    if n == 0 || ((alpha == N::zero() || k == 0) && beta == N::one()) {
        return Ok(());
    }

    // The row range of the referenced triangle in column j.
    let rng = |j: i32| if upper { (1, j) } else { (j, n) };

    if alpha == N::zero() {
        for j in 1..=n {
            let (lo, hi) = rng(j);
            if beta == N::zero() {
                for i in lo..=hi {
                    c[(i, j)] = N::zero();
                }
            } else {
                for i in lo..=hi {
                    c[(i, j)] = beta * c[(i, j)];
                }
            }
        }
        return Ok(());
    }

    if nota {
        // C := alpha*A*Aᵀ + beta*C.
        for j in 1..=n {
            let (lo, hi) = rng(j);
            scale_col(c, lo, hi, j, beta);
            for l in 1..=k {
                // Guard as the reference does: skipping preserves a stored
                // `-0.0` that `c + temp*0` would flip.
                if a[(j, l)] != N::zero() {
                    let temp = alpha * a[(j, l)];
                    for i in lo..=hi {
                        c[(i, j)] += temp * a[(i, l)];
                    }
                }
            }
        }
    } else {
        // C := alpha*Aᵀ*A + beta*C.
        for j in 1..=n {
            let (lo, hi) = rng(j);
            for i in lo..=hi {
                let mut temp = N::zero();
                for l in 1..=k {
                    temp += a[(l, i)] * a[(l, j)];
                }
                c[(i, j)] = if beta == N::zero() {
                    alpha * temp
                } else {
                    alpha * temp + beta * c[(i, j)]
                };
            }
        }
    }

    Ok(())
}
