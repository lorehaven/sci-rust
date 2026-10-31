//! Symmetric / Hermitian matrix-matrix product: `symm` and `hemm`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! These routines perform one of the matrix-matrix operations
//!
//! ```text
//! C := alpha * A * B + beta * C,   or   C := alpha * B * A + beta * C,
//! ```
//!
//! where `alpha` and `beta` are scalars, `A` is a symmetric ([`ssymm`]/
//! [`dsymm`]/[`csymm`]/[`zsymm`]) or Hermitian ([`chemm`]/[`zhemm`]) matrix and
//! `B`, `C` are `m` by `n` matrices. `A` is `m` by `m` when it multiplies from
//! the left, `n` by `n` from the right; only the `uplo` triangle is referenced.
//!
//! The two forms share one kernel: the Hermitian variant conjugates the
//! reflected off-diagonal entries and takes only the real part of the diagonal.
//!
//! # Arguments
//! - `side`: Whether `A` is on the [`Side::Left`] or [`Side::Right`] of `B`.
//! - `uplo`: Which triangle of `A` is stored.
//! - `m`, `n`: The dimensions of `B` and `C`. Must be `>= 0`.
//! - `alpha`, `beta`: The scalars.
//! - `a`: The symmetric/Hermitian matrix, column-major; only `uplo` is read.
//! - `lda`: Leading dimension of `a`. At least `max(1, m)` (left) or `max(1, n)`.
//! - `b`: The `m` by `n` matrix `B`.
//! - `ldb`: Leading dimension of `b`. At least `max(1, m)`.
//! - `c`: The `m` by `n` matrix `C` (mutable). On exit, overwritten.
//! - `ldc`: Leading dimension of `c`. At least `max(1, m)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Side, Uplo};

/// Real Single Precision symmetric matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn ssymm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    b: &FortranArray<f32>,
    ldb: i32,
    beta: f32,
    c: &mut FortranArray<f32>,
    ldc: i32,
) -> Result<()> {
    symm(false, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Real Double Precision symmetric matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn dsymm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    b: &FortranArray<f64>,
    ldb: i32,
    beta: f64,
    c: &mut FortranArray<f64>,
    ldc: i32,
) -> Result<()> {
    symm(false, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Single Precision symmetric matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn csymm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    symm(false, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Double Precision symmetric matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn zsymm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    symm(false, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Single Precision Hermitian matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn chemm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    symm(true, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Double Precision Hermitian matrix-matrix product.
///
/// # Errors
///
/// This function validates its arguments.
#[allow(clippy::too_many_arguments)]
pub fn zhemm(
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    symm(true, side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Computes one entry `C(i,j)` of the left-side product `alpha*A*B + beta*C`,
/// also accumulating this row's contribution into the reflected entries.
#[allow(clippy::too_many_arguments)]
fn left_element<N: Number + Scalar>(
    hermitian: bool,
    i: i32,
    j: i32,
    m: i32,
    upper: bool,
    alpha: N,
    a: &FortranArray<N>,
    b: &FortranArray<N>,
    beta: N,
    c: &mut FortranArray<N>,
) {
    let off = |v: N| if hermitian { v.conjugate() } else { v };
    let diag = |v: N| {
        if hermitian {
            N::from_real(v.real_part())
        } else {
            v
        }
    };
    // Columns j of B/C and column i of A are contiguous over the referenced
    // rows, so the inner update is an element-wise AXPY into C plus a sequential
    // reduction into `temp2`; both keep the reference's order (bit-exact).
    let lda = a.get_shape()[0];
    let ldb = b.get_shape()[0];
    let ldc = c.get_shape()[0];
    let ii = (i - 1).unsigned_abs() as usize;
    let jj = (j - 1).unsigned_abs() as usize;
    let a_data = a.get_data();
    let b_data = b.get_data();
    let c_data = c.get_data_mut();

    let temp1 = alpha * b_data[ii + jj * ldb];
    let mut temp2 = N::zero();
    let (lo, hi) = if upper { (1, i - 1) } else { (i + 1, m) };
    if hi >= lo {
        let lo0 = (lo - 1).unsigned_abs() as usize;
        let cnt = (hi - lo + 1).unsigned_abs() as usize;
        let a_off = ii * lda + lo0;
        let b_off = jj * ldb + lo0;
        let c_off = jj * ldc + lo0;
        for ((ci, &ak), &bk) in c_data[c_off..c_off + cnt]
            .iter_mut()
            .zip(&a_data[a_off..a_off + cnt])
            .zip(&b_data[b_off..b_off + cnt])
        {
            *ci += temp1 * ak;
            temp2 += bk * off(ak);
        }
    }
    let diag_term = temp1 * diag(a_data[ii + ii * lda]);
    let cij = ii + jj * ldc;
    c_data[cij] = if beta == N::zero() {
        diag_term + alpha * temp2
    } else {
        beta * c_data[cij] + diag_term + alpha * temp2
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn symm<N: Number + Scalar>(
    hermitian: bool,
    side: Side,
    uplo: Uplo,
    m: i32,
    n: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    b: &FortranArray<N>,
    ldb: i32,
    beta: N,
    c: &mut FortranArray<N>,
    ldc: i32,
) -> Result<()> {
    let lside = side == Side::Left;
    let upper = uplo == Uplo::Upper;
    let nrowa = if lside { m } else { n };

    // Argument validation. SIDE and UPLO (arguments 1, 2) are unconstructible.
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(7, "LDA is too small for A"));
    }
    if ldb < 1.max(m) {
        return Err(LapackError::invalid_argument(
            9,
            "LDB must be at least max(1, M)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            12,
            "LDC must be at least max(1, M)",
        ));
    }

    // Quick return if possible.
    if m == 0 || n == 0 || (alpha == N::zero() && beta == N::one()) {
        return Ok(());
    }

    if alpha == N::zero() {
        for j in 1..=n {
            for i in 1..=m {
                c[(i, j)] = if beta == N::zero() {
                    N::zero()
                } else {
                    beta * c[(i, j)]
                };
            }
        }
        return Ok(());
    }

    // The reflected off-diagonal entry (conjugated for Hermitian) and the
    // diagonal (real part only for Hermitian).
    let off = |v: N| if hermitian { v.conjugate() } else { v };
    let diag = |v: N| {
        if hermitian {
            N::from_real(v.real_part())
        } else {
            v
        }
    };

    if lside {
        // Form C := alpha*A*B + beta*C. Upper walks rows ascending and
        // accumulates the reflected term from rows above; lower walks
        // descending and accumulates from rows below, matching the reference so
        // each C(i,j) is still holding its original value when beta-scaled.
        for j in 1..=n {
            if upper {
                for i in 1..=m {
                    left_element(hermitian, i, j, m, upper, alpha, a, b, beta, c);
                }
            } else {
                for i in (1..=m).rev() {
                    left_element(hermitian, i, j, m, upper, alpha, a, b, beta, c);
                }
            }
        }
    } else {
        // Form C := alpha*B*A + beta*C.
        for j in 1..=n {
            let temp1 = alpha * diag(a[(j, j)]);
            for i in 1..=m {
                c[(i, j)] = if beta == N::zero() {
                    temp1 * b[(i, j)]
                } else {
                    beta * c[(i, j)] + temp1 * b[(i, j)]
                };
            }
            for kk in 1..j {
                let t = if upper {
                    alpha * a[(kk, j)]
                } else {
                    alpha * off(a[(j, kk)])
                };
                for i in 1..=m {
                    c[(i, j)] += t * b[(i, kk)];
                }
            }
            for kk in j + 1..=n {
                let t = if upper {
                    alpha * off(a[(j, kk)])
                } else {
                    alpha * a[(kk, j)]
                };
                for i in 1..=m {
                    c[(i, j)] += t * b[(i, kk)];
                }
            }
        }
    }

    Ok(())
}
