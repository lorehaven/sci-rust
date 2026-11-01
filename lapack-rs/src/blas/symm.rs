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

/// Computes entry `C(i, j)` of the left-side product `alpha*A*B + beta*C` for
/// `W` columns `j` at once, accumulating row `i`'s contribution into the
/// reflected entries. The `W` columns are independent, so their sequential
/// reductions run side by side; each keeps the reference's order.
#[allow(clippy::too_many_arguments)]
fn left_cols<N: Number + Scalar, const W: usize>(
    hermitian: bool,
    i: usize,
    m: usize,
    upper: bool,
    alpha: N,
    a_col: &[N],
    b_cols: [&[N]; W],
    beta: N,
    c_cols: &mut [&mut [N]; W],
) {
    let off = |v: N| if hermitian { v.conjugate() } else { v };
    let aii = if hermitian {
        N::from_real(a_col[i].real_part())
    } else {
        a_col[i]
    };
    let mut temp1 = [N::zero(); W];
    for (t, b) in temp1.iter_mut().zip(&b_cols) {
        *t = alpha * b[i];
    }
    let mut temp2 = [N::zero(); W];
    let (lo, hi) = if upper { (0, i) } else { (i + 1, m) };
    for k in lo..hi {
        let ak = a_col[k];
        let oak = off(ak);
        for w in 0..W {
            c_cols[w][k] += temp1[w] * ak;
            temp2[w] += b_cols[w][k] * oak;
        }
    }
    for w in 0..W {
        let diag_term = temp1[w] * aii;
        let c = &mut c_cols[w][i];
        *c = if beta == N::zero() {
            diag_term + alpha * temp2[w]
        } else {
            beta * *c + diag_term + alpha * temp2[w]
        };
    }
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
        let (mu, nu) = (m.unsigned_abs() as usize, n.unsigned_abs() as usize);
        let (lda_s, ldb_s, ldc_s) = (a.get_shape()[0], b.get_shape()[0], c.get_shape()[0]);
        let a_data = a.get_data();
        let b_data = b.get_data();
        let c_data = c.get_data_mut();
        let mut j = 0;
        while j + 4 <= nu {
            let g = &mut c_data[j * ldc_s..];
            let (c0, r) = g.split_at_mut(ldc_s);
            let (c1, r) = r.split_at_mut(ldc_s);
            let (c2, c3) = r.split_at_mut(ldc_s);
            let mut cols = [&mut c0[..mu], &mut c1[..mu], &mut c2[..mu], &mut c3[..mu]];
            let bcols: [&[N]; 4] = core::array::from_fn(|w| &b_data[(j + w) * ldb_s..][..mu]);
            for step in 0..mu {
                let i = if upper { step } else { mu - 1 - step };
                let a_col = &a_data[i * lda_s..][..mu];
                left_cols(
                    hermitian, i, mu, upper, alpha, a_col, bcols, beta, &mut cols,
                );
            }
            j += 4;
        }
        while j < nu {
            let mut cols = [&mut c_data[j * ldc_s..][..mu]];
            let bcols = [&b_data[j * ldb_s..][..mu]];
            for step in 0..mu {
                let i = if upper { step } else { mu - 1 - step };
                let a_col = &a_data[i * lda_s..][..mu];
                left_cols(
                    hermitian, i, mu, upper, alpha, a_col, bcols, beta, &mut cols,
                );
            }
            j += 1;
        }
    } else {
        // Form C := alpha*B*A + beta*C. Whole columns of C and B are updated
        // element-wise.
        let (mu, ldb_s, ldc_s) = (
            m.unsigned_abs() as usize,
            b.get_shape()[0],
            c.get_shape()[0],
        );
        for j in 1..=n {
            let ju = (j - 1).unsigned_abs() as usize;
            let temp1 = alpha * diag(a[(j, j)]);
            {
                let b_col = &b.get_data()[ju * ldb_s..][..mu];
                let c_col = &mut c.get_data_mut()[ju * ldc_s..][..mu];
                if beta == N::zero() {
                    for (ci, &bi) in c_col.iter_mut().zip(b_col) {
                        *ci = temp1 * bi;
                    }
                } else {
                    for (ci, &bi) in c_col.iter_mut().zip(b_col) {
                        *ci = beta * *ci + temp1 * bi;
                    }
                }
            }
            for kk in (1..j).chain(j + 1..=n) {
                let t = if kk < j {
                    if upper {
                        alpha * a[(kk, j)]
                    } else {
                        alpha * off(a[(j, kk)])
                    }
                } else if upper {
                    alpha * off(a[(j, kk)])
                } else {
                    alpha * a[(kk, j)]
                };
                let ku = (kk - 1).unsigned_abs() as usize;
                let b_col = &b.get_data()[ku * ldb_s..][..mu];
                let c_col = &mut c.get_data_mut()[ju * ldc_s..][..mu];
                for (ci, &bi) in c_col.iter_mut().zip(b_col) {
                    *ci += t * bi;
                }
            }
        }
    }

    Ok(())
}
