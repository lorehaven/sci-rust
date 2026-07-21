//! Performs a triangular matrix-matrix multiplication.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trmm` performs one of the matrix-matrix operations
//!
//! ```text
//! B := alpha * op(A) * B,   or   B := alpha * B * op(A),
//! ```
//!
//! where `alpha` is a scalar, `B` is an `m` by `n` matrix, `A` is a unit or
//! non-unit, upper or lower triangular matrix and `op(A)` is one of `A`, `Aᵀ`
//! or `Aᴴ`.
//!
//! # Arguments
//! - `side`: Whether `op(A)` multiplies `B` from the [`Side::Left`]
//!   (`B := alpha*op(A)*B`) or the [`Side::Right`] (`B := alpha*B*op(A)`).
//! - `uplo`: Whether `A` is [`Uplo::Upper`] or [`Uplo::Lower`] triangular.
//! - `transa`: The form of `op(A)` — `A`, `Aᵀ` or `Aᴴ`.
//! - `diag`: Whether `A` is [`Diag::Unit`] or [`Diag::NonUnit`].
//! - `m`: The number of rows of `B`. Must be `>= 0`.
//! - `n`: The number of columns of `B`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`. When zero, `B` is set to zero and `A` is not
//!   referenced.
//! - `a`: The triangular matrix `A`, of order `m` when `side` is [`Side::Left`]
//!   and order `n` when [`Side::Right`], column-major.
//! - `lda`: Leading dimension of `a`. At least `max(1, m)` for [`Side::Left`],
//!   `max(1, n)` for [`Side::Right`].
//! - `b`: The `m` by `n` matrix `B` (mutable). On exit, overwritten by the
//!   transformed matrix.
//! - `ldb`: Leading dimension of `b`. Must be at least `max(1, m)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Side, Trans, Uplo};

/// Real Single Precision implementation of trmm
///
/// # Errors
///
/// This function validates its arguments.
pub fn strmm(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: f32,
    a: &FortranArray<f32>,
    lda: i32,
    b: &mut FortranArray<f32>,
    ldb: i32,
) -> Result<()> {
    trmm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Real Double Precision implementation of trmm
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtrmm(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: f64,
    a: &FortranArray<f64>,
    lda: i32,
    b: &mut FortranArray<f64>,
    ldb: i32,
) -> Result<()> {
    trmm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Complex Single Precision implementation of trmm
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctrmm(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: num::complex::Complex<f32>,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    b: &mut FortranArray<num::complex::Complex<f32>>,
    ldb: i32,
) -> Result<()> {
    trmm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Complex Double Precision implementation of trmm
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztrmm(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: num::complex::Complex<f64>,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    b: &mut FortranArray<num::complex::Complex<f64>>,
    ldb: i32,
) -> Result<()> {
    trmm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

fn trmm<N: Number + Scalar>(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: N,
    a: &FortranArray<N>,
    lda: i32,
    b: &mut FortranArray<N>,
    ldb: i32,
) -> Result<()> {
    let lside = side == Side::Left;
    let upper = uplo == Uplo::Upper;
    let nounit = diag == Diag::NonUnit;
    // TRANS = 'T' transposes; TRANS = 'C' conjugate-transposes. For real
    // element types conjugation is the identity, so the two coincide.
    let noconj = transa == Trans::Transpose;
    let nrowa = if lside { m } else { n };

    // Argument validation. The reference also checks SIDE, UPLO, TRANSA and
    // DIAG (arguments 1-4); those checks are absent because the enums make an
    // invalid option impossible to construct. Positions of the remaining checks
    // still match the reference, so `info()` lines up.
    if m < 0 {
        return Err(LapackError::invalid_argument(5, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(6, "N must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(9, "LDA is too small for A"));
    }
    if ldb < 1.max(m) {
        return Err(LapackError::invalid_argument(
            11,
            "LDB must be at least max(1, M)",
        ));
    }

    // Quick return if possible.
    if m == 0 || n == 0 {
        return Ok(());
    }

    // When alpha is zero the product is skipped entirely and B is cleared.
    if alpha == N::zero() {
        for j in 1..=n {
            for i in 1..=m {
                b[(i, j)] = N::zero();
            }
        }
        return Ok(());
    }

    let ca = |v: N| if noconj { v } else { v.conjugate() };

    if lside {
        if transa == Trans::NoTranspose {
            // Form B := alpha*A*B.
            if upper {
                for j in 1..=n {
                    for k in 1..=m {
                        let mut temp = alpha * b[(k, j)];
                        for i in 1..k {
                            b[(i, j)] += temp * a[(i, k)];
                        }
                        if nounit {
                            temp *= a[(k, k)];
                        }
                        b[(k, j)] = temp;
                    }
                }
            } else {
                for j in 1..=n {
                    for k in (1..=m).rev() {
                        let temp = alpha * b[(k, j)];
                        b[(k, j)] = temp;
                        if nounit {
                            b[(k, j)] *= a[(k, k)];
                        }
                        for i in k + 1..=m {
                            b[(i, j)] += temp * a[(i, k)];
                        }
                    }
                }
            }
        } else {
            // Form B := alpha*op(A)*B.
            if upper {
                for j in 1..=n {
                    for i in (1..=m).rev() {
                        let mut temp = b[(i, j)];
                        if nounit {
                            temp *= ca(a[(i, i)]);
                        }
                        for k in 1..i {
                            temp += ca(a[(k, i)]) * b[(k, j)];
                        }
                        b[(i, j)] = alpha * temp;
                    }
                }
            } else {
                for j in 1..=n {
                    for i in 1..=m {
                        let mut temp = b[(i, j)];
                        if nounit {
                            temp *= ca(a[(i, i)]);
                        }
                        for k in i + 1..=m {
                            temp += ca(a[(k, i)]) * b[(k, j)];
                        }
                        b[(i, j)] = alpha * temp;
                    }
                }
            }
        }
    } else {
        if transa == Trans::NoTranspose {
            // Form B := alpha*B*A.
            if upper {
                for j in (1..=n).rev() {
                    let mut temp = alpha;
                    if nounit {
                        temp *= a[(j, j)];
                    }
                    for i in 1..=m {
                        b[(i, j)] = temp * b[(i, j)];
                    }
                    for k in 1..j {
                        let temp = alpha * a[(k, j)];
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] += temp * bik;
                        }
                    }
                }
            } else {
                for j in 1..=n {
                    let mut temp = alpha;
                    if nounit {
                        temp *= a[(j, j)];
                    }
                    for i in 1..=m {
                        b[(i, j)] = temp * b[(i, j)];
                    }
                    for k in j + 1..=n {
                        let temp = alpha * a[(k, j)];
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] += temp * bik;
                        }
                    }
                }
            }
        } else {
            // Form B := alpha*B*op(A).
            if upper {
                for k in 1..=n {
                    for j in 1..k {
                        let temp = alpha * ca(a[(j, k)]);
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] += temp * bik;
                        }
                    }
                    let mut temp = alpha;
                    if nounit {
                        temp *= ca(a[(k, k)]);
                    }
                    if temp != N::one() {
                        for i in 1..=m {
                            b[(i, k)] = temp * b[(i, k)];
                        }
                    }
                }
            } else {
                for k in (1..=n).rev() {
                    for j in k + 1..=n {
                        let temp = alpha * ca(a[(j, k)]);
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] += temp * bik;
                        }
                    }
                    let mut temp = alpha;
                    if nounit {
                        temp *= ca(a[(k, k)]);
                    }
                    if temp != N::one() {
                        for i in 1..=m {
                            b[(i, k)] = temp * b[(i, k)];
                        }
                    }
                }
            }
        }
    }

    Ok(())
}
