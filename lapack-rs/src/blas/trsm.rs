//! Solves a triangular system with multiple right-hand sides.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsm` solves one of the matrix equations
//!
//! ```text
//! op(A) * X = alpha * B,   or   X * op(A) = alpha * B,
//! ```
//!
//! where `alpha` is a scalar, `X` and `B` are `m` by `n` matrices, `A` is a
//! unit or non-unit, upper or lower triangular matrix and `op(A)` is one of
//! `A`, `Aᵀ` or `Aᴴ`. The matrix `X` is overwritten on `B`.
//!
//! # Arguments
//! - `side`: Whether `op(A)` appears on the [`Side::Left`] (`op(A)*X = alpha*B`)
//!   or the [`Side::Right`] (`X*op(A) = alpha*B`).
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
//! - `b`: On entry the `m` by `n` right-hand side `B` (mutable); on exit the
//!   solution `X`.
//! - `ldb`: Leading dimension of `b`. Must be at least `max(1, m)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine. Every division goes through
//! [`Scalar::fortran_div`] so the complex solves match the reference's
//! (libgcc) complex divide bit for bit.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Side, Trans, Uplo};

/// Real Single Precision implementation of trsm
///
/// # Errors
///
/// This function validates its arguments.
pub fn strsm(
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
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Real Double Precision implementation of trsm
///
/// # Errors
///
/// This function validates its arguments.
pub fn dtrsm(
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
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Complex Single Precision implementation of trsm
///
/// # Errors
///
/// This function validates its arguments.
pub fn ctrsm(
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
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Complex Double Precision implementation of trsm
///
/// # Errors
///
/// This function validates its arguments.
pub fn ztrsm(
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
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

pub(crate) fn trsm<N: Number + Scalar>(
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

    // When alpha is zero the solve is skipped entirely and B is cleared.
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
            // Form B := alpha*inv(A)*B. Column j of B and column k of A are
            // contiguous, so the back/forward-substitution update is an
            // element-wise AXPY the optimiser vectorises. The pivot element
            // `b[k,j]` is read out before the tail is written (split borrow), and
            // every operation keeps the reference's order, so the result is
            // bit-for-bit identical.
            let (mu, ldau, ldbu) = (
                m.unsigned_abs() as usize,
                lda.unsigned_abs() as usize,
                ldb.unsigned_abs() as usize,
            );
            let a_data = a.get_data();
            let b_data = b.get_data_mut();
            if upper {
                for j in 1..=n {
                    let jb = (j - 1).unsigned_abs() as usize * ldbu;
                    let b_col = &mut b_data[jb..jb + mu];
                    for bi in b_col.iter_mut() {
                        *bi = alpha * *bi;
                    }
                    for kk in (0..mu).rev() {
                        let ka = kk * ldau;
                        if nounit {
                            b_col[kk] = b_col[kk].fortran_div(a_data[ka + kk]);
                        }
                        let bkj = b_col[kk];
                        let b_head = &mut b_col[..kk];
                        let a_head = &a_data[ka..ka + kk];
                        for (bi, &aik) in b_head.iter_mut().zip(a_head) {
                            *bi -= bkj * aik;
                        }
                    }
                }
            } else {
                for j in 1..=n {
                    let jb = (j - 1).unsigned_abs() as usize * ldbu;
                    let b_col = &mut b_data[jb..jb + mu];
                    for bi in b_col.iter_mut() {
                        *bi = alpha * *bi;
                    }
                    for kk in 0..mu {
                        let ka = kk * ldau;
                        if nounit {
                            b_col[kk] = b_col[kk].fortran_div(a_data[ka + kk]);
                        }
                        let bkj = b_col[kk];
                        let b_tail = &mut b_col[kk + 1..];
                        let a_tail = &a_data[ka + kk + 1..ka + mu];
                        for (bi, &aik) in b_tail.iter_mut().zip(a_tail) {
                            *bi -= bkj * aik;
                        }
                    }
                }
            }
        } else {
            // Form B := alpha*inv(op(A))*B.
            if upper {
                for j in 1..=n {
                    for i in 1..=m {
                        let mut temp = alpha * b[(i, j)];
                        for k in 1..i {
                            temp -= ca(a[(k, i)]) * b[(k, j)];
                        }
                        if nounit {
                            temp = temp.fortran_div(ca(a[(i, i)]));
                        }
                        b[(i, j)] = temp;
                    }
                }
            } else {
                for j in 1..=n {
                    for i in (1..=m).rev() {
                        let mut temp = alpha * b[(i, j)];
                        for k in i + 1..=m {
                            temp -= ca(a[(k, i)]) * b[(k, j)];
                        }
                        if nounit {
                            temp = temp.fortran_div(ca(a[(i, i)]));
                        }
                        b[(i, j)] = temp;
                    }
                }
            }
        }
    } else {
        if transa == Trans::NoTranspose {
            // Form B := alpha*B*inv(A).
            if upper {
                for j in 1..=n {
                    for i in 1..=m {
                        b[(i, j)] = alpha * b[(i, j)];
                    }
                    for k in 1..j {
                        let akj = a[(k, j)];
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] -= akj * bik;
                        }
                    }
                    if nounit {
                        let ajj = a[(j, j)];
                        for i in 1..=m {
                            b[(i, j)] = b[(i, j)].fortran_div(ajj);
                        }
                    }
                }
            } else {
                for j in (1..=n).rev() {
                    for i in 1..=m {
                        b[(i, j)] = alpha * b[(i, j)];
                    }
                    for k in j + 1..=n {
                        let akj = a[(k, j)];
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] -= akj * bik;
                        }
                    }
                    if nounit {
                        let ajj = a[(j, j)];
                        for i in 1..=m {
                            b[(i, j)] = b[(i, j)].fortran_div(ajj);
                        }
                    }
                }
            }
        } else {
            // Form B := alpha*B*inv(op(A)).
            if upper {
                for k in (1..=n).rev() {
                    if nounit {
                        let akk = ca(a[(k, k)]);
                        for i in 1..=m {
                            b[(i, k)] = b[(i, k)].fortran_div(akk);
                        }
                    }
                    for j in 1..k {
                        let temp = ca(a[(j, k)]);
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] -= temp * bik;
                        }
                    }
                    for i in 1..=m {
                        b[(i, k)] = alpha * b[(i, k)];
                    }
                }
            } else {
                for k in 1..=n {
                    if nounit {
                        let akk = ca(a[(k, k)]);
                        for i in 1..=m {
                            b[(i, k)] = b[(i, k)].fortran_div(akk);
                        }
                    }
                    for j in k + 1..=n {
                        let temp = ca(a[(j, k)]);
                        for i in 1..=m {
                            let bik = b[(i, k)];
                            b[(i, j)] -= temp * bik;
                        }
                    }
                    for i in 1..=m {
                        b[(i, k)] = alpha * b[(i, k)];
                    }
                }
            }
        }
    }

    Ok(())
}
