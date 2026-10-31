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
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &mut FortranArray<num_core::complex::Complex<f32>>,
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
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldb: i32,
) -> Result<()> {
    trmm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// `B(:, dst) += temp * B(:, src)` over the first `m` rows (`dst != src`).
#[allow(clippy::cast_sign_loss)]
fn axpy_cols<N: Number>(b: &mut [N], ld: usize, m: usize, dst: usize, src: usize, temp: N) {
    let (d, s): (&mut [N], &[N]) = if dst < src {
        let (lo, hi) = b.split_at_mut(src * ld);
        (&mut lo[dst * ld..dst * ld + m], &hi[..m])
    } else {
        let (lo, hi) = b.split_at_mut(dst * ld);
        (&mut hi[..m], &lo[src * ld..src * ld + m])
    };
    for (x, &y) in d.iter_mut().zip(s) {
        *x += temp * y;
    }
}

#[allow(clippy::cast_sign_loss)]
pub(crate) fn trmm<N: Number + Scalar>(
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: i32,
    n: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    b: &mut impl AsMatMut<N>,
    ldb: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &mut b.as_mat_mut();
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
            // Form B := alpha*A*B. Column j of B and column k of A are
            // contiguous, so the inner update is an element-wise AXPY the
            // optimiser vectorises; the pivot `b[k,j]` is split off from the
            // range being written, and every operation keeps the reference's
            // order, so the result is bit-for-bit identical.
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
                    for kk in 0..mu {
                        let ka = kk * ldau;
                        let mut temp = alpha * b_col[kk];
                        let a_head = &a_data[ka..ka + kk];
                        let (b_head, b_rest) = b_col.split_at_mut(kk);
                        for (bi, &aik) in b_head.iter_mut().zip(a_head) {
                            *bi += temp * aik;
                        }
                        if nounit {
                            temp *= a_data[ka + kk];
                        }
                        b_rest[0] = temp;
                    }
                }
            } else {
                for j in 1..=n {
                    let jb = (j - 1).unsigned_abs() as usize * ldbu;
                    let b_col = &mut b_data[jb..jb + mu];
                    for kk in (0..mu).rev() {
                        let ka = kk * ldau;
                        let temp = alpha * b_col[kk];
                        b_col[kk] = temp;
                        if nounit {
                            b_col[kk] *= a_data[ka + kk];
                        }
                        let a_tail = &a_data[ka + kk + 1..ka + mu];
                        let (_, b_tail) = b_col.split_at_mut(kk + 1);
                        for (bi, &aik) in b_tail.iter_mut().zip(a_tail) {
                            *bi += temp * aik;
                        }
                    }
                }
            }
        } else {
            // Form B := alpha*op(A)*B: each B(i,j) is a dot product of two columns.
            let (ldau, ldbu, mu) = (lda as usize, ldb as usize, m as usize);
            let a_data = a.get_data();
            let b_data = b.get_data_mut();
            for j in 0..n as usize {
                let col = &mut b_data[j * ldbu..j * ldbu + mu];
                if upper {
                    for i in (0..mu).rev() {
                        let mut temp = col[i];
                        if nounit {
                            temp *= ca(a_data[i + i * ldau]);
                        }
                        for (k, &bk) in col[..i].iter().enumerate() {
                            temp += ca(a_data[k + i * ldau]) * bk;
                        }
                        col[i] = alpha * temp;
                    }
                } else {
                    for i in 0..mu {
                        let mut temp = col[i];
                        if nounit {
                            temp *= ca(a_data[i + i * ldau]);
                        }
                        for k in i + 1..mu {
                            temp += ca(a_data[k + i * ldau]) * col[k];
                        }
                        col[i] = alpha * temp;
                    }
                }
            }
        }
    } else {
        let (ldau, ldbu, mu, nu) = (lda as usize, ldb as usize, m as usize, n as usize);
        let a_data = a.get_data();
        let b_data = b.get_data_mut();
        if transa == Trans::NoTranspose {
            // Form B := alpha*B*A.
            let order: Vec<usize> = if upper {
                (0..nu).rev().collect()
            } else {
                (0..nu).collect()
            };
            for j in order {
                let mut temp = alpha;
                if nounit {
                    temp *= a_data[j + j * ldau];
                }
                for x in &mut b_data[j * ldbu..j * ldbu + mu] {
                    *x = temp * *x;
                }
                let ks = if upper { 0..j } else { j + 1..nu };
                for k in ks {
                    let temp = alpha * a_data[k + j * ldau];
                    axpy_cols(b_data, ldbu, mu, j, k, temp);
                }
            }
        } else {
            // Form B := alpha*B*op(A).
            let order: Vec<usize> = if upper {
                (0..nu).collect()
            } else {
                (0..nu).rev().collect()
            };
            for k in order {
                let js = if upper { 0..k } else { k + 1..nu };
                for j in js {
                    let temp = alpha * ca(a_data[j + k * ldau]);
                    axpy_cols(b_data, ldbu, mu, j, k, temp);
                }
                let mut temp = alpha;
                if nounit {
                    temp *= ca(a_data[k + k * ldau]);
                }
                if temp != N::one() {
                    for x in &mut b_data[k * ldbu..k * ldbu + mu] {
                        *x = temp * *x;
                    }
                }
            }
        }
    }

    Ok(())
}
