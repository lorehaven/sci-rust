//! Performs a matrix-matrix operation with general matrices.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gemm` performs one of the matrix-matrix operations
//!
//! ```text
//! C := alpha * op(A) * op(B) + beta * C,
//! ```
//!
//! where `op(X)` is one of `X`, `Xᵀ` or `Xᴴ`, `alpha` and `beta` are scalars,
//! and `A`, `B` and `C` are matrices, with `op(A)` an `m` by `k` matrix,
//! `op(B)` a `k` by `n` matrix and `C` an `m` by `n` matrix.
//!
//! # Arguments
//! - `transa`: The form of `op(A)` — `A`, `Aᵀ` or `Aᴴ`.
//! - `transb`: The form of `op(B)` — `B`, `Bᵀ` or `Bᴴ`.
//! - `m`: The number of rows of `op(A)` and of `C`. Must be `>= 0`.
//! - `n`: The number of columns of `op(B)` and of `C`. Must be `>= 0`.
//! - `k`: The number of columns of `op(A)` and rows of `op(B)`. Must be `>= 0`.
//! - `alpha`: The scalar `alpha`.
//! - `a`: The matrix `A`. When `transa` is [`Trans::NoTranspose`] it is `m` by
//!   `k`, otherwise `k` by `m`.
//! - `lda`: Leading dimension of `a`. At least `max(1, m)` when `transa` is
//!   [`Trans::NoTranspose`], otherwise `max(1, k)`.
//! - `b`: The matrix `B`. When `transb` is [`Trans::NoTranspose`] it is `k` by
//!   `n`, otherwise `n` by `k`.
//! - `ldb`: Leading dimension of `b`. At least `max(1, k)` when `transb` is
//!   [`Trans::NoTranspose`], otherwise `max(1, n)`.
//! - `beta`: The scalar `beta`. When zero, `C` need not be set on input.
//! - `c`: The `m` by `n` matrix `C` (mutable). On exit, overwritten by
//!   `alpha*op(A)*op(B) + beta*C`.
//! - `ldc`: Leading dimension of `c`. Must be at least `max(1, m)`.
//!
//! # Notes
//! This is a Level 3 BLAS routine. Following the reference, when `alpha` is
//! zero the entries of `A` and `B` are not referenced, and when `beta` is zero
//! the prior contents of `C` are not referenced (so NaN/Inf in the skipped
//! operands do not propagate).

use fortran_array::prelude::*;

use crate::blas::dots::for_each_dot;
use crate::error::{LapackError, Result};
use crate::options::Trans;

/// Real Single Precision implementation of gemm
///
/// # Errors
///
/// This function validates its arguments.
pub fn sgemm(
    transa: Trans,
    transb: Trans,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
    a: &impl AsMat<f32>,
    lda: i32,
    b: &impl AsMat<f32>,
    ldb: i32,
    beta: f32,
    c: &mut impl AsMatMut<f32>,
    ldc: i32,
) -> Result<()> {
    gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Real Double Precision implementation of gemm
///
/// # Errors
///
/// This function validates its arguments.
pub fn dgemm(
    transa: Trans,
    transb: Trans,
    m: i32,
    n: i32,
    k: i32,
    alpha: f64,
    a: &impl AsMat<f64>,
    lda: i32,
    b: &impl AsMat<f64>,
    ldb: i32,
    beta: f64,
    c: &mut impl AsMatMut<f64>,
    ldc: i32,
) -> Result<()> {
    gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Single Precision implementation of gemm
///
/// # Errors
///
/// This function validates its arguments.
pub fn cgemm(
    transa: Trans,
    transb: Trans,
    m: i32,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f32>,
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    ldc: i32,
) -> Result<()> {
    gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

/// Complex Double Precision implementation of gemm
///
/// # Errors
///
/// This function validates its arguments.
pub fn zgemm(
    transa: Trans,
    transb: Trans,
    m: i32,
    n: i32,
    k: i32,
    alpha: num_core::complex::Complex<f64>,
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &impl AsMat<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldc: i32,
) -> Result<()> {
    gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

pub(crate) fn gemm<N: Number + Scalar>(
    transa: Trans,
    transb: Trans,
    m: i32,
    n: i32,
    k: i32,
    alpha: N,
    a: &impl AsMat<N>,
    lda: i32,
    b: &impl AsMat<N>,
    ldb: i32,
    beta: N,
    c: &mut impl AsMatMut<N>,
    ldc: i32,
) -> Result<()> {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let c = &mut c.as_mat_mut();
    let nota = transa == Trans::NoTranspose;
    let notb = transb == Trans::NoTranspose;
    let conja = transa == Trans::ConjugateTranspose;
    let conjb = transb == Trans::ConjugateTranspose;
    // Number of rows of A and B as actually laid out in memory.
    let nrowa = if nota { m } else { k };
    let nrowb = if notb { k } else { n };

    // Argument validation. The reference also checks TRANSA and TRANSB
    // (arguments 1 and 2); those checks are absent because the `Trans` enum
    // makes an invalid option impossible to construct. Positions of the
    // remaining checks still match the reference, so `info()` lines up.
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if k < 0 {
        return Err(LapackError::invalid_argument(5, "K must be non-negative"));
    }
    if lda < 1.max(nrowa) {
        return Err(LapackError::invalid_argument(
            8,
            "LDA is too small for op(A)",
        ));
    }
    if ldb < 1.max(nrowb) {
        return Err(LapackError::invalid_argument(
            10,
            "LDB is too small for op(B)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            13,
            "LDC must be at least max(1, M)",
        ));
    }

    // Quick return if possible.
    if m == 0 || n == 0 || ((alpha == N::zero() || k == 0) && beta == N::one()) {
        return Ok(());
    }

    // When alpha is zero the product is skipped entirely; C is either cleared
    // or merely scaled by beta.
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

    if notb {
        if nota {
            // C := alpha*A*B + beta*C. Columns of C and A are contiguous, so the
            // inner update is an element-wise AXPY (`C(i,j) += temp * A(i,l)`)
            // that the optimiser vectorises. Every operation happens in the same
            // order as the indexed form, so the result is bit-for-bit identical;
            // the beta scaling is inlined to keep a single mutable borrow of C.
            let (mu, ldau, ldcu) = (
                m.unsigned_abs() as usize,
                lda.unsigned_abs() as usize,
                ldc.unsigned_abs() as usize,
            );
            let a_data = a.get_data();
            let c_data = c.get_data_mut();
            for j in 1..=n {
                let ju = (j - 1).unsigned_abs() as usize;
                let c_col = &mut c_data[ju * ldcu..][..mu];
                if beta == N::zero() {
                    for ci in c_col.iter_mut() {
                        *ci = N::zero();
                    }
                } else if beta != N::one() {
                    for ci in c_col.iter_mut() {
                        *ci = beta * *ci;
                    }
                }
                // Four values of `l` are applied per pass over the column, each
                // element taking its four updates in `l` order while it sits in
                // a register: the same additions in the same order as one
                // `l` at a time, with a quarter of the loads and stores of C.
                let mut l = 1;
                while l + 3 <= k {
                    let temps = [
                        alpha * b[(l, j)],
                        alpha * b[(l + 1, j)],
                        alpha * b[(l + 2, j)],
                        alpha * b[(l + 3, j)],
                    ];
                    let lu = (l - 1).unsigned_abs() as usize;
                    let a0 = &a_data[lu * ldau..][..mu];
                    let a1 = &a_data[(lu + 1) * ldau..][..mu];
                    let a2 = &a_data[(lu + 2) * ldau..][..mu];
                    let a3 = &a_data[(lu + 3) * ldau..][..mu];
                    for i in 0..mu {
                        let mut x = c_col[i];
                        x += temps[0] * a0[i];
                        x += temps[1] * a1[i];
                        x += temps[2] * a2[i];
                        x += temps[3] * a3[i];
                        c_col[i] = x;
                    }
                    l += 4;
                }
                while l <= k {
                    let temp = alpha * b[(l, j)];
                    let lu = (l - 1).unsigned_abs() as usize;
                    let a_col = &a_data[lu * ldau..][..mu];
                    for (ci, &ail) in c_col.iter_mut().zip(a_col) {
                        *ci += temp * ail;
                    }
                    l += 1;
                }
            }
        } else {
            // C := alpha*op(A)*B + beta*C. Each entry is a dot product down a
            // column of A and a column of B (see `dots`).
            let (mu, ku) = (m.unsigned_abs() as usize, k.unsigned_abs() as usize);
            let (ldau, ldbu) = (lda.unsigned_abs() as usize, ldb.unsigned_abs() as usize);
            let (a_data, b_data) = (a.get_data(), b.get_data());
            for j in 1..=n {
                let bo = (j - 1).unsigned_abs() as usize * ldbu;
                for_each_dot(
                    a_data,
                    ldau,
                    ku,
                    conja,
                    b_data,
                    bo,
                    1,
                    false,
                    0,
                    mu,
                    |i, temp| {
                        let ij = (i + 1, j.unsigned_abs() as usize);
                        c[ij] = combine(alpha, temp, beta, c[ij]);
                    },
                );
            }
        }
    } else if nota {
        // C := alpha*A*op(B) + beta*C. Columns of C and A are contiguous, so
        // the update is an element-wise AXPY.
        gemm_n_op(a, b, c, (m, n, k), alpha, beta, (lda, ldc), conjb);
    } else {
        // C := alpha*op(A)*op(B) + beta*C. B is read along a row (see `dots`).
        let (mu, ku) = (m.unsigned_abs() as usize, k.unsigned_abs() as usize);
        let (ldau, ldbu) = (lda.unsigned_abs() as usize, ldb.unsigned_abs() as usize);
        let (a_data, b_data) = (a.get_data(), b.get_data());
        for j in 1..=n {
            let bo = (j - 1).unsigned_abs() as usize;
            for_each_dot(
                a_data,
                ldau,
                ku,
                conja,
                b_data,
                bo,
                ldbu,
                conjb,
                0,
                mu,
                |i, temp| {
                    let ij = (i + 1, j.unsigned_abs() as usize);
                    c[ij] = combine(alpha, temp, beta, c[ij]);
                },
            );
        }
    }

    Ok(())
}

/// `C := alpha*A*op(B) + beta*C`, four values of `l` per pass over a column of `C`.
#[inline(never)]
fn gemm_n_op<N: Number + Scalar>(
    a: &MatRef<'_, N>,
    b: &MatRef<'_, N>,
    c: &mut MatMut<'_, N>,
    (m, n, k): (i32, i32, i32),
    alpha: N,
    beta: N,
    (lda, ldc): (i32, i32),
    conjb: bool,
) {
    let cb = |v: N| if conjb { v.conjugate() } else { v };
    let (mu, ldau, ldcu) = (
        m.unsigned_abs() as usize,
        lda.unsigned_abs() as usize,
        ldc.unsigned_abs() as usize,
    );
    for j in 1..=n {
        scale_column(c, m, j, beta);
        let ju = (j - 1).unsigned_abs() as usize;
        // Four values of `l` per pass over the column, as in the `A*B` form above.
        let mut l = 1;
        while l + 3 <= k {
            let temps = [
                alpha * cb(b[(j, l)]),
                alpha * cb(b[(j, l + 1)]),
                alpha * cb(b[(j, l + 2)]),
                alpha * cb(b[(j, l + 3)]),
            ];
            let lu = (l - 1).unsigned_abs() as usize;
            let a_data = a.get_data();
            let a0 = &a_data[lu * ldau..][..mu];
            let a1 = &a_data[(lu + 1) * ldau..][..mu];
            let a2 = &a_data[(lu + 2) * ldau..][..mu];
            let a3 = &a_data[(lu + 3) * ldau..][..mu];
            let c_col = &mut c.get_data_mut()[ju * ldcu..][..mu];
            for i in 0..mu {
                let mut x = c_col[i];
                x += temps[0] * a0[i];
                x += temps[1] * a1[i];
                x += temps[2] * a2[i];
                x += temps[3] * a3[i];
                c_col[i] = x;
            }
            l += 4;
        }
        while l <= k {
            let temp = alpha * cb(b[(j, l)]);
            let lu = (l - 1).unsigned_abs() as usize;
            let a_col = &a.get_data()[lu * ldau..][..mu];
            let c_col = &mut c.get_data_mut()[ju * ldcu..][..mu];
            for (ci, &ail) in c_col.iter_mut().zip(a_col) {
                *ci += temp * ail;
            }
            l += 1;
        }
    }
}

/// Applies the `beta` pre-scaling to column `j` of `C`, matching the
/// reference: clear when `beta` is zero, leave untouched when `beta` is one,
/// scale otherwise.
fn scale_column<N: Number>(c: &mut MatMut<'_, N>, m: i32, j: i32, beta: N) {
    if beta == N::zero() {
        for i in 1..=m {
            c[(i, j)] = N::zero();
        }
    } else if beta != N::one() {
        for i in 1..=m {
            c[(i, j)] = beta * c[(i, j)];
        }
    }
}

/// Combines an accumulated dot product into `C`, honouring the reference's
/// `beta == 0` special case (the prior `c` value is not referenced).
fn combine<N: Number>(alpha: N, temp: N, beta: N, c: N) -> N {
    if beta == N::zero() {
        alpha * temp
    } else {
        alpha * temp + beta * c
    }
}
