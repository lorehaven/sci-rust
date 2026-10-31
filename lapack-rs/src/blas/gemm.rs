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
    a: &FortranArray<f32>,
    lda: i32,
    b: &FortranArray<f32>,
    ldb: i32,
    beta: f32,
    c: &mut FortranArray<f32>,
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
    a: &FortranArray<f64>,
    lda: i32,
    b: &FortranArray<f64>,
    ldb: i32,
    beta: f64,
    c: &mut FortranArray<f64>,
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
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f32>>,
    ldb: i32,
    beta: num_core::complex::Complex<f32>,
    c: &mut FortranArray<num_core::complex::Complex<f32>>,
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
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &FortranArray<num_core::complex::Complex<f64>>,
    ldb: i32,
    beta: num_core::complex::Complex<f64>,
    c: &mut FortranArray<num_core::complex::Complex<f64>>,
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

    // Conjugation folded into the operand access, exactly as the reference's
    // CONJG does. For real element types both closures are the identity, so
    // this generic kernel reduces to the real reference bit for bit.
    let ca = |v: N| if conja { v.conjugate() } else { v };
    let cb = |v: N| if conjb { v.conjugate() } else { v };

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
                for l in 1..=k {
                    let temp = alpha * b[(l, j)];
                    let lu = (l - 1).unsigned_abs() as usize;
                    let a_col = &a_data[lu * ldau..][..mu];
                    // Manual 8-wide unroll of the AXPY. Each c[i] is independent,
                    // so this is bit-identical to the element loop; the explicit
                    // width helps the vectoriser schedule the store/load stream.
                    let (c_chunks, c_rem) = c_col.as_chunks_mut::<8>();
                    let (a_chunks, a_rem) = a_col.as_chunks::<8>();
                    for (c8, a8) in c_chunks.iter_mut().zip(a_chunks) {
                        for lane in 0..8 {
                            c8[lane] += temp * a8[lane];
                        }
                    }
                    for (ci, &ail) in c_rem.iter_mut().zip(a_rem) {
                        *ci += temp * ail;
                    }
                }
            }
        } else {
            // C := alpha*op(A)*B + beta*C.
            for j in 1..=n {
                for i in 1..=m {
                    let mut temp = N::zero();
                    for l in 1..=k {
                        temp += ca(a[(l, i)]) * b[(l, j)];
                    }
                    c[(i, j)] = combine(alpha, temp, beta, c[(i, j)]);
                }
            }
        }
    } else if nota {
        // C := alpha*A*op(B) + beta*C.
        for j in 1..=n {
            scale_column(c, m, j, beta);
            for l in 1..=k {
                let temp = alpha * cb(b[(j, l)]);
                for i in 1..=m {
                    c[(i, j)] += temp * a[(i, l)];
                }
            }
        }
    } else {
        // C := alpha*op(A)*op(B) + beta*C.
        for j in 1..=n {
            for i in 1..=m {
                let mut temp = N::zero();
                for l in 1..=k {
                    temp += ca(a[(l, i)]) * cb(b[(j, l)]);
                }
                c[(i, j)] = combine(alpha, temp, beta, c[(i, j)]);
            }
        }
    }

    Ok(())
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
