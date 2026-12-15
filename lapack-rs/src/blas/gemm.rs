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
use crate::blas::kernel;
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

    let (mu, nu, ku) = (
        m.unsigned_abs() as usize,
        n.unsigned_abs() as usize,
        k.unsigned_abs() as usize,
    );
    let (ldau, ldbu, ldcu) = (
        lda.unsigned_abs() as usize,
        ldb.unsigned_abs() as usize,
        ldc.unsigned_abs() as usize,
    );
    let (a_data, b_data) = (a.get_data(), b.get_data());
    // `op(B)(l, j)`, 0-based.
    let bv = |l: usize, j: usize| {
        if notb {
            b_data[l + j * ldbu]
        } else if conjb {
            b_data[j + l * ldbu].conjugate()
        } else {
            b_data[j + l * ldbu]
        }
    };

    if nota {
        // C := alpha*A*op(B) + beta*C. Columns of C and A are contiguous, so the update is an element-wise AXPY per
        // `l`; `kernel` applies them, in `l` order, to a block of C held in registers.
        let c_data = c.get_data_mut();
        for col in c_data.chunks_mut(ldcu).take(nu) {
            scale_column(&mut col[..mu], beta);
        }
        // `B` is indexed by its own leading dimension, as an array `b(l, j)` is.
        let ldbv = b.ld();
        let bv = |l: usize, j: usize| {
            if notb {
                b_data[l + j * ldbv]
            } else if conjb {
                b_data[j + l * ldbv].conjugate()
            } else {
                b_data[j + l * ldbv]
            }
        };
        kernel::update::<N, false>(
            (mu, nu, ku),
            |l| &a_data[l * ldau..][..mu],
            |l, j| Some(alpha * bv(l, j)),
            c_data,
            ldcu,
        );
    } else if kernel::pays_to_transpose(mu, nu, ku) {
        // C := alpha*op(A)*op(B) + beta*C. With op(A) copied out column-major, the dot products become column updates
        // of a zeroed block: each still starts from zero and adds its terms in `l` order. A few rows of C are done at
        // a time, which bounds the two buffers.
        const ROWS: usize = 256;
        let c_data = c.get_data_mut();
        let mut temp = Vec::new();
        for i0 in (0..mu).step_by(ROWS) {
            let rows = ROWS.min(mu - i0);
            let at = kernel::transpose(&a_data[i0 * ldau..], ldau, (ku, rows), conja);
            temp.clear();
            temp.resize(rows * nu, N::zero());
            kernel::update::<N, false>(
                (rows, nu, ku),
                |l| &at[l * rows..][..rows],
                |l, j| Some(bv(l, j)),
                &mut temp,
                rows,
            );
            for (j, t) in temp.chunks_exact(rows).enumerate() {
                for (ci, &ti) in c_data[j * ldcu + i0..][..rows].iter_mut().zip(t) {
                    *ci = combine(alpha, ti, beta, *ci);
                }
            }
        }
    } else {
        // The same, each entry a dot product down a column of A (see `dots`).
        for j in 1..=n {
            let ju = j.unsigned_abs() as usize - 1;
            let (bo, bstep) = if notb { (ju * ldbu, 1) } else { (ju, ldbu) };
            for_each_dot(
                a_data,
                ldau,
                ku,
                conja,
                b_data,
                bo,
                bstep,
                conjb,
                0,
                mu,
                |i, temp| {
                    let ij = (i + 1, ju + 1);
                    c[ij] = combine(alpha, temp, beta, c[ij]);
                },
            );
        }
    }

    Ok(())
}

/// Applies the `beta` pre-scaling to a column of `C`, matching the
/// reference: clear when `beta` is zero, leave untouched when `beta` is one,
/// scale otherwise.
fn scale_column<N: Number>(col: &mut [N], beta: N) {
    if beta == N::zero() {
        col.fill(N::zero());
    } else if beta != N::one() {
        for x in col {
            *x = beta * *x;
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
