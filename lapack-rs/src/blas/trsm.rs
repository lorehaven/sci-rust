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
    alpha: num_core::complex::Complex<f32>,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &mut FortranArray<num_core::complex::Complex<f32>>,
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
    alpha: num_core::complex::Complex<f64>,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &mut FortranArray<num_core::complex::Complex<f64>>,
    ldb: i32,
) -> Result<()> {
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// `B := alpha*inv(op(A))*B` on `W` columns at once, `op` being a transpose
/// (conjugated unless `noconj`). Each column runs the reference's dot-product
/// recurrence unchanged; the `W` chains are independent.
#[allow(clippy::too_many_arguments)]
fn solve_left_t<N: Number + Scalar, const W: usize>(
    a: &[N],
    lda: usize,
    m: usize,
    upper: bool,
    nounit: bool,
    noconj: bool,
    alpha: N,
    mut cols: [&mut [N]; W],
) {
    let ca = |v: N| if noconj { v } else { v.conjugate() };
    let mut step = |i: usize, range: core::ops::Range<usize>| {
        let a_col = &a[i * lda..i * lda + m];
        let mut temp = [N::zero(); W];
        for (t, c) in temp.iter_mut().zip(cols.iter()) {
            *t = alpha * c[i];
        }
        for k in range {
            let aki = ca(a_col[k]);
            for (t, c) in temp.iter_mut().zip(cols.iter()) {
                *t -= aki * c[k];
            }
        }
        if nounit {
            let aii = ca(a_col[i]);
            for t in &mut temp {
                *t = t.fortran_div(aii);
            }
        }
        for (t, c) in temp.iter().zip(cols.iter_mut()) {
            c[i] = *t;
        }
    };
    if upper {
        for i in 0..m {
            step(i, 0..i);
        }
    } else {
        for i in (0..m).rev() {
            step(i, i + 1..m);
        }
    }
}

pub(crate) fn trsm<N: Number + Scalar>(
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
        let (mu, ldau, ldbu) = (
            m.unsigned_abs() as usize,
            lda.unsigned_abs() as usize,
            ldb.unsigned_abs() as usize,
        );
        let a_data = a.get_data();
        let b_data = b.get_data_mut();
        if transa == Trans::NoTranspose {
            // Form B := alpha*inv(A)*B. Column j of B and column k of A are
            // contiguous, so the back/forward-substitution update is an
            // element-wise AXPY the optimiser vectorises. The pivot element
            // `b[k,j]` is read out before the tail is written (split borrow), and
            // every operation keeps the reference's order, so the result is
            // bit-for-bit identical.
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
            // Form B := alpha*inv(op(A))*B. Each entry is a dot product down a
            // column of A and a column of B, a chain of dependent subtractions;
            // columns of B are independent of one another, so four are solved
            // side by side (each keeping its own order) to hide the latency.
            let nu = n.unsigned_abs() as usize;
            let mut j = 0;
            while j + 4 <= nu {
                let g = &mut b_data[j * ldbu..];
                let (c0, r) = g.split_at_mut(ldbu);
                let (c1, r) = r.split_at_mut(ldbu);
                let (c2, c3) = r.split_at_mut(ldbu);
                solve_left_t(
                    a_data,
                    ldau,
                    mu,
                    upper,
                    nounit,
                    noconj,
                    alpha,
                    [&mut c0[..mu], &mut c1[..mu], &mut c2[..mu], &mut c3[..mu]],
                );
                j += 4;
            }
            while j < nu {
                let c = &mut b_data[j * ldbu..j * ldbu + mu];
                solve_left_t(a_data, ldau, mu, upper, nounit, noconj, alpha, [c]);
                j += 1;
            }
        }
    } else {
        // SIDE = 'R': every update runs down whole columns of B, so each is an
        // element-wise pass over contiguous column slices (the optimiser
        // vectorises them). The columns are taken as disjoint borrows; the
        // operations and their order are those of the indexed reference loops.
        let (mu, ldbu) = (m.unsigned_abs() as usize, ldb.unsigned_abs() as usize);
        let b_data = b.get_data_mut();
        let col = |j: i32| (j - 1).unsigned_abs() as usize * ldbu;
        let scale = |b: &mut [N], j: i32, s: N| {
            for x in &mut b[col(j)..col(j) + mu] {
                *x = s * *x;
            }
        };
        let divide = |b: &mut [N], j: i32, d: N| {
            for x in &mut b[col(j)..col(j) + mu] {
                *x = x.fortran_div(d);
            }
        };
        // B(:, dst) -= t * B(:, src), dst != src
        let update = |b: &mut [N], dst: i32, src: i32, t: N| {
            let (d, s) = (col(dst), col(src));
            let (dcol, scol): (&mut [N], &[N]) = if d < s {
                let (lo, hi) = b.split_at_mut(s);
                (&mut lo[d..d + mu], &hi[..mu])
            } else {
                let (lo, hi) = b.split_at_mut(d);
                (&mut hi[..mu], &lo[s..s + mu])
            };
            for (x, &y) in dcol.iter_mut().zip(scol) {
                *x -= t * y;
            }
        };
        if transa == Trans::NoTranspose {
            // Form B := alpha*B*inv(A).
            if upper {
                for j in 1..=n {
                    scale(b_data, j, alpha);
                    for k in 1..j {
                        update(b_data, j, k, a[(k, j)]);
                    }
                    if nounit {
                        divide(b_data, j, a[(j, j)]);
                    }
                }
            } else {
                for j in (1..=n).rev() {
                    scale(b_data, j, alpha);
                    for k in j + 1..=n {
                        update(b_data, j, k, a[(k, j)]);
                    }
                    if nounit {
                        divide(b_data, j, a[(j, j)]);
                    }
                }
            }
        } else {
            // Form B := alpha*B*inv(op(A)).
            if upper {
                for k in (1..=n).rev() {
                    if nounit {
                        divide(b_data, k, ca(a[(k, k)]));
                    }
                    for j in 1..k {
                        update(b_data, j, k, ca(a[(j, k)]));
                    }
                    scale(b_data, k, alpha);
                }
            } else {
                for k in 1..=n {
                    if nounit {
                        divide(b_data, k, ca(a[(k, k)]));
                    }
                    for j in k + 1..=n {
                        update(b_data, j, k, ca(a[(j, k)]));
                    }
                    scale(b_data, k, alpha);
                }
            }
        }
    }

    Ok(())
}
