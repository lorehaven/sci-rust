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

use crate::blas::kernel;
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
    a: &impl AsMat<f32>,
    lda: i32,
    b: &mut impl AsMatMut<f32>,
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
    a: &impl AsMat<f64>,
    lda: i32,
    b: &mut impl AsMatMut<f64>,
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
    a: &impl AsMat<num_core::complex::Complex<f32>>,
    lda: i32,
    b: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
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
    a: &impl AsMat<num_core::complex::Complex<f64>>,
    lda: i32,
    b: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    ldb: i32,
) -> Result<()> {
    trsm(side, uplo, transa, diag, m, n, alpha, a, lda, b, ldb)
}

/// Substitution with the pivots `first .. first + nb` (from the far end when `upper`) on `G` columns of `B`,
/// updating only the rows of the block.
#[inline]
fn solve_block<N: Number + Scalar, const G: usize>(
    a: &[N],
    lda: usize,
    nounit: bool,
    upper: bool,
    (first, nb): (usize, usize),
    mut cols: [&mut [N]; G],
) {
    for l in 0..nb {
        let kk = if upper { first + nb - 1 - l } else { first + l };
        let ka = kk * lda;
        if nounit {
            let akk = a[ka + kk];
            for col in &mut cols {
                col[kk] = col[kk].fortran_div(akk);
            }
        }
        let (lo, hi) = if upper {
            (first, kk)
        } else {
            (kk + 1, first + nb)
        };
        let bk: [N; G] = core::array::from_fn(|g| cols[g][kk]);
        for (i, &aik) in (lo..hi).zip(&a[ka + lo..ka + hi]) {
            for (col, &bkj) in cols.iter_mut().zip(&bk) {
                col[i] -= bkj * aik;
            }
        }
    }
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

/// `B := alpha*inv(A)*B`. Column `j` of `B` and column `k` of `A` are contiguous, so the substitution updates are
/// element-wise. (A function of its own: inside `trsm` it changes how the other forms are compiled.)
#[inline(never)]
fn solve_left_n<N: Number + Scalar>(
    a_data: &[N],
    (ldau, ldbu): (usize, usize),
    (mu, nu): (usize, usize),
    (upper, nounit): (bool, bool),
    alpha: N,
    b_data: &mut [N],
) {
    // The substitution goes a block of `NB` pivots at a time: the block is solved column by column, then
    // the rows beyond it take its `NB` updates together (`kernel`), in the reference's pivot order.
    const NB: usize = 8;
    for col in b_data.chunks_mut(ldbu).take(nu) {
        for bi in &mut col[..mu] {
            *bi = alpha * *bi;
        }
    }
    let mut top = Vec::new();
    let mut done = 0;
    while done < mu {
        let nb = NB.min(mu - done);
        // Pivot rows `first..first + nb`; the rows still to be updated are `r0..r1`.
        let (first, r0, r1) = if upper {
            (mu - done - nb, 0, mu - done - nb)
        } else {
            (done, done + nb, mu)
        };
        // The pivot of term `l`.
        let pivot = |l: usize| {
            if upper { first + nb - 1 - l } else { first + l }
        };
        // Four columns side by side, so that their chains of divisions and subtractions overlap.
        let mut j = 0;
        while j + 4 <= nu {
            let mut cols = b_data[j * ldbu..].chunks_mut(ldbu);
            let cols: [&mut [N]; 4] =
                core::array::from_fn(|_| &mut cols.next().expect("4 columns are left")[..mu]);
            solve_block(a_data, ldau, nounit, upper, (first, nb), cols);
            j += 4;
        }
        while j < nu {
            let col = &mut b_data[j * ldbu..][..mu];
            solve_block(a_data, ldau, nounit, upper, (first, nb), [col]);
            j += 1;
        }
        done += nb;
        if r0 == r1 {
            continue;
        }
        top.clear();
        for col in b_data.chunks(ldbu).take(nu) {
            top.extend((0..nb).map(|l| col[pivot(l)]));
        }
        kernel::update_narrow::<N, true>(
            (r1 - r0, nu, nb),
            |l| &a_data[pivot(l) * ldau + r0..pivot(l) * ldau + r1],
            |l, j| Some(top[j * nb + l]),
            &mut b_data[r0..],
            ldbu,
        );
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
            solve_left_n(
                a_data,
                (ldau, ldbu),
                (mu, n.unsigned_abs() as usize),
                (upper, nounit),
                alpha,
                b_data,
            );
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
