//! Skew-symmetric matrix products and updates: `skewsymv`, `skewsyr2`,
//! `skewsymm` and `skewsyr2k` (real).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `skewsymv`: `y := alpha*A*x + beta*y`; `skewsyr2`: `A := alpha*x*y^T -
//! alpha*y*x^T + A`; `skewsymm`: `C := alpha*A*B + beta*C` or `alpha*B*A +
//! beta*C`; `skewsyr2k`: `C := alpha*A*B^T - alpha*B*A^T + beta*C` or
//! `alpha*A^T*B - alpha*B^T*A + beta*C`, with `A` (`C`) skew-symmetric and
//! only one triangle (strictly off the diagonal) referenced.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::suboptimal_flops
)]

use fortran_array::prelude::*;

use super::start_index;
use crate::blas::kernel;
use crate::error::{LapackError, Result};
use crate::options::{Side, Trans, Uplo};

/// `SIDE = 'L'` of `skewsymm` on `G` columns of B and C.
#[inline]
fn skewsymm_left<T: RealScalar, const G: usize>(
    upper: bool,
    alpha: T,
    beta: T,
    a: &[T],
    lda: usize,
    b: [&[T]; G],
    mut c: [&mut [T]; G],
) {
    let zero = T::zero();
    let m = c[0].len();
    let mut row = |i: usize, ks: core::ops::Range<usize>| {
        let temp1: [T; G] = core::array::from_fn(|g| alpha * b[g][i]);
        let mut temp2 = [zero; G];
        let a_col = &a[i * lda..i * lda + m];
        for k in ks {
            let aki = a_col[k];
            for g in 0..G {
                c[g][k] = c[g][k] + temp1[g] * aki;
                temp2[g] = temp2[g] - b[g][k] * aki;
            }
        }
        for g in 0..G {
            c[g][i] = if beta == zero {
                alpha * temp2[g]
            } else {
                beta * c[g][i] + alpha * temp2[g]
            };
        }
    };
    if upper {
        for i in 0..m {
            row(i, 0..i);
        }
    } else {
        for i in (0..m).rev() {
            row(i, i + 1..m);
        }
    }
}

macro_rules! skewsym_impl {
    ($v:ident, $r2:ident, $m:ident, $r2k:ident, $t:ty) => {
        /// Skew-symmetric matrix-vector product `y := alpha*A*x + beta*y`.
        ///
        /// # Errors
        ///
        /// Validates `n` (2), `lda` (5), `incx` (7) and `incy` (10).
        pub fn $v(
            uplo: Uplo,
            n: i32,
            alpha: $t,
            a: &FortranArray<$t>,
            lda: i32,
            x: &FortranArray<$t>,
            incx: i32,
            beta: $t,
            y: &mut FortranArray<$t>,
            incy: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(
                    5,
                    "LDA must be at least max(1, N)",
                ));
            } else if incx == 0 {
                return Err(LapackError::invalid_argument(7, "INCX must not be zero"));
            } else if incy == 0 {
                return Err(LapackError::invalid_argument(10, "INCY must not be zero"));
            }
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            if n == 0 || (alpha == zero && beta == one) {
                return Ok(());
            }
            let (kx, ky) = (start_index(n, incx), start_index(n, incy));
            if beta != one {
                let mut iy = ky;
                for _ in 1..=n {
                    y[iy] = if beta == zero { zero } else { beta * y[iy] };
                    iy += incy;
                }
            }
            if alpha == zero {
                return Ok(());
            }
            let upper = uplo == Uplo::Upper;
            let (mut jx, mut jy) = (kx, ky);
            for j in 1..=n {
                let temp1 = alpha * x[jx];
                let mut temp2 = zero;
                if upper {
                    let (mut ix, mut iy) = (kx, ky);
                    for i in 1..j {
                        y[iy] = y[iy] + temp1 * a[(i, j)];
                        temp2 = temp2 - a[(i, j)] * x[ix];
                        ix += incx;
                        iy += incy;
                    }
                } else {
                    let (mut ix, mut iy) = (jx, jy);
                    for i in j + 1..=n {
                        ix += incx;
                        iy += incy;
                        y[iy] = y[iy] + temp1 * a[(i, j)];
                        temp2 = temp2 - a[(i, j)] * x[ix];
                    }
                }
                y[jy] = y[jy] + alpha * temp2;
                jx += incx;
                jy += incy;
            }
            Ok(())
        }

        /// Skew-symmetric rank-2 update `A := A - alpha*x*y^T + alpha*y*x^T`.
        ///
        /// # Errors
        ///
        /// Validates `n` (2), `incx` (5), `incy` (7) and `lda` (9).
        pub fn $r2(
            uplo: Uplo,
            n: i32,
            alpha: $t,
            x: &FortranArray<$t>,
            incx: i32,
            y: &FortranArray<$t>,
            incy: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if incx == 0 {
                return Err(LapackError::invalid_argument(5, "INCX must not be zero"));
            } else if incy == 0 {
                return Err(LapackError::invalid_argument(7, "INCY must not be zero"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(
                    9,
                    "LDA must be at least max(1, N)",
                ));
            }
            let zero = 0.0 as $t;
            if n == 0 || alpha == zero {
                return Ok(());
            }
            let (kx, ky) = (start_index(n, incx), start_index(n, incy));
            let upper = uplo == Uplo::Upper;
            if incx == 1 && incy == 1 {
                // Unit strides: the updated part of column j of A and the matching parts of x and y
                // are contiguous, so the update runs over three slices.
                let ld = a.get_shape()[0];
                let (xd, yd) = (x.get_data(), y.get_data());
                let ad = a.get_data_mut();
                for j in 0..n.unsigned_abs() as usize {
                    if xd[j] != zero || yd[j] != zero {
                        let temp1 = alpha * yd[j];
                        let temp2 = alpha * xd[j];
                        let (lo, hi) = if upper {
                            (0, j)
                        } else {
                            (j + 1, n.unsigned_abs() as usize)
                        };
                        let col = &mut ad[j * ld + lo..j * ld + hi];
                        for ((aij, &xi), &yi) in col.iter_mut().zip(&xd[lo..hi]).zip(&yd[lo..hi]) {
                            *aij = *aij - xi * temp1 + yi * temp2;
                        }
                    }
                }
                return Ok(());
            }
            let (mut jx, mut jy) = (kx, ky);
            for j in 1..=n {
                if x[jx] != zero || y[jy] != zero {
                    let temp1 = alpha * y[jy];
                    let temp2 = alpha * x[jx];
                    if upper {
                        let (mut ix, mut iy) = (kx, ky);
                        for i in 1..j {
                            a[(i, j)] = a[(i, j)] - x[ix] * temp1 + y[iy] * temp2;
                            ix += incx;
                            iy += incy;
                        }
                    } else {
                        let (mut ix, mut iy) = (jx + incx, jy + incy);
                        for i in j + 1..=n {
                            a[(i, j)] = a[(i, j)] - x[ix] * temp1 + y[iy] * temp2;
                            ix += incx;
                            iy += incy;
                        }
                    }
                }
                jx += incx;
                jy += incy;
            }
            Ok(())
        }

        /// Skew-symmetric matrix-matrix product `C := alpha*A*B + beta*C`
        /// (`Side::Left`) or `C := alpha*B*A + beta*C` (`Side::Right`).
        ///
        /// # Errors
        ///
        /// Validates `m` (3), `n` (4), `lda` (7), `ldb` (9) and `ldc` (12).
        pub fn $m(
            side: Side,
            uplo: Uplo,
            m: i32,
            n: i32,
            alpha: $t,
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            beta: $t,
            c: &mut FortranArray<$t>,
            ldc: i32,
        ) -> Result<()> {
            let left = side == Side::Left;
            let nrowa = if left { m } else { n };
            if m < 0 {
                return Err(LapackError::invalid_argument(3, "M must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            } else if lda < 1.max(nrowa) {
                return Err(LapackError::invalid_argument(7, "LDA is too small"));
            } else if ldb < 1.max(m) {
                return Err(LapackError::invalid_argument(
                    9,
                    "LDB must be at least max(1, M)",
                ));
            } else if ldc < 1.max(m) {
                return Err(LapackError::invalid_argument(
                    12,
                    "LDC must be at least max(1, M)",
                ));
            }
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            if m == 0 || n == 0 || (alpha == zero && beta == one) {
                return Ok(());
            }
            if alpha == zero {
                for j in 1..=n {
                    for i in 1..=m {
                        c[(i, j)] = if beta == zero { zero } else { beta * c[(i, j)] };
                    }
                }
                return Ok(());
            }
            let upper = uplo == Uplo::Upper;
            let (mu, nu) = (m.unsigned_abs() as usize, n.unsigned_abs() as usize);
            let (ldau, ldbu, ldcu) = (
                lda.unsigned_abs() as usize,
                ldb.unsigned_abs() as usize,
                ldc.unsigned_abs() as usize,
            );
            let (a, b) = (a.get_data(), b.get_data());
            let c = c.get_data_mut();
            if left {
                // The columns of C are independent: four go side by side, so that the chains of dependent operations
                // of their `temp2` sums overlap.
                let mut j = 0;
                while j + 4 <= nu {
                    let mut cols = c[j * ldcu..].chunks_mut(ldcu);
                    let cols: [&mut [$t]; 4] = core::array::from_fn(|_| {
                        &mut cols.next().expect("4 columns are left")[..mu]
                    });
                    let bs: [&[$t]; 4] = core::array::from_fn(|g| &b[(j + g) * ldbu..][..mu]);
                    skewsymm_left(upper, alpha, beta, a, ldau, bs, cols);
                    j += 4;
                }
                while j < nu {
                    let col = &mut c[j * ldcu..][..mu];
                    skewsymm_left(upper, alpha, beta, a, ldau, [&b[j * ldbu..][..mu]], [col]);
                    j += 1;
                }
            } else {
                for j in 0..nu {
                    let col = &mut c[j * ldcu..][..mu];
                    for x in col.iter_mut() {
                        *x = if beta == zero { zero } else { beta * *x };
                    }
                    // Term `l` is column `k` of B, the reference's `k < j` and then `k > j`.
                    let k_of = |l: usize| if l < j { l } else { l + 1 };
                    kernel::update::<$t, false>(
                        (mu, 1, nu - 1),
                        |l| &b[k_of(l) * ldbu..][..mu],
                        |l, _| {
                            let k = k_of(l);
                            Some(if k < j {
                                if upper {
                                    alpha * a[k + j * ldau]
                                } else {
                                    -(alpha * a[j + k * ldau])
                                }
                            } else if upper {
                                -(alpha * a[j + k * ldau])
                            } else {
                                alpha * a[k + j * ldau]
                            })
                        },
                        col,
                        ldcu,
                    );
                }
            }
            Ok(())
        }

        /// Skew-symmetric rank-2k update.
        ///
        /// # Errors
        ///
        /// Validates `n` (3), `k` (4), `lda` (7), `ldb` (9) and `ldc` (12).
        pub fn $r2k(
            uplo: Uplo,
            trans: Trans,
            n: i32,
            k: i32,
            alpha: $t,
            a: &FortranArray<$t>,
            lda: i32,
            b: &FortranArray<$t>,
            ldb: i32,
            beta: $t,
            c: &mut FortranArray<$t>,
            ldc: i32,
        ) -> Result<()> {
            let nota = trans == Trans::NoTranspose;
            let nrowa = if nota { n } else { k };
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if k < 0 {
                return Err(LapackError::invalid_argument(4, "K must be non-negative"));
            } else if lda < 1.max(nrowa) {
                return Err(LapackError::invalid_argument(7, "LDA is too small"));
            } else if ldb < 1.max(nrowa) {
                return Err(LapackError::invalid_argument(9, "LDB is too small"));
            } else if ldc < 1.max(n) {
                return Err(LapackError::invalid_argument(
                    12,
                    "LDC must be at least max(1, N)",
                ));
            }
            let (zero, one) = (0.0 as $t, 1.0 as $t);
            if n == 0 || ((alpha == zero || k == 0) && beta == one) {
                return Ok(());
            }
            let upper = uplo == Uplo::Upper;
            // the strictly triangular range of column `j`
            let span = |j: i32| if upper { 1..j } else { j + 1..n + 1 };
            if alpha == zero {
                for j in 1..=n {
                    for i in span(j) {
                        c[(i, j)] = if beta == zero { zero } else { beta * c[(i, j)] };
                    }
                }
                return Ok(());
            }
            let (ldau, ldbu, ldcu) = (lda as usize, ldb as usize, ldc as usize);
            let (ad, bd) = (a.get_data(), b.get_data());
            let cd = c.get_data_mut();
            // 0-based column range of the strictly triangular part of column `j`
            let rows = |j: i32| {
                let r = span(j);
                (r.start as usize - 1)..(r.end as usize - 1)
            };
            if nota {
                for j in 1..=n {
                    let r = rows(j);
                    let ccol = &mut cd[(j as usize - 1) * ldcu..][r.clone()];
                    if beta == zero {
                        ccol.fill(zero);
                    } else if beta != one {
                        for ci in ccol.iter_mut() {
                            *ci = beta * *ci;
                        }
                    }
                    for l in 1..=k {
                        let lu = l as usize - 1;
                        let (ajl, bjl) = (
                            ad[j as usize - 1 + lu * ldau],
                            bd[j as usize - 1 + lu * ldbu],
                        );
                        if ajl != zero || bjl != zero {
                            let temp1 = alpha * bjl;
                            let temp2 = alpha * ajl;
                            let (ac, bc) =
                                (&ad[lu * ldau..][r.clone()], &bd[lu * ldbu..][r.clone()]);
                            for ((ci, &ai), &bi) in ccol.iter_mut().zip(ac).zip(bc) {
                                *ci = *ci - ai * temp1 + bi * temp2;
                            }
                        }
                    }
                }
            } else {
                let ku = k as usize;
                for j in 1..=n {
                    let bj = &bd[(j as usize - 1) * ldbu..][..ku];
                    let aj = &ad[(j as usize - 1) * ldau..][..ku];
                    for i in span(j) {
                        let iu = i as usize - 1;
                        let (ai, bi) = (&ad[iu * ldau..][..ku], &bd[iu * ldbu..][..ku]);
                        let (mut temp1, mut temp2) = (zero, zero);
                        for l in 0..ku {
                            temp1 = temp1 + ai[l] * bj[l];
                            temp2 = temp2 + bi[l] * aj[l];
                        }
                        let ci = &mut cd[iu + (j as usize - 1) * ldcu];
                        *ci = if beta == zero {
                            -(alpha * temp1) + alpha * temp2
                        } else {
                            beta * *ci - alpha * temp1 + alpha * temp2
                        };
                    }
                }
            }
            Ok(())
        }
    };
}

skewsym_impl!(sskewsymv, sskewsyr2, sskewsymm, sskewsyr2k, f32);
skewsym_impl!(dskewsymv, dskewsyr2, dskewsymm, dskewsyr2k, f64);
