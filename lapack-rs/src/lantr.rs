//! Norm of a triangular or trapezoidal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lantr` returns the value of one of several norms of an `m` by `n`
//! triangular or trapezoidal matrix `A`, selected by [`Norm`] — see
//! [`crate::lange`] for the general (rectangular, full) case this
//! specialises. Only the triangle selected by [`Uplo`] is referenced, and
//! when [`Diag::Unit`] the diagonal is taken to be all ones without being
//! read.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle of `A` holds the matrix (`A` is trapezoidal —
//!   `m != n` is allowed — but only ever triangular on the square part).
//! - `diag`: Whether the diagonal is stored ([`Diag::NonUnit`]) or assumed to
//!   be all ones ([`Diag::Unit`]).
//! - `m`: The number of rows. When `min(m, n) = 0`, `lantr` is zero.
//! - `n`: The number of columns.
//! - `a`: The `m` by `n` matrix, referenced only in the triangle `uplo`
//!   selects (and never on the diagonal when `diag` is [`Diag::Unit`]).
//! - `lda`: Leading dimension of `A`.
//! - `work`: Scratch of length at least `m`, referenced only for
//!   [`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! [`Diag::Unit`] seeds every accumulator with the `min(m, n)` implicit
//! diagonal ones already folded in — `1` for [`Norm::Max`] (a floor, since a
//! stored entry could still be smaller), `1` per column for
//! [`Norm::One`]/[`Norm::Inf`], and `(1, min(m, n))` as the initial
//! `(scale, sumsq)` pair for [`Norm::Frobenius`] — exactly mirroring the
//! reference's `VALUE = ONE` / `SUM = ONE` / `SCALE = ONE, SUM =
//! REAL(MIN(M,N))` seeds. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Diag, Norm, Uplo};

/// Real Single Precision implementation of lantr
#[must_use]
pub fn slantr(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lantr(norm, uplo, diag, m, n, a, lda, work, slassq)
}

/// Real Double Precision implementation of lantr
#[must_use]
pub fn dlantr(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lantr(norm, uplo, diag, m, n, a, lda, work, dlassq)
}

/// Complex Single Precision implementation of lantr
#[must_use]
pub fn clantr(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lantr(norm, uplo, diag, m, n, a, lda, work, classq)
}

/// Complex Double Precision implementation of lantr
#[must_use]
pub fn zlantr(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lantr(norm, uplo, diag, m, n, a, lda, work, zlassq)
}

/// Generic kernel, shared by the real and complex forms. `lassq` is the
/// precision-specific scaled-sum-of-squares routine.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `mu`/`nu`, which are `m.unsigned_abs()`/`n.unsigned_abs()` of the
/// original `i32` arguments.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lantr<T, R>(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a: &FortranArray<T>,
    lda: i32,
    work: &mut FortranArray<R>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut R, &mut R),
) -> R
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let ldau = lda.unsigned_abs() as usize;
    lantr_at(
        norm,
        uplo,
        diag,
        m,
        n,
        a.get_data(),
        |j| j * ldau + j,
        work,
        lassq,
    )
}

/// [`lantr`] on any storage: `dg(j)` is the position of `A(j, j)` (0-based) and the entries of a column
/// are contiguous (a full matrix, or a packed triangle).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn lantr_at<T, R>(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    m: i32,
    n: i32,
    a_data: &[T],
    dg: impl Fn(usize) -> usize,
    work: &mut FortranArray<R>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut R, &mut R),
) -> R
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let zero = R::zero();
    let one = R::one();
    let mu = m.unsigned_abs() as usize;
    let nu = n.unsigned_abs() as usize;
    if mu.min(nu) == 0 {
        return zero;
    }
    let min_mn = mu.min(nu);
    let unit = diag == Diag::Unit;
    match norm {
        // max(abs(A(i,j))), seeded at 1 when the diagonal is implicit.
        Norm::Max => {
            let mut value = if unit { one } else { zero };
            match (uplo, unit) {
                (Uplo::Upper, true) => {
                    for j in 0..nu {
                        for &v in &a_data[dg(j) - j..][..mu.min(j)] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                    }
                }
                (Uplo::Upper, false) => {
                    for j in 0..nu {
                        for &v in &a_data[dg(j) - j..][..mu.min(j + 1)] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                    }
                }
                (Uplo::Lower, true) => {
                    for j in 0..min_mn {
                        for &v in &a_data[dg(j) + 1..][..mu - j - 1] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                    }
                }
                (Uplo::Lower, false) => {
                    for j in 0..min_mn {
                        for &v in &a_data[dg(j)..][..mu - j] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                    }
                }
            }
            value
        }
        // Largest absolute column sum, each seeded at 1 when its diagonal
        // entry is implicit and actually present (column < min(m,n)).
        Norm::One => {
            let mut value = zero;
            match uplo {
                Uplo::Upper => {
                    for j in 0..nu {
                        let sum = if unit && j < mu {
                            a_data[dg(j) - j..][..j]
                                .iter()
                                .fold(one, |acc, &v| acc + v.modulus())
                        } else {
                            a_data[dg(j) - j..][..mu.min(j + 1)]
                                .iter()
                                .fold(zero, |acc, &v| acc + v.modulus())
                        };
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                    }
                }
                Uplo::Lower => {
                    for j in 0..min_mn {
                        let sum = if unit {
                            a_data[dg(j) + 1..][..mu - j - 1]
                                .iter()
                                .fold(one, |acc, &v| acc + v.modulus())
                        } else {
                            a_data[dg(j)..][..mu - j]
                                .iter()
                                .fold(zero, |acc, &v| acc + v.modulus())
                        };
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                    }
                }
            }
            value
        }
        // Largest absolute row sum, accumulated in `work`.
        Norm::Inf => {
            let work_slice = &mut work.get_data_mut()[..mu];
            match uplo {
                Uplo::Upper => {
                    for wi in work_slice.iter_mut() {
                        *wi = if unit { one } else { zero };
                    }
                    for j in 0..nu {
                        let len = if unit { mu.min(j) } else { mu.min(j + 1) };
                        for (wi, &v) in work_slice[..len]
                            .iter_mut()
                            .zip(&a_data[dg(j) - j..][..len])
                        {
                            *wi += v.modulus();
                        }
                    }
                }
                Uplo::Lower => {
                    for (i, wi) in work_slice.iter_mut().enumerate() {
                        *wi = if unit && i < min_mn { one } else { zero };
                    }
                    for j in 0..min_mn {
                        let (start, len) = if unit {
                            (j + 1, mu - j - 1)
                        } else {
                            (j, mu - j)
                        };
                        for (wi, &v) in work_slice[start..][..len]
                            .iter_mut()
                            .zip(&a_data[dg(j) + start - j..][..len])
                        {
                            *wi += v.modulus();
                        }
                    }
                }
            }
            let mut value = zero;
            for &sum in work_slice.iter() {
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
            value
        }
        // sqrt(sum |a_ij|^2), seeded at (1, min(m,n)) when the diagonal is
        // implicit -- `min(m,n)` unit entries, each contributing 1^2.
        Norm::Frobenius => {
            let (mut scale, mut sum) = if unit {
                (one, R::from(min_mn).unwrap())
            } else {
                (zero, one)
            };
            match uplo {
                Uplo::Upper => {
                    let start_j = usize::from(unit);
                    for j in start_j..nu {
                        let len = if unit { mu.min(j) } else { mu.min(j + 1) };
                        let col = FortranArray::new(&a_data[dg(j) - j..][..len], &[len]);
                        lassq(len as i32, &col, 1, &mut scale, &mut sum);
                    }
                }
                Uplo::Lower => {
                    for j in 0..min_mn {
                        let (start, len) = if unit {
                            (j + 1, mu - j - 1)
                        } else {
                            (j, mu - j)
                        };
                        let col = FortranArray::new(&a_data[dg(j) + start - j..][..len], &[len]);
                        lassq(len as i32, &col, 1, &mut scale, &mut sum);
                    }
                }
            }
            scale * sum.sqrt()
        }
    }
}
