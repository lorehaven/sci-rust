//! Norm of a symmetric matrix (real or complex — for the complex Hermitian
//! norm, see [`crate::lanhe`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lansy` returns the value of one of several norms of an `n` by `n`
//! symmetric matrix `A`, selected by [`Norm`]:
//! - [`Norm::Max`] — `max|a_ij|` (not a true matrix norm).
//! - [`Norm::One`] / [`Norm::Inf`] — the largest absolute row (equivalently
//!   column) sum; the two coincide for a symmetric matrix.
//! - [`Norm::Frobenius`] — `sqrt(sum |a_ij|^2)`.
//!
//! Only the triangle of `A` selected by [`Uplo`] is referenced; the other is
//! not read.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle of `A` holds the matrix.
//! - `n`: The order of `A`. When `n = 0`, `lansy` is zero.
//! - `a`: The `n` by `n` symmetric matrix, referenced only in the triangle
//!   `uplo` selects.
//! - `lda`: Leading dimension of `A`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`] (row-sum accumulation). Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! For complex `A` every absolute value — diagonal included — is the true
//! modulus (`Scalar::modulus`); the diagonal is **not** assumed real, unlike
//! [`crate::lanhe`]. The Frobenius norm sums each off-diagonal triangle once
//! through [`crate::lassq`] (each contiguous column segment strictly inside
//! the triangle), doubles it (each off-diagonal entry contributes to a row
//! *and* a column), then folds in the diagonal via one more `lassq` call with
//! `incx = lda + 1`, matching the reference's accumulation order to the last
//! bit. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Norm, Uplo};

/// Real Single Precision implementation of lansy
#[must_use]
pub fn slansy(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansy(norm, uplo, n, a, lda, work, slassq)
}

/// Real Double Precision implementation of lansy
#[must_use]
pub fn dlansy(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansy(norm, uplo, n, a, lda, work, dlassq)
}

/// Complex Single Precision implementation of lansy
#[must_use]
pub fn clansy(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansy(norm, uplo, n, a, lda, work, classq)
}

/// Complex Double Precision implementation of lansy
#[must_use]
pub fn zlansy(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansy(norm, uplo, n, a, lda, work, zlassq)
}

/// Generic kernel, shared by the real and complex forms. `lassq` is the
/// precision-specific scaled-sum-of-squares routine.
///
/// The `usize -> i32` casts of `j`/`nu - j - 1` below are lossless: both are
/// bounded by `nu`, which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lansy<T, R>(
    norm: Norm,
    uplo: Uplo,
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
    let zero = R::zero();
    if n == 0 {
        return zero;
    }
    let nu = n.unsigned_abs() as usize;
    let ldau = lda.unsigned_abs() as usize;
    let a_data = a.get_data();
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut value = zero;
            match uplo {
                Uplo::Upper => {
                    for j in 0..nu {
                        for &v in &a_data[j * ldau..][..=j] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        for &v in &a_data[j * ldau + j..][..nu - j] {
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
        // normI(A) = norm1(A), since A is symmetric.
        Norm::One | Norm::Inf => {
            let work_slice = &mut work.get_data_mut()[..nu];
            for wi in work_slice.iter_mut() {
                *wi = zero;
            }
            match uplo {
                Uplo::Upper => {
                    for j in 0..nu {
                        let mut sum = zero;
                        for (i, &v) in a_data[j * ldau..][..j].iter().enumerate() {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[i] += absa;
                        }
                        work_slice[j] = sum + a_data[j * ldau + j].modulus();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let mut sum = work_slice[j] + a_data[j * ldau + j].modulus();
                        for (k, &v) in a_data[j * ldau + j + 1..][..nu - j - 1].iter().enumerate()
                        {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[j + 1 + k] += absa;
                        }
                        work_slice[j] = sum;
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
        // sqrt(sum |a_ij|^2), overflow-safe via a scaled sum of squares.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            match uplo {
                Uplo::Upper => {
                    for j in 1..nu {
                        let col = FortranArray::new(&a_data[j * ldau..][..j], &[j]);
                        lassq(j as i32, &col, 1, &mut scale, &mut sum);
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu - 1 {
                        let len = nu - j - 1;
                        let col = FortranArray::new(&a_data[j * ldau + j + 1..][..len], &[len]);
                        lassq((nu - j - 1) as i32, &col, 1, &mut scale, &mut sum);
                    }
                }
            }
            sum += sum;
            let diag = FortranArray::new(a_data, &[a_data.len()]);
            lassq(n, &diag, lda + 1, &mut scale, &mut sum);
            scale * sum.sqrt()
        }
    }
}
