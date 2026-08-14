//! Norm of a symmetric band matrix (real or complex — for the complex
//! Hermitian norm, see [`crate::lanhb`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lansb` returns the value of one of several norms of an `n` by `n`
//! symmetric band matrix `A` with `k` super- or sub-diagonals, stored in
//! banded form, selected by [`Norm`] — see [`crate::lansy`], which this
//! specialises to banded storage.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle `ab` holds — [`Uplo::Upper`] stores
//!   `AB(k+1+i-j, j) = A(i,j)` for `max(1,j-k) <= i <= j`; [`Uplo::Lower`]
//!   stores `AB(1+i-j, j) = A(i,j)` for `j <= i <= min(n,j+k)`.
//! - `n`: The order of `A`. When `n = 0`, `lansb` is zero.
//! - `k`: The number of super- (upper) or sub- (lower) diagonals, `k >= 0`.
//! - `ab`: The band, `(k+1)` by `n`.
//! - `ldab`: Leading dimension of `ab`, `>= k+1`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! The diagonal sits at a fixed row of `ab` regardless of column — row `k`
//! (0-based) for [`Uplo::Upper`], row `0` for [`Uplo::Lower`] — so unlike
//! [`crate::lansp`]'s packed storage, the diagonal-to-diagonal stride is
//! constant (`ldab`) and the Frobenius norm folds it in with a single
//! strided [`crate::lassq`] call, exactly as [`crate::lansy`] does. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Norm, Uplo};

/// Real Single Precision implementation of lansb
#[must_use]
pub fn slansb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<f32>,
    ldab: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansb(norm, uplo, n, k, ab, ldab, work, slassq)
}

/// Real Double Precision implementation of lansb
#[must_use]
pub fn dlansb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<f64>,
    ldab: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansb(norm, uplo, n, k, ab, ldab, work, dlassq)
}

/// Complex Single Precision implementation of lansb
#[must_use]
pub fn clansb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<num::complex::Complex<f32>>,
    ldab: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansb(norm, uplo, n, k, ab, ldab, work, classq)
}

/// Complex Double Precision implementation of lansb
#[must_use]
pub fn zlansb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<num::complex::Complex<f64>>,
    ldab: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansb(norm, uplo, n, k, ab, ldab, work, zlassq)
}

/// 0-based `(row_start, len)` of the referenced band in column `j` (0-based),
/// and the 0-based row of the diagonal (constant across columns).
const fn band(uplo: Uplo, n: usize, k: usize, j: usize) -> (usize, usize, usize) {
    match uplo {
        Uplo::Upper => {
            let len = if j + 1 < k + 1 { j + 1 } else { k + 1 };
            (k + 1 - len, len, k)
        }
        Uplo::Lower => {
            let rem = n - j;
            let len = if rem < k + 1 { rem } else { k + 1 };
            (0, len, 0)
        }
    }
}

/// Generic kernel, shared by the real and complex forms. `lassq` is the
/// precision-specific scaled-sum-of-squares routine.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `nu`/`ku`, which are `n.unsigned_abs()`/`k.unsigned_abs()` of the
/// original `i32` arguments.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lansb<T, R>(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<T>,
    ldab: i32,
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
    let ku = k.unsigned_abs() as usize;
    let ldabu = ldab.unsigned_abs() as usize;
    let ab_data = ab.get_data();
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let (start, len, _) = band(uplo, nu, ku, j);
                for &v in &ab_data[j * ldabu + start..][..len] {
                    let sum = v.modulus();
                    if value < sum || sum.is_nan() {
                        value = sum;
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
                        let (start, len, diag) = band(uplo, nu, ku, j);
                        let mut sum = zero;
                        let strict = len - 1;
                        for (idx, &v) in ab_data[j * ldabu + start..][..strict].iter().enumerate()
                        {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[j - strict + idx] += absa;
                        }
                        work_slice[j] = sum + ab_data[j * ldabu + diag].modulus();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let (_, len, diag) = band(uplo, nu, ku, j);
                        let mut sum = work_slice[j] + ab_data[j * ldabu + diag].modulus();
                        let strict = len - 1;
                        for (idx, &v) in
                            ab_data[j * ldabu + diag + 1..][..strict].iter().enumerate()
                        {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[j + 1 + idx] += absa;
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
            if ku > 0 {
                match uplo {
                    Uplo::Upper => {
                        for j in 1..nu {
                            let (start, len, _) = band(uplo, nu, ku, j);
                            let strict = len - 1;
                            let seg =
                                FortranArray::new(&ab_data[j * ldabu + start..][..strict], &[
                                    strict,
                                ]);
                            lassq(strict as i32, &seg, 1, &mut scale, &mut sum);
                        }
                    }
                    Uplo::Lower => {
                        for j in 0..nu - 1 {
                            let (_, len, diag) = band(uplo, nu, ku, j);
                            let strict = len - 1;
                            let seg = FortranArray::new(
                                &ab_data[j * ldabu + diag + 1..][..strict],
                                &[strict],
                            );
                            lassq(strict as i32, &seg, 1, &mut scale, &mut sum);
                        }
                    }
                }
                sum += sum;
            }
            let diag_row = match uplo {
                Uplo::Upper => ku,
                Uplo::Lower => 0,
            };
            let diag = FortranArray::new(&ab_data[diag_row..], &[ab_data.len() - diag_row]);
            lassq(n, &diag, ldab, &mut scale, &mut sum);
            scale * sum.sqrt()
        }
    }
}
