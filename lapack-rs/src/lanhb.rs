//! Norm of a complex Hermitian band matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanhb` returns the value of one of several norms of an `n` by `n`
//! complex Hermitian band matrix `A` with `k` super- or sub-diagonals,
//! stored in banded form, selected by [`Norm`] — see [`crate::lanhe`], which
//! this specialises to banded storage, and [`crate::lansb`] for the general
//! banded symmetric case.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle `ab` holds (same layout as [`crate::lansb`]).
//! - `n`: The order of `A`. When `n = 0`, `lanhb` is zero.
//! - `k`: The number of super- (upper) or sub- (lower) diagonals, `k >= 0`.
//! - `ab`: The band, `(k+1)` by `n`. The imaginary part of the diagonal is
//!   never read — it is assumed to be zero, as the reference documents.
//! - `ldab`: Leading dimension of `ab`, `>= k+1`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! As with [`crate::lanhe`] and [`crate::lanhp`], the diagonal is
//! real-part-only and its Frobenius contribution is folded in by hand rather
//! than through `*lassq` — even though the diagonal-to-diagonal stride here
//! *is* constant (unlike packed storage), a strided `*lassq` call would pull
//! in the imaginary part too, which the reference deliberately never reads.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, zlassq};
use crate::options::{Norm, Uplo};

/// Complex Single Precision implementation of lanhb
#[must_use]
pub fn clanhb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<num::complex::Complex<f32>>,
    ldab: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lanhb(norm, uplo, n, k, ab, ldab, work, classq)
}

/// Complex Double Precision implementation of lanhb
#[must_use]
pub fn zlanhb(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    k: i32,
    ab: &FortranArray<num::complex::Complex<f64>>,
    ldab: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lanhb(norm, uplo, n, k, ab, ldab, work, zlassq)
}

/// 0-based `(row_start, len)` of the referenced band in column `j` (0-based),
/// and the 0-based row of the diagonal (constant across columns). See
/// [`crate::lansb`]'s identical helper for the derivation.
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

/// One step of the classic scaled-sum-of-squares update. See
/// [`crate::lansp`]'s identical helper for why this can't just be `*lassq`.
fn fold_component<R: RealScalar>(scale: &mut R, sum: &mut R, val: R) {
    let zero = R::zero();
    if val == zero {
        return;
    }
    let absa = val.abs();
    if *scale < absa {
        let ratio = *scale / absa;
        *sum = R::one() + *sum * (ratio * ratio);
        *scale = absa;
    } else {
        let ratio = absa / *scale;
        *sum += ratio * ratio;
    }
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine, used for the strict off-diagonal band only.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `nu`/`ku`, which are `n.unsigned_abs()`/`k.unsigned_abs()` of the
/// original `i32` arguments.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lanhb<T, R>(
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
        // max(abs(A(i,j))), with the diagonal taken as |Re(A(j,j))|.
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let (start, len, diag) = band(uplo, nu, ku, j);
                let strict = len - 1;
                match uplo {
                    Uplo::Upper => {
                        for &v in &ab_data[j * ldabu + start..][..strict] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                        let sum = ab_data[j * ldabu + diag].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                    }
                    Uplo::Lower => {
                        let sum = ab_data[j * ldabu + diag].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                        for &v in &ab_data[j * ldabu + diag + 1..][..strict] {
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
        // normI(A) = norm1(A), since A is Hermitian.
        Norm::One | Norm::Inf => {
            let work_slice = &mut work.get_data_mut()[..nu];
            for wi in work_slice.iter_mut() {
                *wi = zero;
            }
            match uplo {
                Uplo::Upper => {
                    for j in 0..nu {
                        let (start, len, diag) = band(uplo, nu, ku, j);
                        let strict = len - 1;
                        let mut sum = zero;
                        for (idx, &v) in ab_data[j * ldabu + start..][..strict].iter().enumerate()
                        {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[j - strict + idx] += absa;
                        }
                        work_slice[j] = sum + ab_data[j * ldabu + diag].real_part().abs();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let (_, len, diag) = band(uplo, nu, ku, j);
                        let strict = len - 1;
                        let mut sum = work_slice[j] + ab_data[j * ldabu + diag].real_part().abs();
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
        // sqrt(sum |a_ij|^2), the strict band via `lassq`, the diagonal
        // folded in by hand over its real part only.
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
            for j in 0..nu {
                let d = ab_data[j * ldabu + diag_row];
                fold_component(&mut scale, &mut sum, d.real_part());
            }
            scale * sum.sqrt()
        }
    }
}
