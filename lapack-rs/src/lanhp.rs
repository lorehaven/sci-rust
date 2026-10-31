//! Norm of a complex Hermitian matrix in packed storage.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanhp` returns the value of one of several norms of an `n` by `n`
//! complex Hermitian matrix `A` stored in packed form, selected by [`Norm`]
//! — see [`crate::lanhe`], which this specialises to packed storage, and
//! [`crate::lansp`] for the general packed symmetric case.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle `ap` holds.
//! - `n`: The order of `A`. When `n = 0`, `lanhp` is zero.
//! - `ap`: The packed triangle, column by column, length `n(n+1)/2`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! As with [`crate::lanhe`], the diagonal is assumed real: every diagonal
//! contribution to the max/row-sum norms uses `|Re(a_jj)|`. The Frobenius
//! norm's diagonal fold is real-part-only too (unlike [`crate::lansp`], which
//! folds both parts) — see [`crate::lansp`] for why it must be done by hand
//! rather than through `*lassq`. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, zlassq};
use crate::options::{Norm, Uplo};

/// Complex Single Precision implementation of lanhp
#[must_use]
pub fn clanhp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<f32>,
) -> f32 {
    lanhp(norm, uplo, n, ap, work, classq)
}

/// Complex Double Precision implementation of lanhp
#[must_use]
pub fn zlanhp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<f64>,
) -> f64 {
    lanhp(norm, uplo, n, ap, work, zlassq)
}

/// 0-based `(offset, len)` of packed column `j` (0-based). See
/// [`crate::lansp`]'s identical helper for the derivation.
const fn col(uplo: Uplo, n: usize, j: usize) -> (usize, usize) {
    match uplo {
        Uplo::Upper => (j * (j + 1) / 2, j + 1),
        Uplo::Lower => (j * n - j * j.saturating_sub(1) / 2, n - j),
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
/// routine, used for the strict off-diagonal triangle only.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `nu`, which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lanhp<T, R>(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<T>,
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
    let ap_data = ap.get_data();
    match norm {
        // max(abs(A(i,j))), with the diagonal taken as |Re(A(j,j))|.
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let (off, len) = col(uplo, nu, j);
                match uplo {
                    Uplo::Upper => {
                        for &v in &ap_data[off..][..len - 1] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                        let sum = ap_data[off + len - 1].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                    }
                    Uplo::Lower => {
                        let sum = ap_data[off].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                        for &v in &ap_data[off + 1..][..len - 1] {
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
                        let (off, len) = col(uplo, nu, j);
                        let mut sum = zero;
                        for (i, &v) in ap_data[off..][..len - 1].iter().enumerate() {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[i] += absa;
                        }
                        work_slice[j] = sum + ap_data[off + len - 1].real_part().abs();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let (off, len) = col(uplo, nu, j);
                        let mut sum = work_slice[j] + ap_data[off].real_part().abs();
                        for (k, &v) in ap_data[off + 1..][..len - 1].iter().enumerate() {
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
        // sqrt(sum |a_ij|^2), the strict triangle via `lassq`, the diagonal
        // folded in by hand over its real part only.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            match uplo {
                Uplo::Upper => {
                    for j in 1..nu {
                        let (off, len) = col(uplo, nu, j);
                        let strict = len - 1;
                        let seg = FortranArray::new(&ap_data[off..][..strict], &[strict]);
                        lassq(strict as i32, &seg, 1, &mut scale, &mut sum);
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu - 1 {
                        let (off, len) = col(uplo, nu, j);
                        let strict = len - 1;
                        let seg = FortranArray::new(&ap_data[off + 1..][..strict], &[strict]);
                        lassq(strict as i32, &seg, 1, &mut scale, &mut sum);
                    }
                }
            }
            sum += sum;
            for j in 0..nu {
                let (off, len) = col(uplo, nu, j);
                let diag_idx = match uplo {
                    Uplo::Upper => off + len - 1,
                    Uplo::Lower => off,
                };
                fold_component(&mut scale, &mut sum, ap_data[diag_idx].real_part());
            }
            scale * sum.sqrt()
        }
    }
}
