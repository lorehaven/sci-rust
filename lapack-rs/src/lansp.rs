//! Norm of a symmetric matrix in packed storage (real or complex — for the
//! complex Hermitian norm, see [`crate::lanhp`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lansp` returns the value of one of several norms of an `n` by `n`
//! symmetric matrix `A` stored in packed form, selected by [`Norm`] — see
//! [`crate::lansy`], which this specialises to packed storage.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle `ap` holds.
//! - `n`: The order of `A`. When `n = 0`, `lansp` is zero.
//! - `ap`: The packed triangle, column by column, length `n(n+1)/2`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! Packed columns are contiguous by construction (column `j`, 0-based, is
//! `ap[j(j+1)/2 .. j(j+1)/2 + j+1]` for [`Uplo::Upper`], `ap[jn - j(j-1)/2 ..
//! .. + (n-j)]` for [`Uplo::Lower`]), so each column is sliced directly rather
//! than walked with a running Fortran-style offset — the closed forms are
//! exact integer arithmetic, so this changes nothing about which elements are
//! read or in what order. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Norm, Uplo};

/// Real Single Precision implementation of lansp
#[must_use]
pub fn slansp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansp(norm, uplo, n, ap, work, slassq)
}

/// Real Double Precision implementation of lansp
#[must_use]
pub fn dlansp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansp(norm, uplo, n, ap, work, dlassq)
}

/// Complex Single Precision implementation of lansp
#[must_use]
pub fn clansp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f32>>,
    work: &mut FortranArray<f32>,
) -> f32 {
    lansp(norm, uplo, n, ap, work, classq)
}

/// Complex Double Precision implementation of lansp
#[must_use]
pub fn zlansp(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<num_core::complex::Complex<f64>>,
    work: &mut FortranArray<f64>,
) -> f64 {
    lansp(norm, uplo, n, ap, work, zlassq)
}

/// 0-based `(offset, len)` of packed column `j` (0-based), i.e. the slice of
/// `ap` holding that column of the referenced triangle. Lower's offset is
/// `sum_{i=0}^{j-1} (n - i) = j*n - j*(j-1)/2`; `saturating_sub` only avoids
/// the `usize` underflow at `j = 0`, where the whole term is 0 regardless.
const fn col(uplo: Uplo, n: usize, j: usize) -> (usize, usize) {
    match uplo {
        Uplo::Upper => (j * (j + 1) / 2, j + 1),
        Uplo::Lower => (j * n - j * j.saturating_sub(1) / 2, n - j),
    }
}

/// One step of the classic (pre-three-bin) scaled-sum-of-squares update,
/// folding a single already-nonnegative component into `(scale, sum)` in
/// place — skipped entirely when `val` is exactly zero, matching the
/// reference's `IF (X.NE.ZERO)` guard. Used only where the reference inlines
/// this by hand instead of calling `*lassq` (see the `Frobenius` arm below).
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

/// Generic kernel, shared by the real and complex forms. `lassq` is the
/// precision-specific scaled-sum-of-squares routine.
///
/// The `usize -> i32` casts below are lossless: every length here is bounded
/// by `nu`, which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lansp<T, R>(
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
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let (off, len) = col(uplo, nu, j);
                for &v in &ap_data[off..][..len] {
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
                        let (off, len) = col(uplo, nu, j);
                        let mut sum = zero;
                        for (i, &v) in ap_data[off..][..len - 1].iter().enumerate() {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[i] += absa;
                        }
                        work_slice[j] = sum + ap_data[off + len - 1].modulus();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let (off, len) = col(uplo, nu, j);
                        let mut sum = work_slice[j] + ap_data[off].modulus();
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
        // sqrt(sum |a_ij|^2), overflow-safe via a scaled sum of squares.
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
            // The diagonal-to-diagonal stride isn't constant in packed
            // storage, so the reference cannot call `*lassq` here (it needs a
            // fixed `incx`) and instead inlines that routine's classic
            // scale/sumsq update by hand, real part then imaginary part —
            // reproduced verbatim by `fold_component` below.
            for j in 0..nu {
                let (off, len) = col(uplo, nu, j);
                let diag_idx = match uplo {
                    Uplo::Upper => off + len - 1,
                    Uplo::Lower => off,
                };
                let d = ap_data[diag_idx];
                fold_component(&mut scale, &mut sum, d.real_part());
                fold_component(&mut scale, &mut sum, d.imag_part());
            }
            scale * sum.sqrt()
        }
    }
}
