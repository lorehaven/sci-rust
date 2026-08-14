//! Norm of a complex Hermitian matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanhe` returns the value of one of several norms of an `n` by `n`
//! complex Hermitian matrix `A`, selected by [`Norm`] — see [`crate::lansy`]
//! for the general symmetric case this specialises. Only the triangle of `A`
//! selected by [`Uplo`] is referenced.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `uplo`: Which triangle of `A` holds the matrix.
//! - `n`: The order of `A`. When `n = 0`, `lanhe` is zero.
//! - `a`: The `n` by `n` Hermitian matrix, referenced only in the triangle
//!   `uplo` selects.
//! - `lda`: Leading dimension of `A`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::One`]/[`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! Unlike [`crate::lansy`], the diagonal is assumed real: every diagonal
//! contribution to the max/row-sum norms uses `|Re(a_jj)|`, not the full
//! modulus. The Frobenius norm sums the strict triangle through
//! [`crate::lassq`] exactly as `lansy` does, doubles it, then folds in the
//! diagonal with a **hand-written** scaled-sum-of-squares step (mirroring
//! `lassq`'s own inner update) over `|Re(a_jj)|`, skipping any diagonal entry
//! that is exactly zero — matching the reference's `IF (REAL(A(I,I)).NE.ZERO)`
//! guard to the last bit. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, zlassq};
use crate::options::{Norm, Uplo};

/// Complex Single Precision implementation of lanhe
#[must_use]
pub fn clanhe(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lanhe(norm, uplo, n, a, lda, work, classq)
}

/// Complex Double Precision implementation of lanhe
#[must_use]
pub fn zlanhe(
    norm: Norm,
    uplo: Uplo,
    n: i32,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lanhe(norm, uplo, n, a, lda, work, zlassq)
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine, used for the strict off-diagonal triangle only.
///
/// The `usize -> i32` casts of `j`/`nu - j - 1` below are lossless: both are
/// bounded by `nu`, which is `n.unsigned_abs()` of the original `i32 n`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lanhe<T, R>(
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
        // max(abs(A(i,j))), with the diagonal taken as |Re(A(j,j))|.
        Norm::Max => {
            let mut value = zero;
            match uplo {
                Uplo::Upper => {
                    for j in 0..nu {
                        for &v in &a_data[j * ldau..][..j] {
                            let sum = v.modulus();
                            if value < sum || sum.is_nan() {
                                value = sum;
                            }
                        }
                        let sum = a_data[j * ldau + j].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let sum = a_data[j * ldau + j].real_part().abs();
                        if value < sum || sum.is_nan() {
                            value = sum;
                        }
                        for &v in &a_data[j * ldau + j + 1..][..nu - j - 1] {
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
                        let mut sum = zero;
                        for (i, &v) in a_data[j * ldau..][..j].iter().enumerate() {
                            let absa = v.modulus();
                            sum += absa;
                            work_slice[i] += absa;
                        }
                        work_slice[j] = sum + a_data[j * ldau + j].real_part().abs();
                    }
                }
                Uplo::Lower => {
                    for j in 0..nu {
                        let mut sum = work_slice[j] + a_data[j * ldau + j].real_part().abs();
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
        // sqrt(sum |a_ij|^2), the strict triangle via `lassq`, the diagonal
        // folded in by hand over its real part only.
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
            for i in 0..nu {
                let d = a_data[i * ldau + i].real_part();
                if d != zero {
                    let absa = d.abs();
                    if scale < absa {
                        let ratio = scale / absa;
                        sum = R::one() + sum * (ratio * ratio);
                        scale = absa;
                    } else {
                        let ratio = absa / scale;
                        sum += ratio * ratio;
                    }
                }
            }
            scale * sum.sqrt()
        }
    }
}
