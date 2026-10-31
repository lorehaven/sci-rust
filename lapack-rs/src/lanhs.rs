//! Norm of an upper Hessenberg matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanhs` returns the value of one of several norms of an `n` by `n` upper
//! Hessenberg matrix `A`, selected by [`Norm`] — see [`crate::lange`] for the
//! general case this specialises. Only the referenced part of `A` — rows `1`
//! through `min(n, j+1)` of column `j` — is read; the strict lower triangle
//! below the first subdiagonal is not.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `n`: The order of `A`. When `n = 0`, `lanhs` is zero.
//! - `a`: The `n` by `n` upper Hessenberg matrix.
//! - `lda`: Leading dimension of `A`.
//! - `work`: Scratch of length at least `n`, referenced only for
//!   [`Norm::Inf`]. Ignored otherwise.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! Unlike `lange`, the one-norm and infinity-norm are **not** symmetric
//! shortcuts of each other here (the matrix isn't symmetric), so both are
//! computed independently, each over the Hessenberg band. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

/// Real Single Precision implementation of lanhs
#[must_use]
pub fn slanhs(
    norm: Norm,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lanhs(norm, n, a, lda, work, slassq)
}

/// Real Double Precision implementation of lanhs
#[must_use]
pub fn dlanhs(
    norm: Norm,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lanhs(norm, n, a, lda, work, dlassq)
}

/// Complex Single Precision implementation of lanhs
#[must_use]
pub fn clanhs(
    norm: Norm,
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f32>>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lanhs(norm, n, a, lda, work, classq)
}

/// Complex Double Precision implementation of lanhs
#[must_use]
pub fn zlanhs(
    norm: Norm,
    n: i32,
    a: &FortranArray<num_core::complex::Complex<f64>>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lanhs(norm, n, a, lda, work, zlassq)
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn lanhs<T, R>(
    norm: Norm,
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
        // max(abs(A(i,j))), over rows 1..=min(n, j+1) of each column.
        Norm::Max => {
            let mut value = zero;
            for j in 0..nu {
                let rows = (j + 2).min(nu);
                for &v in &a_data[j * ldau..][..rows] {
                    let sum = v.modulus();
                    if value < sum || sum.is_nan() {
                        value = sum;
                    }
                }
            }
            value
        }
        // Largest absolute column sum over the Hessenberg band.
        Norm::One => {
            let mut value = zero;
            for j in 0..nu {
                let rows = (j + 2).min(nu);
                let mut sum = zero;
                for &v in &a_data[j * ldau..][..rows] {
                    sum += v.modulus();
                }
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
            value
        }
        // Largest absolute row sum, accumulated in `work`.
        Norm::Inf => {
            let work_slice = &mut work.get_data_mut()[..nu];
            for wi in work_slice.iter_mut() {
                *wi = zero;
            }
            for j in 0..nu {
                let rows = (j + 2).min(nu);
                for (wi, &v) in work_slice[..rows]
                    .iter_mut()
                    .zip(&a_data[j * ldau..][..rows])
                {
                    *wi += v.modulus();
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
        // sqrt(sum |a_ij|^2), one `lassq` call per column over the band.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            for j in 0..nu {
                let rows = (j + 2).min(nu);
                let col = FortranArray::new(&a_data[j * ldau..][..rows], &[rows]);
                lassq(rows as i32, &col, 1, &mut scale, &mut sum);
            }
            scale * sum.sqrt()
        }
    }
}
