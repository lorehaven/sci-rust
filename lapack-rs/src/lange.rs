//! Norm of a general rectangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lange` returns the value of one of several norms of a general `m` by `n`
//! matrix `A`, selected by [`Norm`]:
//! - [`Norm::Max`] — `max|a_ij|` (not a true matrix norm).
//! - [`Norm::One`] — the largest absolute column sum.
//! - [`Norm::Inf`] — the largest absolute row sum.
//! - [`Norm::Frobenius`] — `sqrt(sum |a_ij|^2)`.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `m`: The number of rows. When `m = 0`, `lange` is zero.
//! - `n`: The number of columns. When `n = 0`, `lange` is zero.
//! - `a`: The `m` by `n` matrix.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and kept in
//!   the signature to mirror the reference.
//! - `work`: Scratch of length at least `m`, referenced only for [`Norm::Inf`]
//!   (where it accumulates the row sums). Ignored for every other norm.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! The maximum-based norms carry the reference's NaN propagation exactly: a NaN
//! anywhere in the scanned quantities becomes the result. The Frobenius norm is
//! accumulated column by column through [`crate::lassq`], matching the
//! reference's overflow-safe scaled sum of squares to the last bit. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

/// Real Single Precision implementation of lange
#[must_use]
pub fn slange(
    norm: Norm,
    m: i32,
    n: i32,
    a: &FortranArray<f32>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lange(norm, m, n, a, lda, work, slassq)
}

/// Real Double Precision implementation of lange
#[must_use]
pub fn dlange(
    norm: Norm,
    m: i32,
    n: i32,
    a: &FortranArray<f64>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lange(norm, m, n, a, lda, work, dlassq)
}

/// Complex Single Precision implementation of lange
#[must_use]
pub fn clange(
    norm: Norm,
    m: i32,
    n: i32,
    a: &FortranArray<num::complex::Complex<f32>>,
    lda: i32,
    work: &mut FortranArray<f32>,
) -> f32 {
    lange(norm, m, n, a, lda, work, classq)
}

/// Complex Double Precision implementation of lange
#[must_use]
pub fn zlange(
    norm: Norm,
    m: i32,
    n: i32,
    a: &FortranArray<num::complex::Complex<f64>>,
    lda: i32,
    work: &mut FortranArray<f64>,
) -> f64 {
    lange(norm, m, n, a, lda, work, zlassq)
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine, called once per column for the Frobenius norm so the accumulation
/// order — and therefore the exact result — matches the reference.
fn lange<T, R>(
    norm: Norm,
    m: i32,
    n: i32,
    a: &FortranArray<T>,
    _lda: i32,
    work: &mut FortranArray<R>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut R, &mut R),
) -> R
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let zero = R::zero();
    if m.min(n) == 0 {
        return zero;
    }
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut value = zero;
            for j in 1..=n {
                for i in 1..=m {
                    let temp = a[(i, j)].modulus();
                    if value < temp || temp.is_nan() {
                        value = temp;
                    }
                }
            }
            value
        }
        // Largest absolute column sum.
        Norm::One => {
            let mut value = zero;
            for j in 1..=n {
                let mut sum = zero;
                for i in 1..=m {
                    sum += a[(i, j)].modulus();
                }
                if value < sum || sum.is_nan() {
                    value = sum;
                }
            }
            value
        }
        // Largest absolute row sum, accumulated in `work`.
        Norm::Inf => {
            for i in 1..=m {
                work[i] = zero;
            }
            for j in 1..=n {
                for i in 1..=m {
                    work[i] += a[(i, j)].modulus();
                }
            }
            let mut value = zero;
            for i in 1..=m {
                let temp = work[i];
                if value < temp || temp.is_nan() {
                    value = temp;
                }
            }
            value
        }
        // sqrt(sum |a_ij|^2), overflow-safe via a scaled sum of squares.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            for j in 1..=n {
                // Column j as a contiguous length-m vector for lassq.
                let col: Vec<T> = (1..=m).map(|i| a[(i, j)]).collect();
                let col = FortranArray::new(&col, &[m.unsigned_abs() as usize]);
                lassq(m, &col, 1, &mut scale, &mut sum);
            }
            scale * sum.sqrt()
        }
    }
}
