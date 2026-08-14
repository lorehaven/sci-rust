//! Norm of a real symmetric tridiagonal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanst` returns the value of one of several norms of a real symmetric
//! tridiagonal matrix `A`, selected by [`Norm`]:
//! - [`Norm::Max`] — `max|a_ij|` (not a true matrix norm).
//! - [`Norm::One`] — the largest absolute column sum (equal to the infinity
//!   norm here, since `A` is symmetric).
//! - [`Norm::Inf`] — the largest absolute row sum.
//! - [`Norm::Frobenius`] — `sqrt(sum |a_ij|^2)`.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `n`: The order of `A`. When `n = 0`, `lanst` is zero.
//! - `d`: The `n` diagonal elements of `A`.
//! - `e`: The `n - 1` sub/super-diagonal elements of `A`.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! `lanst` has no complex form in the reference — a symmetric tridiagonal
//! matrix is inherently real. The max-based norms carry the reference's NaN
//! propagation exactly, and the Frobenius norm is accumulated through
//! [`crate::lassq`] — `E` first (doubled, since each off-diagonal entry
//! contributes to both a row and a column), then `D` — matching the
//! reference's accumulation order to the last bit. This function is part of
//! the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{dlassq, slassq};
use crate::options::Norm;

/// Real Single Precision implementation of lanst
#[must_use]
pub fn slanst(norm: Norm, n: i32, d: &FortranArray<f32>, e: &FortranArray<f32>) -> f32 {
    lanst(norm, n, d, e, slassq)
}

/// Real Double Precision implementation of lanst
#[must_use]
pub fn dlanst(norm: Norm, n: i32, d: &FortranArray<f64>, e: &FortranArray<f64>) -> f64 {
    lanst(norm, n, d, e, dlassq)
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine.
fn lanst<T>(
    norm: Norm,
    n: i32,
    d: &FortranArray<T>,
    e: &FortranArray<T>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut T, &mut T),
) -> T
where
    T: RealScalar,
{
    let zero = T::zero();
    if n <= 0 {
        return zero;
    }
    let nu = n.unsigned_abs() as usize;
    let d_data = d.get_data();
    let e_data = e.get_data();
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut anorm = d_data[nu - 1].abs();
            for i in 0..nu - 1 {
                let sum = d_data[i].abs();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
                let sum = e_data[i].abs();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
            }
            anorm
        }
        // norm1(A) = normI(A) for a symmetric matrix.
        Norm::One | Norm::Inf => {
            if nu == 1 {
                d_data[0].abs()
            } else {
                let mut anorm = d_data[0].abs() + e_data[0].abs();
                let sum = e_data[nu - 2].abs() + d_data[nu - 1].abs();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
                for i in 1..nu - 1 {
                    let sum = d_data[i].abs() + e_data[i].abs() + e_data[i - 1].abs();
                    if anorm < sum || sum.is_nan() {
                        anorm = sum;
                    }
                }
                anorm
            }
        }
        // sqrt(sum |a_ij|^2), overflow-safe via a scaled sum of squares.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = T::one();
            if nu > 1 {
                lassq(n - 1, e, 1, &mut scale, &mut sum);
                sum = sum + sum;
            }
            lassq(n, d, 1, &mut scale, &mut sum);
            scale * sum.sqrt()
        }
    }
}
