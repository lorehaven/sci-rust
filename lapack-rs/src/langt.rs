//! Norm of a general tridiagonal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `langt` returns the value of one of several norms of an `n` by `n`
//! general (non-symmetric) tridiagonal matrix `A`, selected by [`Norm`] —
//! see [`crate::lanst`], the real symmetric specialisation this generalises.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `n`: The order of `A`. When `n = 0`, `langt` is zero.
//! - `dl`: The `n - 1` sub-diagonal elements.
//! - `d`: The `n` diagonal elements.
//! - `du`: The `n - 1` super-diagonal elements.
//!
//! # Returns
//! The requested norm, as a real value.
//!
//! # Note
//! Unlike `lanst`, the one-norm and infinity-norm are **not** shortcuts of
//! each other (`dl` and `du` needn't agree), so both are computed
//! independently. The Frobenius norm calls [`crate::lassq`] three times, in
//! the reference's order `d`, then `dl`, then `du` — not doubled, since `dl`
//! and `du` are independent data rather than mirror images of one triangle.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::Norm;

/// Real Single Precision implementation of langt
#[must_use]
pub fn slangt(
    norm: Norm,
    n: i32,
    dl: &FortranArray<f32>,
    d: &FortranArray<f32>,
    du: &FortranArray<f32>,
) -> f32 {
    langt(norm, n, dl, d, du, slassq)
}

/// Real Double Precision implementation of langt
#[must_use]
pub fn dlangt(
    norm: Norm,
    n: i32,
    dl: &FortranArray<f64>,
    d: &FortranArray<f64>,
    du: &FortranArray<f64>,
) -> f64 {
    langt(norm, n, dl, d, du, dlassq)
}

/// Complex Single Precision implementation of langt
#[must_use]
pub fn clangt(
    norm: Norm,
    n: i32,
    dl: &FortranArray<num_core::complex::Complex<f32>>,
    d: &FortranArray<num_core::complex::Complex<f32>>,
    du: &FortranArray<num_core::complex::Complex<f32>>,
) -> f32 {
    langt(norm, n, dl, d, du, classq)
}

/// Complex Double Precision implementation of langt
#[must_use]
pub fn zlangt(
    norm: Norm,
    n: i32,
    dl: &FortranArray<num_core::complex::Complex<f64>>,
    d: &FortranArray<num_core::complex::Complex<f64>>,
    du: &FortranArray<num_core::complex::Complex<f64>>,
) -> f64 {
    langt(norm, n, dl, d, du, zlassq)
}

/// Generic kernel. `lassq` is the precision-specific scaled-sum-of-squares
/// routine.
fn langt<T, R>(
    norm: Norm,
    n: i32,
    dl: &FortranArray<T>,
    d: &FortranArray<T>,
    du: &FortranArray<T>,
    lassq: fn(i32, &FortranArray<T>, i32, &mut R, &mut R),
) -> R
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let zero = R::zero();
    if n <= 0 {
        return zero;
    }
    let nu = n.unsigned_abs() as usize;
    let dl_data = dl.get_data();
    let d_data = d.get_data();
    let du_data = du.get_data();
    match norm {
        // max(abs(A(i,j))).
        Norm::Max => {
            let mut anorm = d_data[nu - 1].modulus();
            for i in 0..nu - 1 {
                let sum = dl_data[i].modulus();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
                let sum = d_data[i].modulus();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
                let sum = du_data[i].modulus();
                if anorm < sum || sum.is_nan() {
                    anorm = sum;
                }
            }
            anorm
        }
        // Largest absolute column sum.
        Norm::One => {
            if nu == 1 {
                d_data[0].modulus()
            } else {
                let mut anorm = d_data[0].modulus() + dl_data[0].modulus();
                let temp = d_data[nu - 1].modulus() + du_data[nu - 2].modulus();
                if anorm < temp || temp.is_nan() {
                    anorm = temp;
                }
                for i in 1..nu - 1 {
                    let temp =
                        d_data[i].modulus() + dl_data[i].modulus() + du_data[i - 1].modulus();
                    if anorm < temp || temp.is_nan() {
                        anorm = temp;
                    }
                }
                anorm
            }
        }
        // Largest absolute row sum.
        Norm::Inf => {
            if nu == 1 {
                d_data[0].modulus()
            } else {
                let mut anorm = d_data[0].modulus() + du_data[0].modulus();
                let temp = d_data[nu - 1].modulus() + dl_data[nu - 2].modulus();
                if anorm < temp || temp.is_nan() {
                    anorm = temp;
                }
                for i in 1..nu - 1 {
                    let temp =
                        d_data[i].modulus() + du_data[i].modulus() + dl_data[i - 1].modulus();
                    if anorm < temp || temp.is_nan() {
                        anorm = temp;
                    }
                }
                anorm
            }
        }
        // sqrt(sum |a_ij|^2): `d`, then `dl`, then `du` -- not doubled, since
        // the sub- and super-diagonals are independent data here.
        Norm::Frobenius => {
            let mut scale = zero;
            let mut sum = R::one();
            lassq(n, d, 1, &mut scale, &mut sum);
            if nu > 1 {
                lassq(n - 1, dl, 1, &mut scale, &mut sum);
                lassq(n - 1, du, 1, &mut scale, &mut sum);
            }
            scale * sum.sqrt()
        }
    }
}
