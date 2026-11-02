//! Euclidean norm of a vector, computed without spurious overflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `nrm2` returns
//!
//! ```text
//! sqrt( sum( |x(i)|^2 ) )
//! ```
//!
//! computed so that the result is accurate even when the naive sum of squares
//! would overflow or underflow. A vector containing `1e30` has a perfectly
//! representable norm in single precision, but `1e30 * 1e30` is infinity.
//!
//! # Arguments
//! - `n`: The number of elements in the vector `x`.
//! - `x`: The vector `x`.
//! - `incx`: The stride between successive elements of `x`. May be negative.
//!
//! # Note
//! This is the modern (LAPACK 3.10+) three-accumulator formulation, not the
//! older single running-scale loop. Elements are binned by magnitude into
//! small, medium and large accumulators, each scaled so its squares stay in
//! range, and only the bins that were used contribute to the result.
//!
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;
use crate::helpers::sum_squares::{SumSqScale, SumSquares};

/// Real Single Precision implementation of nrm2
#[must_use]
pub fn snrm2(n: i32, x: &impl AsMat<f32>, incx: i32) -> f32 {
    nrm2_real(n, x, incx)
}

/// Real Double Precision implementation of nrm2
#[must_use]
pub fn dnrm2(n: i32, x: &impl AsMat<f64>, incx: i32) -> f64 {
    nrm2_real(n, x, incx)
}

/// Euclidean norm of a Complex Single Precision vector, returned as a real
///
/// Each element contributes its real and imaginary parts as two separate
/// terms, exactly as the reference does.
#[must_use]
pub fn scnrm2(n: i32, x: &impl AsMat<num_core::complex::Complex<f32>>, incx: i32) -> f32 {
    nrm2_complex(n, x, incx)
}

/// Euclidean norm of a Complex Double Precision vector, returned as a real
///
/// See [`scnrm2`].
#[must_use]
pub fn dznrm2(n: i32, x: &impl AsMat<num_core::complex::Complex<f64>>, incx: i32) -> f64 {
    nrm2_complex(n, x, incx)
}

pub(crate) fn nrm2_real<T>(n: i32, x: &impl AsMat<T>, incx: i32) -> T
where
    T: Number + SumSqScale,
{
    let x = &x.as_mat();
    if n <= 0 {
        return T::zero();
    }
    let mut bins = SumSquares::new();
    if incx == 1 {
        for &v in &x.get_data()[..n.unsigned_abs() as usize] {
            bins.push(v.abs());
        }
    } else {
        let mut ix = start_index(n, incx);
        for _ in 1..=n {
            bins.push(x[ix].abs());
            ix += incx;
        }
    }
    let (scale, sumsq) = bins.finish();
    scale * sumsq.sqrt()
}

pub(crate) fn nrm2_complex<T>(n: i32, x: &impl AsMat<num_core::complex::Complex<T>>, incx: i32) -> T
where
    T: Number + SumSqScale,
    num_core::complex::Complex<T>: Number,
{
    let x = &x.as_mat();
    if n <= 0 {
        return T::zero();
    }
    let mut bins = SumSquares::new();
    if incx == 1 {
        for &z in &x.get_data()[..n.unsigned_abs() as usize] {
            // Real part first, then imaginary: the bins are order-sensitive.
            bins.push(z.re.abs());
            bins.push(z.im.abs());
        }
    } else {
        let mut ix = start_index(n, incx);
        for _ in 1..=n {
            let z = x[ix];
            // Real part first, then imaginary: the bins are order-sensitive
            // because floating point addition is not associative.
            bins.push(z.re.abs());
            bins.push(z.im.abs());
            ix += incx;
        }
    }
    let (scale, sumsq) = bins.finish();
    scale * sumsq.sqrt()
}
