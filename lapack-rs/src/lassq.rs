//! Updates a scaled sum of squares.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lassq` folds the squares of a vector's elements into a running total held
//! as a `(scale, sumsq)` pair, such that
//!
//! ```text
//! scale^2 * sumsq = sum( |x(i)|^2 ) + scale_in^2 * sumsq_in
//! ```
//!
//! Keeping the total factored this way lets a caller accumulate over many
//! vectors -- the rows of a matrix, say -- without ever forming a quantity
//! that would overflow or underflow. `nrm2` is the same machinery with the
//! pair collapsed to a single number, and both share
//! [`crate::helpers::sum_squares`].
//!
//! # Arguments
//! - `n`: The number of elements in `x`.
//! - `x`: The vector.
//! - `incx`: The stride between elements of `x`. May be negative.
//! - `scale`: On entry the current scale, on exit the updated one.
//! - `sumsq`: On entry the current sum of squares, on exit the updated one.
//!
//! # Note
//! If either `scale` or `sumsq` is NaN on entry, both are left untouched --
//! the reference returns immediately rather than mixing more into a total that
//! is already spoiled.
//!
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::start_index;
use crate::helpers::sum_squares::{SumSqScale, SumSquares};

/// Real Single Precision implementation of lassq
pub fn slassq(n: i32, x: &impl AsMat<f32>, incx: i32, scale: &mut f32, sumsq: &mut f32) {
    lassq(n, x, incx, scale, sumsq, |v| [v.abs(), 0.0], 1);
}

/// Real Double Precision implementation of lassq
pub fn dlassq(n: i32, x: &impl AsMat<f64>, incx: i32, scale: &mut f64, sumsq: &mut f64) {
    lassq(n, x, incx, scale, sumsq, |v| [v.abs(), 0.0], 1);
}

/// Complex Single Precision implementation of lassq
///
/// Each element contributes its real and imaginary parts as two separate
/// terms, so `scale` and `sumsq` stay real.
pub fn classq(
    n: i32,
    x: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    scale: &mut f32,
    sumsq: &mut f32,
) {
    lassq(n, x, incx, scale, sumsq, |v| [v.re.abs(), v.im.abs()], 2);
}

/// Complex Double Precision implementation of lassq
///
/// See [`classq`].
pub fn zlassq(
    n: i32,
    x: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    scale: &mut f64,
    sumsq: &mut f64,
) {
    lassq(n, x, incx, scale, sumsq, |v| [v.re.abs(), v.im.abs()], 2);
}

/// `parts` yields the absolute components of one element and `used` says how
/// many of them are meaningful: one for a real element, two for a complex one.
pub(crate) fn lassq<N, T, F>(
    n: i32,
    x: &impl AsMat<N>,
    incx: i32,
    scale: &mut T,
    sumsq: &mut T,
    parts: F,
    used: usize,
) where
    N: Number,
    T: Number + SumSqScale,
    F: Fn(N) -> [T; 2],
{
    let x = &x.as_mat();
    if scale.is_nan() || sumsq.is_nan() {
        return;
    }
    let (zero, one) = (T::zero(), T::one());
    if *sumsq == zero {
        *scale = one;
    }
    if *scale == zero {
        *scale = one;
        *sumsq = zero;
    }
    if n <= 0 {
        return;
    }

    let mut bins = SumSquares::new();
    if incx == 1 {
        // Slice iteration keeps the reference's push order (the bins are
        // order-sensitive) while shedding the per-element indexing.
        for &v in &x.get_data()[..n.unsigned_abs() as usize] {
            let components = parts(v);
            for c in components.iter().take(used) {
                bins.push(*c);
            }
        }
    } else {
        let mut ix = start_index(n, incx);
        for _ in 1..=n {
            let components = parts(x[ix]);
            for c in components.iter().take(used) {
                bins.push(*c);
            }
            ix += incx;
        }
    }

    // Fold the incoming total in, at whichever scale keeps it representable.
    // This has to happen after the loop because it depends on whether any
    // large element was seen.
    if *sumsq > zero {
        let ax = *scale * sumsq.sqrt();
        if ax > T::tbig() {
            if *scale > one {
                *scale *= T::sbig();
                bins.add_big(*scale * (*scale * *sumsq));
            } else {
                bins.add_big(*scale * (*scale * (T::sbig() * (T::sbig() * *sumsq))));
            }
        } else if ax < T::tsml() {
            if bins.notbig() {
                if *scale < one {
                    *scale *= T::ssml();
                    bins.add_small(*scale * (*scale * *sumsq));
                } else {
                    bins.add_small(*scale * (*scale * (T::ssml() * (T::ssml() * *sumsq))));
                }
            }
        } else {
            bins.add_medium(*scale * (*scale * *sumsq));
        }
    }

    let (s, q) = bins.finish();
    *scale = s;
    *sumsq = q;
}

/// `lassq` on a dense real slice, for the Jacobi routines.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub(crate) fn lassq_slice<R: Number + SumSqScale>(x: &[R], scale: &mut R, sumsq: &mut R) {
    let v = crate::helpers::blocks::vector(x);
    lassq(
        x.len() as i32,
        &v,
        1,
        scale,
        sumsq,
        |v| [v.abs(), R::zero()],
        1,
    );
}
