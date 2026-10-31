//! Adds a vector into a doubled-single (compensated) accumulation vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `la_wwaddw` adds a vector `w` into a doubled-single vector `(x, y)`: `x`
//! holds the leading part of an extended-precision accumulator and `y` the
//! trailing correction, and this updates both so that `x + y` (evaluated at
//! infinite precision) still equals the true sum after `w` is folded in,
//! even though `x` alone (evaluated at working precision) cannot represent
//! it exactly. This is a Fast2Sum-style error-free transformation, used by
//! iterative-refinement routines that accumulate residuals in
//! higher-than-working precision without an actual extended-precision type.
//!
//! # Arguments
//! - `n`: The length of `x`, `y`, and `w`.
//! - `x`: The leading part of the accumulator (mutable). On exit, the
//!   correctly-rounded sum `x + w` per element.
//! - `y`: The trailing correction (mutable). On exit, adjusted so
//!   `x + y` still represents the exact sum.
//! - `w`: The vector to add in.
//!
//! # Note
//! `S = (S + S) - S` looks like a no-op but is not: for a sum `S` that
//! rounds during `X(I) + W(I)`, doubling and subtracting back off cancels
//! precisely the rounded-away low-order bits when `S` and the working
//! precision's rounding are both binary and round-to-nearest, isolating a
//! value whose subsequent use in `(X(I) - S) + W(I)` recovers the rounding
//! error exactly. This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of `la_wwaddw`
pub fn sla_wwaddw(
    n: i32,
    x: &mut FortranArray<f32>,
    y: &mut FortranArray<f32>,
    w: &FortranArray<f32>,
) {
    la_wwaddw(n, x, y, w);
}

/// Real Double Precision implementation of `la_wwaddw`
pub fn dla_wwaddw(
    n: i32,
    x: &mut FortranArray<f64>,
    y: &mut FortranArray<f64>,
    w: &FortranArray<f64>,
) {
    la_wwaddw(n, x, y, w);
}

/// Complex Single Precision implementation of `la_wwaddw`
pub fn cla_wwaddw(
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    w: &FortranArray<num_core::complex::Complex<f32>>,
) {
    la_wwaddw(n, x, y, w);
}

/// Complex Double Precision implementation of `la_wwaddw`
pub fn zla_wwaddw(
    n: i32,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    w: &FortranArray<num_core::complex::Complex<f64>>,
) {
    la_wwaddw(n, x, y, w);
}

fn la_wwaddw<N: Number>(
    n: i32,
    x: &mut FortranArray<N>,
    y: &mut FortranArray<N>,
    w: &FortranArray<N>,
) {
    if n <= 0 {
        return;
    }
    let nu = n.unsigned_abs() as usize;
    let ws = &w.get_data()[..nu];
    let xs = &mut x.get_data_mut()[..nu];
    let ys = &mut y.get_data_mut()[..nu];
    for ((xi, yi), &wi) in xs.iter_mut().zip(ys.iter_mut()).zip(ws) {
        let x0 = *xi;
        let mut s = x0 + wi;
        s = (s + s) - s;
        *yi = ((x0 - s) + wi) + *yi;
        *xi = s;
    }
}
