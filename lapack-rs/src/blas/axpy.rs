//! Adds a scaled vector to another vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `axpy` performs the operation
//!
//! ```text
//! y := alpha * x + y
//! ```
//!
//! where `alpha` is a scalar and `x` and `y` are n-element vectors.
//!
//! # Arguments
//! - `n`: The number of elements in the vectors.
//! - `sa`: The scalar `alpha`.
//! - `sx`: The vector `x`.
//! - `incx`: The stride between successive elements of `sx`. May be negative.
//! - `sy`: The vector `y` (mutable). On exit, overwritten with `alpha * x + y`.
//! - `incy`: The stride between successive elements of `sy`. May be negative.
//!
//! # Note
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of axpy
pub fn saxpy(
    n: i32,
    sa: f32,
    sx: &FortranArray<f32>,
    incx: i32,
    sy: &mut FortranArray<f32>,
    incy: i32,
) {
    if sa == 0.0 {
        return;
    }
    axpy(n, sa, sx, incx, sy, incy);
}

/// Real Double Precision implementation of axpy
pub fn daxpy(
    n: i32,
    sa: f64,
    sx: &FortranArray<f64>,
    incx: i32,
    sy: &mut FortranArray<f64>,
    incy: i32,
) {
    if sa == 0.0 {
        return;
    }
    axpy(n, sa, sx, incx, sy, incy);
}

/// Complex Single Precision implementation of axpy
pub fn caxpy(
    n: i32,
    ca: num::complex::Complex<f32>,
    cx: &FortranArray<num::complex::Complex<f32>>,
    incx: i32,
    cy: &mut FortranArray<num::complex::Complex<f32>>,
    incy: i32,
) {
    if cabs1_f32(ca) == 0.0 {
        return;
    }
    axpy(n, ca, cx, incx, cy, incy);
}

/// Complex Double Precision implementation of axpy
pub fn zaxpy(
    n: i32,
    ca: num::complex::Complex<f64>,
    cx: &FortranArray<num::complex::Complex<f64>>,
    incx: i32,
    cy: &mut FortranArray<num::complex::Complex<f64>>,
    incy: i32,
) {
    if cabs1_f64(ca) == 0.0 {
        return;
    }
    axpy(n, ca, cx, incx, cy, incy);
}

/// The reference guards the complex variants with `CABS1(CA) == 0`, the
/// 1-norm `|Re| + |Im|`, rather than comparing against complex zero. The two
/// agree for finite values but the reference's own predicate is reproduced
/// here so the guard behaves identically at the edges.
fn cabs1_f32(z: num::complex::Complex<f32>) -> f32 {
    z.re.abs() + z.im.abs()
}

/// See [`cabs1_f32`].
fn cabs1_f64(z: num::complex::Complex<f64>) -> f64 {
    z.re.abs() + z.im.abs()
}

fn axpy<N: Number>(
    n: i32,
    sa: N,
    sx: &FortranArray<N>,
    incx: i32,
    sy: &mut FortranArray<N>,
    incy: i32,
) {
    if n <= 0 {
        return;
    }

    // The reference unrolls the unit-stride loop four at a time. Each element
    // of y is updated from one element of x and nothing accumulates across
    // iterations, so the unrolling does not change any result.
    if incx == 1 && incy == 1 {
        for i in 1..=n {
            sy[i] += sa * sx[i];
        }
    } else {
        let mut ix = start_index(n, incx);
        let mut iy = start_index(n, incy);
        for _ in 1..=n {
            sy[iy] += sa * sx[ix];
            ix += incx;
            iy += incy;
        }
    }
}
