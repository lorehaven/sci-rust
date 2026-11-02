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
    sx: &impl AsMat<f32>,
    incx: i32,
    sy: &mut impl AsMatMut<f32>,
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
    sx: &impl AsMat<f64>,
    incx: i32,
    sy: &mut impl AsMatMut<f64>,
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
    ca: num_core::complex::Complex<f32>,
    cx: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
) {
    if super::cabs1::scabs1(ca) == 0.0 {
        return;
    }
    axpy(n, ca, cx, incx, cy, incy);
}

/// Complex Double Precision implementation of axpy
pub fn zaxpy(
    n: i32,
    ca: num_core::complex::Complex<f64>,
    cx: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
) {
    if super::cabs1::dcabs1(ca) == 0.0 {
        return;
    }
    axpy(n, ca, cx, incx, cy, incy);
}

pub(crate) fn axpy<N: Number>(
    n: i32,
    sa: N,
    sx: &impl AsMat<N>,
    incx: i32,
    sy: &mut impl AsMatMut<N>,
    incy: i32,
) {
    let sx = &sx.as_mat();
    let sy = &mut sy.as_mat_mut();
    if n <= 0 {
        return;
    }

    // The reference unrolls the unit-stride loop four at a time. Each element
    // of y is updated from one element of x and nothing accumulates across
    // iterations, so the unrolling does not change any result.
    if incx == 1 && incy == 1 {
        // Unit-stride fast path: each y[i] is updated independently, so slice
        // iteration (which the optimiser vectorises) is bit-for-bit identical.
        let nu = n.unsigned_abs() as usize;
        let xs = &sx.get_data()[..nu];
        for (yi, &xi) in sy.get_data_mut()[..nu].iter_mut().zip(xs) {
            *yi += sa * xi;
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

/// `y := y + alpha*x` over dense slices, with the reference's early return
/// for a zero `alpha` (`DAXPY` tests `DA == 0`, `ZAXPY` tests `CABS1(ZA) == 0`).
pub(crate) fn axpy_loop<N: Number + Scalar>(alpha: N, x: &[N], y: &mut [N]) {
    if alpha.abs1() == <N::Real as num_core::Zero>::zero() {
        return;
    }
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * *xi;
    }
}
