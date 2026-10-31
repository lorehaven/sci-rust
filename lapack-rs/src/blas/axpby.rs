//! Adds a scaled vector to a scaled vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `axpby` performs the operation
//!
//! ```text
//! y := alpha * x + beta * y
//! ```
//!
//! the two-scalar generalisation of [`crate::blas::axpy`] (which is the
//! `beta = 1` case).
//!
//! # Arguments
//! - `n`: The number of elements in the vectors.
//! - `alpha`: The scalar multiplying `x`.
//! - `x`: The vector `x`.
//! - `incx`: The stride between successive elements of `x`. May be negative.
//! - `beta`: The scalar multiplying `y`.
//! - `y`: The vector `y` (mutable). On exit, overwritten with
//!   `alpha * x + beta * y`.
//! - `incy`: The stride between successive elements of `y`. May be negative.
//!
//! # Note
//! When `alpha == 0` and `beta != 0`, the reference delegates outright to
//! `*scal` rather than looping with `alpha*x(i)` folded in - not just an
//! optimisation: it also avoids reading `x` at all, so a `NaN`/`Inf` in
//! `x` can't poison the result through `0 * x(i)` the way the general
//! formula would. This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of axpby
pub fn saxpby(
    n: i32,
    alpha: f32,
    x: &FortranArray<f32>,
    incx: i32,
    beta: f32,
    y: &mut FortranArray<f32>,
    incy: i32,
) {
    axpby(n, alpha, x, incx, beta, y, incy, super::scal::sscal);
}

/// Real Double Precision implementation of axpby
pub fn daxpby(
    n: i32,
    alpha: f64,
    x: &FortranArray<f64>,
    incx: i32,
    beta: f64,
    y: &mut FortranArray<f64>,
    incy: i32,
) {
    axpby(n, alpha, x, incx, beta, y, incy, super::scal::dscal);
}

/// Complex Single Precision implementation of axpby
pub fn caxpby(
    n: i32,
    alpha: num_core::complex::Complex<f32>,
    x: &FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    beta: num_core::complex::Complex<f32>,
    y: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
) {
    axpby(n, alpha, x, incx, beta, y, incy, super::scal::cscal);
}

/// Complex Double Precision implementation of axpby
pub fn zaxpby(
    n: i32,
    alpha: num_core::complex::Complex<f64>,
    x: &FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    beta: num_core::complex::Complex<f64>,
    y: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
) {
    axpby(n, alpha, x, incx, beta, y, incy, super::scal::zscal);
}

#[allow(clippy::float_cmp, clippy::too_many_arguments)]
fn axpby<N: Number>(
    n: i32,
    alpha: N,
    x: &FortranArray<N>,
    incx: i32,
    beta: N,
    y: &mut FortranArray<N>,
    incy: i32,
    scal: fn(i32, N, &mut FortranArray<N>, i32),
) {
    if n <= 0 {
        return;
    }
    // SCAL does not handle a non-positive INCY
    if alpha == N::zero() && incy > 0 {
        scal(n, beta, y, incy);
        return;
    }

    if incx == 1 && incy == 1 {
        let nu = n.unsigned_abs() as usize;
        let xs = &x.get_data()[..nu];
        for (yi, &xi) in y.get_data_mut()[..nu].iter_mut().zip(xs) {
            *yi = beta * *yi + alpha * xi;
        }
    } else {
        let mut ix = start_index(n, incx);
        let mut iy = start_index(n, incy);
        for _ in 1..=n {
            y[iy] = beta * y[iy] + alpha * x[ix];
            ix += incx;
            iy += incy;
        }
    }
}
