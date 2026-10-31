//! Performs a linear transformation of a pair of complex vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacrt` performs the operation
//!
//! ```text
//! (  c  s )( x )  ==> ( x )
//! ( -s  c )( y )      ( y )
//! ```
//!
//! where `c` and `s` are complex and the vectors `x` and `y` are complex.
//!
//! # Arguments
//! - `n`: The number of elements in the vectors `cx` and `cy`.
//! - `cx`: On entry, the vector `x` (mutable). On exit, overwritten with `c*x + s*y`.
//! - `incx`: The increment between successive values of `cx`. Must not be `0`.
//! - `cy`: On entry, the vector `y` (mutable). On exit, overwritten with `-s*x + c*y`.
//! - `incy`: The increment between successive values of `cy`. Must not be `0`.
//! - `c`: Complex value defining the transformation matrix.
//! - `s`: Complex value defining the transformation matrix.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Complex Single Precision implementation of lacrt
pub fn clacrt(
    n: i32,
    cx: &mut FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &mut FortranArray<num_core::complex::Complex<f32>>,
    incy: i32,
    c: num_core::complex::Complex<f32>,
    s: num_core::complex::Complex<f32>,
) {
    lacrt(n, cx, incx, cy, incy, c, s);
}

/// Complex Double Precision implementation of lacrt
pub fn zlacrt(
    n: i32,
    cx: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &mut FortranArray<num_core::complex::Complex<f64>>,
    incy: i32,
    c: num_core::complex::Complex<f64>,
    s: num_core::complex::Complex<f64>,
) {
    lacrt(n, cx, incx, cy, incy, c, s);
}

fn lacrt<N: Number>(
    n: i32,
    cx: &mut FortranArray<N>,
    incx: i32,
    cy: &mut FortranArray<N>,
    incy: i32,
    c: N,
    s: N,
) {
    // Local Scalars
    let mut ix = 1;
    let mut iy = 1;

    // Executable Statements
    if n <= 0 {
        return;
    }

    if incx == 1 && incy == 1 {
        // Fast path: unit increments
        for i in 1..=n {
            let ctemp = c * cx[i] + s * cy[i];
            cy[i] = c * cy[i] - s * cx[i];
            cx[i] = ctemp;
        }
    } else {
        // Non-unit increments
        if incx < 0 {
            ix = (-n + 1) * incx + 1;
        }
        if incy < 0 {
            iy = (-n + 1) * incy + 1;
        }

        for _i in 1..=n {
            let ctemp = c * cx[ix] + s * cy[iy];
            cy[iy] = c * cy[iy] - s * cx[ix];
            cx[ix] = ctemp;
            ix += incx;
            iy += incy;
        }
    }
}
