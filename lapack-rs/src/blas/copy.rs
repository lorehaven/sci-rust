//! Copies a vector to another vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `copy` performs the operation
//!
//! ```text
//! y := x
//! ```
//!
//! where `x` and `y` are n-element vectors.
//!
//! # Arguments
//! - `n`: The number of elements in the vectors.
//! - `sx`: The source vector `x`.
//! - `incx`: The stride between successive elements of `sx`. May be negative.
//! - `sy`: The destination vector `y` (mutable). On exit, holds a copy of `x`.
//! - `incy`: The stride between successive elements of `sy`. May be negative.
//!
//! # Note
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of copy
pub fn scopy(n: i32, sx: &impl AsMat<f32>, incx: i32, sy: &mut impl AsMatMut<f32>, incy: i32) {
    copy(n, sx, incx, sy, incy);
}

/// Real Double Precision implementation of copy
pub fn dcopy(n: i32, sx: &impl AsMat<f64>, incx: i32, sy: &mut impl AsMatMut<f64>, incy: i32) {
    copy(n, sx, incx, sy, incy);
}

/// Complex Single Precision implementation of copy
pub fn ccopy(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
) {
    copy(n, cx, incx, cy, incy);
}

/// Complex Double Precision implementation of copy
pub fn zcopy(
    n: i32,
    cx: &impl AsMat<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
) {
    copy(n, cx, incx, cy, incy);
}

pub(crate) fn copy<N: Number>(
    n: i32,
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

    // The reference unrolls the unit-stride loop seven at a time; that is a
    // scheduling detail and does not affect the values copied.
    if incx == 1 && incy == 1 {
        // Unit-stride fast path: a contiguous copy the optimiser lowers to a
        // `memcpy`, identical in effect to the element loop.
        let nu = n.unsigned_abs() as usize;
        sy.get_data_mut()[..nu].copy_from_slice(&sx.get_data()[..nu]);
    } else {
        let mut ix = start_index(n, incx);
        let mut iy = start_index(n, incy);
        for _ in 1..=n {
            sy[iy] = sx[ix];
            ix += incx;
            iy += incy;
        }
    }
}
