//! Interchanges two vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `swap` exchanges the contents of two n-element vectors:
//!
//! ```text
//! x <-> y
//! ```
//!
//! # Arguments
//! - `n`: The number of elements in the vectors.
//! - `sx`: The vector `x` (mutable). On exit, holds the former contents of `y`.
//! - `incx`: The stride between successive elements of `sx`. May be negative.
//! - `sy`: The vector `y` (mutable). On exit, holds the former contents of `x`.
//! - `incy`: The stride between successive elements of `sy`. May be negative.
//!
//! # Note
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use super::start_index;

/// Real Single Precision implementation of swap
pub fn sswap(
    n: i32,
    sx: &mut impl AsMatMut<f32>,
    incx: i32,
    sy: &mut impl AsMatMut<f32>,
    incy: i32,
) {
    swap(n, sx, incx, sy, incy);
}

/// Real Double Precision implementation of swap
pub fn dswap(
    n: i32,
    sx: &mut impl AsMatMut<f64>,
    incx: i32,
    sy: &mut impl AsMatMut<f64>,
    incy: i32,
) {
    swap(n, sx, incx, sy, incy);
}

/// Complex Single Precision implementation of swap
pub fn cswap(
    n: i32,
    cx: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incy: i32,
) {
    swap(n, cx, incx, cy, incy);
}

/// Complex Double Precision implementation of swap
pub fn zswap(
    n: i32,
    cx: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
    cy: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incy: i32,
) {
    swap(n, cx, incx, cy, incy);
}

pub(crate) fn swap<N: Number>(
    n: i32,
    sx: &mut impl AsMatMut<N>,
    incx: i32,
    sy: &mut impl AsMatMut<N>,
    incy: i32,
) {
    let sx = &mut sx.as_mat_mut();
    let sy = &mut sy.as_mat_mut();
    if n <= 0 {
        return;
    }

    // The reference unrolls the unit-stride loop three at a time; the swaps
    // are independent, so the values are unaffected.
    if incx == 1 && incy == 1 {
        // Unit-stride fast path: an elementwise slice swap the optimiser
        // vectorises, identical in effect to the element loop.
        let nu = n.unsigned_abs() as usize;
        let xs = &mut sx.get_data_mut()[..nu];
        let ys = &mut sy.get_data_mut()[..nu];
        xs.swap_with_slice(ys);
    } else {
        let mut ix = start_index(n, incx);
        let mut iy = start_index(n, incy);
        for _ in 1..=n {
            core::mem::swap(&mut sx[ix], &mut sy[iy]);
            ix += incx;
            iy += incy;
        }
    }
}
