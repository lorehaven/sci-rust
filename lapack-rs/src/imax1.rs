//! Finds the index of the complex vector element of largest absolute value.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `imax1` returns the 1-based index of the first element of a complex vector
//! `cx` whose absolute value is largest. Unlike [`crate::blas::iamax`], which
//! ranks by the cheap `|Re| + |Im|` norm, `imax1` uses the **true modulus**
//! `sqrt(Re^2 + Im^2)` — the reference computes it with Fortran's `ABS`, so the
//! comparison is done on genuine magnitudes.
//!
//! The reference name encodes the precision: `ICMAX1` for single, `IZMAX1` for
//! double.
//!
//! # Arguments
//! - `n`: The number of elements in `cx`.
//! - `cx`: The complex vector.
//! - `incx`: The stride between successive elements. The reference returns `0`
//!   unless `incx >= 1`, so only positive strides select an element.
//!
//! # Return value
//! The 1-based index of the first element of maximum modulus, or `0` when
//! `n < 1` or `incx <= 0`.
//!
//! # Note
//! Ties keep the earliest index: the scan advances only on a strictly larger
//! modulus. This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// Complex Single Precision implementation of imax1
#[must_use]
pub fn icmax1(n: i32, cx: &FortranArray<num_core::complex::Complex<f32>>, incx: i32) -> i32 {
    imax1(n, cx, incx)
}

/// Complex Double Precision implementation of imax1
#[must_use]
pub fn izmax1(n: i32, cx: &FortranArray<num_core::complex::Complex<f64>>, incx: i32) -> i32 {
    imax1(n, cx, incx)
}

fn imax1<N: Number + Scalar>(n: i32, cx: &FortranArray<N>, incx: i32) -> i32 {
    if n < 1 || incx <= 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }

    // The reference splits unit and general strides into two loops that do the
    // same thing; one strided loop starting at index 1 covers both.
    let mut result = 1;
    let mut ix: i32 = 1;
    let mut smax = cx[ix].modulus();
    ix += incx;
    for i in 2..=n {
        let mag = cx[ix].modulus();
        if mag > smax {
            result = i;
            smax = mag;
        }
        ix += incx;
    }
    result
}
