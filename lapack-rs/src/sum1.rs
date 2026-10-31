//! Sums the absolute values (moduli) of a complex vector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sum1` returns `sum( |cx(i)| )`, the sum of the **true moduli**
//! `sqrt(Re^2 + Im^2)` of a complex vector's elements. It is the counterpart of
//! [`crate::blas::asum`]'s `scasum`, which instead sums the cheaper
//! `|Re| + |Im|` norm; `sum1` is used where an honest magnitude is required.
//!
//! The reference name encodes the precision: `SCSUM1` for single, `DZSUM1` for
//! double. The result is real even though the input is complex.
//!
//! # Arguments
//! - `n`: The number of elements in `cx`.
//! - `cx`: The complex vector.
//! - `incx`: The stride between successive elements. The reference walks the
//!   vector from index 1 with this step, so only positive strides are
//!   meaningful.
//!
//! # Note
//! The terms are accumulated left to right, matching the reference exactly.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num_core::traits::Zero;

/// Complex Single Precision implementation of sum1
#[must_use]
pub fn scsum1(n: i32, cx: &FortranArray<num_core::complex::Complex<f32>>, incx: i32) -> f32 {
    sum1(n, cx, incx)
}

/// Complex Double Precision implementation of sum1
#[must_use]
pub fn dzsum1(n: i32, cx: &FortranArray<num_core::complex::Complex<f64>>, incx: i32) -> f64 {
    sum1(n, cx, incx)
}

fn sum1<N: Number + Scalar>(n: i32, cx: &FortranArray<N>, incx: i32) -> N::Real {
    let mut stemp = N::Real::zero();
    if n <= 0 {
        return stemp;
    }

    // Both reference branches (unit and general stride) sum the same terms in
    // the same order; one strided loop starting at index 1 serves both.
    let mut i: i32 = 1;
    for _ in 0..n {
        stemp += cx[i].modulus();
        i += incx;
    }
    stemp
}
