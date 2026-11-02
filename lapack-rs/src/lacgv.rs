//! Conjugates a complex vector in place.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacgv` replaces each element of a vector by its complex conjugate.
//!
//! # Arguments
//! - `n`: The number of elements in `x`.
//! - `x`: The vector, conjugated in place.
//! - `incx`: The stride between elements of `x`. May be negative.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::start_index;

/// Complex Single Precision implementation of lacgv
pub fn clacgv(n: i32, x: &mut impl AsMatMut<num_core::complex::Complex<f32>>, incx: i32) {
    lacgv(n, x, incx);
}

/// Complex Double Precision implementation of lacgv
pub fn zlacgv(n: i32, x: &mut impl AsMatMut<num_core::complex::Complex<f64>>, incx: i32) {
    lacgv(n, x, incx);
}

fn lacgv<N: Number + Scalar>(n: i32, x: &mut impl AsMatMut<N>, incx: i32) {
    let x = &mut x.as_mat_mut();
    if incx == 1 {
        let nu = n.unsigned_abs() as usize;
        for v in &mut x.get_data_mut()[..nu] {
            *v = v.conjugate();
        }
    } else {
        let mut ioff = start_index(n, incx);
        for _ in 1..=n {
            x[ioff] = x[ioff].conjugate();
            ioff += incx;
        }
    }
}
