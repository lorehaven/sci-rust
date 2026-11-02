//! Scales a vector by a constant.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `scal` performs the operation
//!
//! ```text
//! x := alpha * x
//! ```
//!
//! where `alpha` is a scalar and `x` is an n-element vector.
//!
//! # Arguments
//! - `n`: The number of elements in the vector `x`.
//! - `sa`: The scalar `alpha`.
//! - `sx`: On entry, the vector `x` (mutable). On exit, overwritten with `alpha * x`.
//! - `incx`: The stride between successive elements of `sx`. Must be `> 0`.
//!
//! # Note
//! Unlike `copy`, `axpy` and `swap`, this routine does **not** accept a
//! negative or zero increment: the reference returns immediately when
//! `incx <= 0` rather than traversing the vector backwards.
//!
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

/// Real Single Precision implementation of scal
pub fn sscal(n: i32, sa: f32, sx: &mut impl AsMatMut<f32>, incx: i32) {
    scal(n, sa, sx, incx);
}

/// Real Double Precision implementation of scal
pub fn dscal(n: i32, sa: f64, sx: &mut impl AsMatMut<f64>, incx: i32) {
    scal(n, sa, sx, incx);
}

/// Complex Single Precision implementation of scal
pub fn cscal(
    n: i32,
    ca: num_core::complex::Complex<f32>,
    cx: &mut impl AsMatMut<num_core::complex::Complex<f32>>,
    incx: i32,
) {
    scal(n, ca, cx, incx);
}

/// Complex Double Precision implementation of scal
pub fn zscal(
    n: i32,
    ca: num_core::complex::Complex<f64>,
    cx: &mut impl AsMatMut<num_core::complex::Complex<f64>>,
    incx: i32,
) {
    scal(n, ca, cx, incx);
}

/// Scales a Complex Single Precision vector by a *real* scalar
///
/// The reference `CSSCAL` multiplies the real and imaginary parts separately
/// rather than promoting the scalar to a complex value, so the scalar type is
/// `f32` here and not `Complex<f32>`.
pub fn csscal(n: i32, sa: f32, cx: &mut impl AsMatMut<num_core::complex::Complex<f32>>, incx: i32) {
    scal(n, sa, cx, incx);
}

/// Scales a Complex Double Precision vector by a *real* scalar
///
/// See [`csscal`] for why the scalar is real.
pub fn zdscal(n: i32, sa: f64, cx: &mut impl AsMatMut<num_core::complex::Complex<f64>>, incx: i32) {
    scal(n, sa, cx, incx);
}

/// The scalar has its own type `S`: `csscal`/`zdscal` scale a complex vector
/// by a real scalar, so `S` is not always `N`.
pub(crate) fn scal<N, S>(n: i32, sa: S, sx: &mut impl AsMatMut<N>, incx: i32)
where
    N: Number + core::ops::MulAssign<S>,
    S: Number + Copy,
{
    let sx = &mut sx.as_mat_mut();
    // Quick return. Note that `incx <= 0` returns rather than iterating
    // backwards, and that a scalar of exactly one leaves the vector untouched.
    if n <= 0 || incx <= 0 || sa == S::one() {
        return;
    }

    // The reference unrolls the unit-stride loop five at a time. That is a
    // scheduling detail with no effect on the values -- each element is scaled
    // independently -- so a plain loop is bit-for-bit identical.
    if incx == 1 {
        // Unit-stride fast path: each element is scaled independently, so slice
        // iteration (which the optimiser vectorises) is bit-for-bit identical.
        let nu = n.unsigned_abs() as usize;
        for v in &mut sx.get_data_mut()[..nu] {
            *v *= sa;
        }
    } else {
        let mut i = 1;
        while i <= n * incx {
            sx[i] *= sa;
            i += incx;
        }
    }
}
