//! Finds the index of the element of largest absolute value.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `iamax` returns the 1-based index of the **first** element of a vector
//! having maximum absolute value. For the complex variants the measure is the
//! `CABS1` magnitude `|Re| + |Im|`, not the modulus.
//!
//! # Arguments
//! - `n`: The number of elements in the vector `x`.
//! - `sx`: The vector `x`.
//! - `incx`: The stride between successive elements of `sx`. Must be `> 0`.
//!
//! # Returns
//! The 1-based index of the first maximal element, or `0` when `n < 1` or
//! `incx < 1`.
//!
//! # Note
//! The real and complex variants are *not* the same algorithm. The real ones
//! are a plain scan; the complex ones additionally give a NaN priority over
//! everything else and rescale when the 1-norm of an element would overflow.
//! See [`icamax`].
//!
//! This function is part of the BLAS library.

use fortran_array::prelude::*;

use num::traits::{Float, One};

use crate::helpers::abs1::Abs1;

/// Real Single Precision implementation of iamax
#[must_use]
pub fn isamax(n: i32, sx: &FortranArray<f32>, incx: i32) -> i32 {
    iamax_real(n, sx, incx)
}

/// Real Double Precision implementation of iamax
#[must_use]
pub fn idamax(n: i32, sx: &FortranArray<f64>, incx: i32) -> i32 {
    iamax_real(n, sx, incx)
}

/// Complex Single Precision implementation of iamax
///
/// Unlike the real variants this follows the modern reference algorithm:
///
/// * a NaN anywhere in the vector wins immediately, returning its index;
/// * an element with an infinite component wins unless a NaN appears later,
///   so the tail is scanned for one before returning;
/// * if any element's 1-norm would overflow, the running maximum switches to
///   quarter-scale so the comparison stays finite.
#[must_use]
pub fn icamax(n: i32, cx: &FortranArray<num::complex::Complex<f32>>, incx: i32) -> i32 {
    iamax_complex(n, cx, incx, f32::MAX)
}

/// Complex Double Precision implementation of iamax
///
/// See [`icamax`] for the algorithm.
#[must_use]
pub fn izamax(n: i32, cx: &FortranArray<num::complex::Complex<f64>>, incx: i32) -> i32 {
    iamax_complex(n, cx, incx, f64::MAX)
}

fn iamax_real<N>(n: i32, sx: &FortranArray<N>, incx: i32) -> i32
where
    N: Number + Abs1,
{
    if n < 1 || incx <= 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }

    let mut index = 1;
    // The comparison is strictly greater, so the *first* maximal element wins.
    let mut smax = sx[1_i32].abs1();
    let mut ix = 1 + incx;
    for i in 2..=n {
        let v = sx[ix].abs1();
        if v > smax {
            index = i;
            smax = v;
        }
        ix += incx;
    }
    index
}

fn iamax_complex<N>(n: i32, cx: &FortranArray<N>, incx: i32, huge: N::Real) -> i32
where
    N: Number + Abs1Parts,
{
    if n < 1 || incx < 1 {
        return 0;
    }
    if n == 1 {
        return 1;
    }

    // Exact in binary floating point, and avoids a fallible conversion.
    let one = N::Real::one();
    let quarter = one / (one + one) / (one + one);

    let mut index = 0;
    let mut scaled = false;
    // Starts below zero so that the first finite element always replaces it.
    let mut smax = -N::Real::one();

    let mut ix: i32 = 1;
    for i in 1..=n {
        let z = cx[ix];
        let (re, im) = (z.abs1_re(), z.abs1_im());

        if re.is_nan() || im.is_nan() {
            // A NaN outranks everything, including infinities.
            return i;
        }

        if re > huge || im > huge {
            // An infinite component wins -- unless a NaN turns up later, which
            // would outrank it, so the remainder of the vector is scanned.
            let mut jx = ix + incx;
            for j in (i + 1)..=n {
                let w = cx[jx];
                if w.abs1_re().is_nan() || w.abs1_im().is_nan() {
                    return j;
                }
                jx += incx;
            }
            return i;
        }

        if scaled {
            // Already rescaled: keep comparing at quarter scale.
            let val = quarter * re + quarter * im;
            if val > smax {
                smax = val;
                index = i;
            }
        } else {
            let val = re + im;
            if val > huge {
                // The 1-norm overflowed. Drop to quarter scale from here on so
                // that later comparisons remain finite and meaningful.
                scaled = true;
                smax = quarter * re + quarter * im;
                index = i;
            } else if val > smax {
                smax = val;
                index = i;
            }
        }
        ix += incx;
    }

    index
}

/// Component-wise absolute values, needed by [`icamax`] because it inspects
/// the real and imaginary parts separately rather than only their sum.
trait Abs1Parts: Abs1 {
    /// `|Re(self)|`.
    fn abs1_re(self) -> Self::Real;
    /// `|Im(self)|`.
    fn abs1_im(self) -> Self::Real;
}

impl Abs1Parts for num::complex::Complex<f32> {
    fn abs1_re(self) -> Self::Real {
        self.re.abs()
    }
    fn abs1_im(self) -> Self::Real {
        self.im.abs()
    }
}

impl Abs1Parts for num::complex::Complex<f64> {
    fn abs1_re(self) -> Self::Real {
        self.re.abs()
    }
    fn abs1_im(self) -> Self::Real {
        self.im.abs()
    }
}
