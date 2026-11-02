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

use num_core::traits::{Float, One};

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
pub fn icamax(n: i32, cx: &FortranArray<num_core::complex::Complex<f32>>, incx: i32) -> i32 {
    iamax_complex(n, cx, incx, f32::MAX)
}

/// Complex Double Precision implementation of iamax
///
/// See [`icamax`] for the algorithm.
#[must_use]
pub fn izamax(n: i32, cx: &FortranArray<num_core::complex::Complex<f64>>, incx: i32) -> i32 {
    iamax_complex(n, cx, incx, f64::MAX)
}

pub(crate) fn iamax_real<N>(n: i32, sx: &impl AsMat<N>, incx: i32) -> i32
where
    N: Number + Scalar,
{
    let sx = &sx.as_mat();
    if n < 1 || incx <= 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }

    // Unit stride without a NaN: the largest magnitude as a vectorisable reduction, then the
    // first element that has it (the same element the scan below selects).
    let unit = (incx == 1)
        .then(|| {
            usize::try_from(n)
                .ok()
                .and_then(|nu| sx.get_data().get(..nu))
        })
        .flatten();
    if let Some(d) = unit {
        let (mut max, mut nan) = (d[0].abs1(), false);
        for v in d {
            let a = v.abs1();
            nan |= a.is_nan();
            if a > max {
                max = a;
            }
        }
        let first = if nan {
            None
        } else {
            d.iter().position(|v| v.abs1() == max)
        };
        if let Some(i) = first {
            return i32::try_from(i).unwrap_or(i32::MAX - 1) + 1;
        }
    }

    // A NaN wins as soon as it is seen (the first one), else the first
    // element of largest magnitude does; `!(a <= smax)` is true for a NaN.
    let mut index = 1;
    let mut smax = sx[1_i32].abs1();
    if smax.is_nan() {
        return index;
    }
    let mut ix = 1 + incx;
    for i in 2..=n {
        let v = sx[ix].abs1();
        // `!(v <= smax)`: true for a larger value and for a NaN
        if v > smax || v.is_nan() {
            index = i;
            smax = v;
            if smax.is_nan() {
                return index;
            }
        }
        ix += incx;
    }
    index
}

pub(crate) fn iamax_complex<N>(n: i32, cx: &impl AsMat<N>, incx: i32, huge: N::Real) -> i32
where
    N: Number + Scalar,
{
    let cx = &cx.as_mat();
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
        let (re, im) = (z.real_part().abs(), z.imag_part().abs());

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
                if w.real_part().is_nan() || w.imag_part().is_nan() {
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
