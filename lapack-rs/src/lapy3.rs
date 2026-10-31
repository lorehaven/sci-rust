//! Computes `sqrt(x**2 + y**2 + z**2)` without spurious overflow or underflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lapy3` returns the Euclidean length of the vector `(x, y, z)`, computed so
//! that the intermediate squares never overflow for representable inputs. As in
//! [`crate::lapy2`], the largest magnitude `w` is pulled outside the square
//! root:
//!
//! ```text
//! sqrt(x^2+y^2+z^2) = w * sqrt((x/w)^2 + (y/w)^2 + (z/w)^2),   w = max(|x|,|y|,|z|)
//! ```
//!
//! # Arguments
//! - `x`: The first component.
//! - `y`: The second component.
//! - `z`: The third component.
//!
//! # Note
//! When `w` is zero (all components zero) or exceeds the overflow threshold
//! (i.e. is infinite), the result is the plain sum `|x| + |y| + |z|`, which is
//! `0` in the first case and infinite in the second. Unlike [`crate::lapy2`],
//! the reference performs no NaN special-casing.
//!
//! This function is part of the LAPACK library.

/// Real Single Precision implementation of lapy3
#[must_use]
pub fn slapy3(x: f32, y: f32, z: f32) -> f32 {
    lapy3(x, y, z)
}

/// Real Double Precision implementation of lapy3
#[must_use]
pub fn dlapy3(x: f64, y: f64, z: f64) -> f64 {
    lapy3(x, y, z)
}

pub(crate) fn lapy3<T: num_core::traits::Float>(x: T, y: T, z: T) -> T {
    let xabs = x.abs();
    let yabs = y.abs();
    let zabs = z.abs();
    let w = xabs.max(yabs).max(zabs);
    // `Overflow` from lamch is the largest finite value; `w > hugeval` is thus
    // only true for an infinite `w`.
    let hugeval = T::max_value();
    if w == T::zero() || w > hugeval {
        // The reference keeps this left-associated: (|x| + |y|) + |z|.
        xabs + yabs + zabs
    } else {
        let a = xabs / w;
        let b = yabs / w;
        let c = zabs / w;
        w * (a * a + b * b + c * c).sqrt()
    }
}
