//! Computes `sqrt(x**2 + y**2)` without spurious overflow or underflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lapy2` returns the Euclidean length of the vector `(x, y)`, computed so
//! that the intermediate square never overflows for representable inputs and
//! never underflows away a small-but-nonzero result. It does this by pulling
//! the larger magnitude `w` outside the square root:
//!
//! ```text
//! sqrt(x^2 + y^2) = w * sqrt(1 + (z/w)^2),   w = max(|x|,|y|), z = min(|x|,|y|)
//! ```
//!
//! # Arguments
//! - `x`: The first component.
//! - `y`: The second component.
//!
//! # Note
//! A NaN in either argument is returned directly rather than propagated through
//! the arithmetic, matching the reference exactly: if `y` is NaN the result is
//! `y`, otherwise if `x` is NaN the result is `x`. When `w` exceeds the overflow
//! threshold (i.e. is infinite) the result is `w`, not the square root, so an
//! infinite input yields an infinite length rather than a NaN.
//!
//! This function is part of the LAPACK library.

/// Real Single Precision implementation of lapy2
#[must_use]
pub fn slapy2(x: f32, y: f32) -> f32 {
    lapy2(x, y)
}

/// Real Double Precision implementation of lapy2
#[must_use]
pub fn dlapy2(x: f64, y: f64) -> f64 {
    lapy2(x, y)
}

pub(crate) fn lapy2<T: num_core::traits::Float>(x: T, y: T) -> T {
    // The reference assigns the result to X if X is NaN and then to Y if Y is
    // NaN, so when both are NaN the Y assignment wins. Checking Y first here
    // reproduces that precedence and returns the exact NaN bit pattern.
    if y.is_nan() {
        return y;
    }
    if x.is_nan() {
        return x;
    }

    let xabs = x.abs();
    let yabs = y.abs();
    let w = xabs.max(yabs);
    let z = xabs.min(yabs);
    // `Overflow` from lamch is the largest finite value; `w > hugeval` is thus
    // only true for an infinite `w`, in which case the length is `w` itself.
    let hugeval = T::max_value();
    if z == T::zero() || w > hugeval {
        w
    } else {
        let r = z / w;
        w * (T::one() + r * r).sqrt()
    }
}
