//! Tests whether a value is NaN.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `isnan` returns `true` when its argument is NaN.
//!
//! # Arguments
//! - `x`: The value to test.
//!
//! # Note
//! The reference delegates to `laisnan(x, x)` to stop the compiler folding the
//! self-comparison away. See [`crate::laisnan`].

use crate::laisnan::{dlaisnan, slaisnan};

/// Real Single Precision implementation of isnan
#[must_use]
pub fn sisnan(x: f32) -> bool {
    slaisnan(x, x)
}

/// Real Double Precision implementation of isnan
#[must_use]
pub fn disnan(x: f64) -> bool {
    dlaisnan(x, x)
}

#[cfg(test)]
mod tests {
    use super::{disnan, sisnan};

    #[test]
    fn nan_is_detected() {
        assert!(sisnan(f32::NAN));
        assert!(disnan(f64::NAN));
        assert!(disnan(f64::INFINITY - f64::INFINITY));
    }

    #[test]
    fn finite_values_are_not_nan() {
        assert!(!sisnan(0.0));
        assert!(!sisnan(-1.5));
        assert!(!disnan(f64::MAX));
    }

    /// Infinities are not NaN -- the distinction that matters to callers.
    #[test]
    fn infinities_are_not_nan() {
        assert!(!sisnan(f32::INFINITY));
        assert!(!disnan(f64::NEG_INFINITY));
    }
}
