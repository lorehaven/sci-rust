//! Tests whether a value is NaN, without relying on compiler optimisation.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laisnan` returns `true` when its two arguments compare unequal.
//!
//! This exists as a separate routine purely to defeat the Fortran compiler.
//! `isnan` calls it with the *same* value twice; a compiler that inlined the
//! comparison would be free to fold `x != x` to `.false.` under value-unsafe
//! optimisation, silently breaking NaN detection. Keeping the comparison
//! behind a call boundary prevents that.
//!
//! Rust has no such hazard, so this is kept for API completeness and for
//! routines that call it directly.
//!
//! # Arguments
//! - `in1`: First value.
//! - `in2`: Second value.

/// Real Single Precision implementation of laisnan
///
/// The float comparison is the entire point of the routine, so the usual
/// warning against comparing floats directly does not apply.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn slaisnan(in1: f32, in2: f32) -> bool {
    in1 != in2
}

/// Real Double Precision implementation of laisnan
///
/// See [`slaisnan`].
#[must_use]
#[allow(clippy::float_cmp)]
pub fn dlaisnan(in1: f64, in2: f64) -> bool {
    in1 != in2
}

#[cfg(test)]
mod tests {
    use super::{dlaisnan, slaisnan};

    #[test]
    fn unequal_values_are_reported() {
        assert!(slaisnan(1.0, 2.0));
        assert!(dlaisnan(1.0, 2.0));
    }

    #[test]
    fn equal_values_are_not() {
        assert!(!slaisnan(1.0, 1.0));
        assert!(!dlaisnan(0.0, -0.0));
    }

    /// The intended use: a NaN never equals itself.
    #[test]
    fn a_nan_compared_with_itself_is_unequal() {
        assert!(slaisnan(f32::NAN, f32::NAN));
        assert!(dlaisnan(f64::NAN, f64::NAN));
    }
}
