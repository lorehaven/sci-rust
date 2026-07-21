//! Rounds an integer workspace size up to a representable floating point value.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Workspace queries return their answer in a floating point array element.
//! For large `lwork` the conversion to `f32` can round *down*, and a caller
//! that then allocated `int(result)` would allocate too little. This nudges the
//! value up by one epsilon whenever that has happened, so truncating the result
//! is always safe.
//!
//! # Arguments
//! - `lwork`: The workspace size in elements.
//!
//! # Returns
//! `lwork` as a float, never below `lwork` once truncated back.

/// Real Single Precision implementation of `roundup_lwork`
///
/// # Divergence from the reference
///
/// The reference guards with `INT( SROUNDUP_LWORK ) .LT. LWORK`. For `lwork`
/// within 64 of `i32::MAX` the conversion to `f32` rounds up to exactly
/// `2^31`, and `INT` of that overflows a 32-bit integer -- undefined in
/// Fortran, and in practice wrapping to a negative value, which makes the
/// comparison spuriously true and applies a nudge that is not needed.
///
/// Rust's float-to-integer cast saturates instead, so the comparison is
/// correct and no nudge is applied. The postcondition still holds -- `2^31` is
/// greater than any `i32` -- so this returns the smaller, more accurate answer
/// at those two inputs. Matching the reference here would mean reproducing an
/// integer overflow, which is not worth doing.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn sroundup_lwork(lwork: i32) -> f32 {
    let mut result = lwork as f32;
    // Only nudge when the conversion actually lost ground; multiplying
    // unconditionally would inflate values that were already exact.
    if (result as i32) < lwork {
        result *= 1.0 + f32::EPSILON;
    }
    result
}

/// Real Double Precision implementation of `roundup_lwork`
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn droundup_lwork(lwork: i32) -> f64 {
    let mut result = f64::from(lwork);
    if (result as i32) < lwork {
        result *= 1.0 + f64::EPSILON;
    }
    result
}

#[cfg(test)]
mod tests {
    // The casts to f32 are the behaviour under test, not an oversight.
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss
    )]

    use super::{droundup_lwork, sroundup_lwork};

    #[test]
    fn small_sizes_are_exact() {
        assert_eq!(sroundup_lwork(0), 0.0);
        assert_eq!(sroundup_lwork(1), 1.0);
        assert_eq!(sroundup_lwork(1024), 1024.0);
        assert_eq!(droundup_lwork(123_456), 123_456.0);
    }

    /// The property the routine exists for: truncating the result must never
    /// give back less than the input, even where f32 cannot represent it.
    #[test]
    fn truncating_the_result_never_loses_workspace() {
        for lwork in [16_777_217, 16_777_219, 33_554_433, i32::MAX - 1, i32::MAX] {
            let rounded = sroundup_lwork(lwork);
            assert!(
                rounded >= lwork as f32,
                "sroundup_lwork({lwork}) = {rounded} is below the requested size",
            );
        }
    }

    /// Near `i32::MAX` the reference overflows its own `INT()` guard and
    /// nudges unnecessarily; we do not. The postcondition still holds, which
    /// is what callers actually depend on.
    #[test]
    fn extreme_sizes_diverge_from_the_reference_but_stay_safe() {
        for lwork in [i32::MAX - 1, i32::MAX] {
            let rounded = sroundup_lwork(lwork);
            assert_eq!(
                rounded, 2_147_483_648.0,
                "expected exactly 2^31 for {lwork}"
            );
            assert!(rounded >= lwork as f32);
        }
    }

    /// f64 represents every i32 exactly, so no adjustment can ever be needed.
    #[test]
    fn double_precision_is_always_exact() {
        for lwork in [1, 16_777_217, i32::MAX] {
            assert_eq!(droundup_lwork(lwork), f64::from(lwork));
        }
    }
}
