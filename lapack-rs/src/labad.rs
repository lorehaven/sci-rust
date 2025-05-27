//! Adjusts underflow and overflow thresholds for non-IEEE-754 machines.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! slabad was originally designed to correct the overflow and underflow behavior on
//! machines that are not IEEE-754 compliant. It adjusts the underflow (small) and overflow (large)
//! thresholds by taking their square roots if the overflow threshold is extremely large (indicative of Cray machines).
//!
//! Currently, this function is a no-op and kept only for compatibility; it returns the input values unchanged.
//!
//! # Arguments
//! - small: Underflow threshold (input and output).
//! - large: Overflow threshold (input and output).

use fortran_array::number::Number;

/// Real Single Precision implementation of labad
pub const fn slabad(small: &mut f32, large: &mut f32) {
    labad(small, large);
}

/// Real Double Precision implementation of labad
pub const fn dlabad(small: &mut f64, large: &mut f64) {
    labad(small, large);
}

const fn labad<T: Number>(_small: &mut T, _large: &mut T) {
    // No operation performed; kept for compatibility.
    // Historically, if large was extremely large (log10(large) > 2000),
    // small and large would be replaced by their square roots to avoid overflow/underflow issues.
}