//! The error type returned by every routine that can reject its arguments.
//!
//! # Relationship to LAPACK's `INFO`
//!
//! Reference LAPACK reports a bad argument by calling `XERBLA` and returning a
//! negative `INFO`: `INFO = -4` means "the fourth argument is invalid". That
//! convention needs an out-parameter on every signature and a global error
//! handler, neither of which fits Rust.
//!
//! This crate returns [`Result`] instead. The correspondence is kept exact and
//! checkable through [`LapackError::info`], which produces the same negative
//! value the reference would have returned, so a caller porting code from
//! Fortran can still recover the number it expects.
//!
//! `XERBLA` itself is therefore not implemented: there is nothing for it to do.
//!
//! # What is *not* an error
//!
//! A positive `INFO` in LAPACK is not an invalid argument — it reports a
//! numerical outcome, such as "the leading minor of order 3 is not positive
//! definite" or "the algorithm failed to converge". Those are results, not
//! misuse, and routines that produce them return them in their `Ok` value
//! rather than as an `Err`.

use core::fmt;

/// The result type used throughout this crate.
pub type Result<T> = core::result::Result<T, LapackError>;

/// An argument was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LapackError {
    position: i32,
    reason: &'static str,
}

impl LapackError {
    /// Records that the argument at 1-based `position` is invalid.
    ///
    /// The position matches the reference's own argument numbering, so it maps
    /// directly onto the `INFO` value LAPACK would have produced.
    #[must_use]
    pub const fn invalid_argument(position: i32, reason: &'static str) -> Self {
        Self { position, reason }
    }

    /// The 1-based position of the offending argument.
    #[must_use]
    pub const fn position(self) -> i32 {
        self.position
    }

    /// Why the argument was rejected.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        self.reason
    }

    /// The `INFO` value reference LAPACK would have returned: `-position`.
    #[must_use]
    pub const fn info(self) -> i32 {
        -self.position
    }
}

impl fmt::Display for LapackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "argument {} is invalid: {} (INFO = {})",
            self.position,
            self.reason,
            self.info()
        )
    }
}

impl core::error::Error for LapackError {}

#[cfg(test)]
mod tests {
    use super::LapackError;

    /// The whole point of carrying the position: it must reproduce the
    /// reference's INFO exactly.
    #[test]
    fn info_is_the_negated_argument_position() {
        assert_eq!(LapackError::invalid_argument(1, "x").info(), -1);
        assert_eq!(LapackError::invalid_argument(9, "x").info(), -9);
    }

    #[test]
    fn accessors_round_trip() {
        let e = LapackError::invalid_argument(4, "N must be non-negative");
        assert_eq!(e.position(), 4);
        assert_eq!(e.reason(), "N must be non-negative");
    }

    #[test]
    fn display_mentions_position_reason_and_info() {
        let text = LapackError::invalid_argument(7, "LDA too small").to_string();
        assert!(text.contains('7'), "{text}");
        assert!(text.contains("LDA too small"), "{text}");
        assert!(text.contains("-7"), "{text}");
    }
}
