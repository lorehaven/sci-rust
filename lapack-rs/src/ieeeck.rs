//! Reports whether IEEE arithmetic is available and behaves as required.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ieeeck` is called by `ilaenv` to decide whether algorithms may rely on
//! IEEE infinity and NaN semantics.
//!
//! # Arguments
//! - `ispec`: `0` to check infinity arithmetic only; non-zero to check NaN
//!   arithmetic as well.
//! - `zero`: A zero value, present only to fix the precision being asked about.
//! - `one`: A one value, likewise.
//!
//! # Returns
//! `1` when the required behaviour is available, `0` otherwise.
//!
//! # Note
//! The reference queries the `IEEE_SUPPORT_INF` and `IEEE_SUPPORT_NAN`
//! intrinsics, which can be false on non-conforming hardware. Rust guarantees
//! IEEE 754 `f32`/`f64` on every supported target, so both answers are always
//! affirmative and this returns `1` unconditionally. The arguments are kept so
//! the signature matches the reference.

/// Real Single Precision implementation of ieeeck
#[must_use]
pub const fn ieeeck(ispec: i32, zero: f32, one: f32) -> i32 {
    let _ = (ispec, zero, one);
    1
}

/// Real Double Precision variant of ieeeck
///
/// The reference declares its arguments `REAL`; this exists so double
/// precision callers need not narrow their values first.
#[must_use]
pub const fn dieeeck(ispec: i32, zero: f64, one: f64) -> i32 {
    let _ = (ispec, zero, one);
    1
}

#[cfg(test)]
mod tests {
    use super::{dieeeck, ieeeck};

    /// Rust guarantees IEEE 754, so every query is affirmative.
    #[test]
    fn reports_ieee_support_for_every_spec() {
        for ispec in [0, 1, 2] {
            assert_eq!(ieeeck(ispec, 0.0, 1.0), 1);
            assert_eq!(dieeeck(ispec, 0.0, 1.0), 1);
        }
    }
}
