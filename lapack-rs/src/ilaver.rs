//! Reports the reference LAPACK version this crate was translated from.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilaver` returns the LAPACK major/minor/patch version.
//!
//! # Returns
//! `(vers_major, vers_minor, vers_patch)`.
//!
//! # Note
//! The reference hard-codes these three numbers to match whichever release
//! it ships in; this crate does the same, reporting the version of the
//! reference tree its ports were checked against (3.12.1), not a version
//! of this crate itself. This function is part of the LAPACK library.

/// Implementation of `ilaver`.
#[must_use]
pub const fn ilaver() -> (i32, i32, i32) {
    (3, 12, 1)
}
