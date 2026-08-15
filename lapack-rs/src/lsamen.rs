//! Tests whether the first `n` characters of two strings match, ignoring
//! case.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lsamen` tests if the first `n` characters of `ca` are the same as the
//! first `n` characters of `cb`, regardless of case - the multi-character
//! counterpart of [`crate::blas::lsame::lsame`], used throughout the
//! reference test suite to match routine-name prefixes (e.g. `"SY"` vs
//! `"SY"` of `"SYTRF"`).
//!
//! # Arguments
//! - `n`: The number of characters to compare.
//! - `ca`, `cb`: The two strings; only their first `n` characters are read.
//!
//! # Returns
//! `true` if the first `n` characters match case-insensitively. `false` if
//! they don't, or if either string is shorter than `n` characters.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::blas::lsame::lsame;

/// Implementation of `lsamen`.
#[must_use]
pub fn lsamen(n: i32, ca: &str, cb: &str) -> bool {
    let Ok(nu) = usize::try_from(n) else {
        return false;
    };
    let ca_chars: Vec<char> = ca.chars().collect();
    let cb_chars: Vec<char> = cb.chars().collect();
    if ca_chars.len() < nu || cb_chars.len() < nu {
        return false;
    }
    (0..nu).all(|i| lsame(ca_chars[i], cb_chars[i]))
}
