//! Translates a BLAST transposition integer code to its character.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `chla_transtype` translates a BLAST-specified integer constant to the
//! character specifying a transposition operation - the reverse direction
//! of [`crate::ilatrans`].
//!
//! # Arguments
//! - `trans`: `111` (no transpose), `112` (transpose), or `113` (conjugate
//!   transpose).
//!
//! # Returns
//! `'N'`, `'T'`, or `'C'` for the recognised codes above; `'X'` for
//! anything else.
//!
//! # Note
//! This function is part of the LAPACK library.

/// BLAST integer constant for no transpose.
const BLAS_NO_TRANS: i32 = 111;
/// BLAST integer constant for transpose.
const BLAS_TRANS: i32 = 112;
/// BLAST integer constant for conjugate transpose.
const BLAS_CONJ_TRANS: i32 = 113;

/// Implementation of `chla_transtype`.
#[must_use]
pub const fn chla_transtype(trans: i32) -> char {
    if trans == BLAS_NO_TRANS {
        'N'
    } else if trans == BLAS_TRANS {
        'T'
    } else if trans == BLAS_CONJ_TRANS {
        'C'
    } else {
        'X'
    }
}
