//! Translates a transposition character to its BLAST integer code.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilatrans` translates a character specifying a transposition operation to
//! the relevant BLAST-specified integer constant. See [`crate::ilauplo`] for
//! why this keeps a raw `char` signature instead of [`crate::options::Trans`].
//!
//! # Arguments
//! - `trans`: `'N'` (no transpose), `'T'` (transpose) or `'C'` (conjugate
//!   transpose), case-insensitive.
//!
//! # Returns
//! `111` for `'N'`, `112` for `'T'`, `113` for `'C'`, `-1` for anything else.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::blas::lsame::lsame;

/// BLAST integer constant for no transpose.
const BLAS_NO_TRANS: i32 = 111;
/// BLAST integer constant for transpose.
const BLAS_TRANS: i32 = 112;
/// BLAST integer constant for conjugate transpose.
const BLAS_CONJ_TRANS: i32 = 113;

/// Implementation of ilatrans
#[must_use]
pub const fn ilatrans(trans: char) -> i32 {
    if lsame(trans, 'N') {
        BLAS_NO_TRANS
    } else if lsame(trans, 'T') {
        BLAS_TRANS
    } else if lsame(trans, 'C') {
        BLAS_CONJ_TRANS
    } else {
        -1
    }
}
