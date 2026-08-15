//! Translates a unit/non-unit-diagonal character to its BLAST integer code.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `iladiag` translates a character specifying whether a matrix has a unit
//! diagonal to the relevant BLAST-specified integer constant. See
//! [`crate::ilauplo`] for why this keeps a raw `char` signature instead of
//! [`crate::options::Diag`].
//!
//! # Arguments
//! - `diag`: `'N'` (non-unit diagonal) or `'U'` (unit diagonal),
//!   case-insensitive.
//!
//! # Returns
//! `131` for `'N'`, `132` for `'U'`, `-1` for anything else.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::blas::lsame::lsame;

/// BLAST integer constant for a non-unit diagonal.
const BLAS_NON_UNIT_DIAG: i32 = 131;
/// BLAST integer constant for a unit diagonal.
const BLAS_UNIT_DIAG: i32 = 132;

/// Implementation of `iladiag`.
#[must_use]
pub const fn iladiag(diag: char) -> i32 {
    if lsame(diag, 'N') {
        BLAS_NON_UNIT_DIAG
    } else if lsame(diag, 'U') {
        BLAS_UNIT_DIAG
    } else {
        -1
    }
}
