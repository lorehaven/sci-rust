//! Translates an upper/lower-triangle character to its BLAST integer code.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilauplo` translates a character specifying an upper- or lower-triangular
//! matrix to the relevant BLAST-specified integer constant. Unlike
//! [`crate::options::Uplo`], which makes an invalid `UPLO` unconstructible,
//! this reproduces the reference's own validation: a raw `char` in, and a
//! negative result out when it isn't recognised — this is what the extended-
//! precision iterative-refinement drivers call to validate and translate a
//! `CHARACTER*1` argument they received themselves, so it has to accept
//! exactly what they might be handed.
//!
//! # Arguments
//! - `uplo`: `'U'` (upper) or `'L'` (lower), case-insensitive.
//!
//! # Returns
//! `121` for `'U'`, `122` for `'L'`, `-1` for anything else.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::blas::lsame::lsame;

/// BLAST integer constant for the upper triangle.
const BLAS_UPPER: i32 = 121;
/// BLAST integer constant for the lower triangle.
const BLAS_LOWER: i32 = 122;

/// Implementation of ilauplo
#[must_use]
pub const fn ilauplo(uplo: char) -> i32 {
    if lsame(uplo, 'U') {
        BLAS_UPPER
    } else if lsame(uplo, 'L') {
        BLAS_LOWER
    } else {
        -1
    }
}
