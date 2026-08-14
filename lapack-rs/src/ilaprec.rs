//! Translates an intermediate-precision character to its BLAST integer code.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ilaprec` translates a character specifying an intermediate precision to
//! the relevant BLAST-specified integer constant. See [`crate::ilauplo`] for
//! why this keeps a raw `char` signature rather than a typed option.
//!
//! # Arguments
//! - `prec`: `'S'` (single), `'D'` (double), `'I'` (indigenous) or `'X'`/`'E'`
//!   (extra), case-insensitive.
//!
//! # Returns
//! `211` for `'S'`, `212` for `'D'`, `213` for `'I'`, `214` for `'X'`/`'E'`,
//! `-1` for anything else.
//!
//! # Note
//! This function is part of the LAPACK library.

use crate::blas::lsame::lsame;

/// BLAST integer constant for single precision.
const BLAS_PREC_SINGLE: i32 = 211;
/// BLAST integer constant for double precision.
const BLAS_PREC_DOUBLE: i32 = 212;
/// BLAST integer constant for the indigenous (platform-native) precision.
const BLAS_PREC_INDIGENOUS: i32 = 213;
/// BLAST integer constant for extra precision.
const BLAS_PREC_EXTRA: i32 = 214;

/// Implementation of ilaprec
#[must_use]
pub const fn ilaprec(prec: char) -> i32 {
    if lsame(prec, 'S') {
        BLAS_PREC_SINGLE
    } else if lsame(prec, 'D') {
        BLAS_PREC_DOUBLE
    } else if lsame(prec, 'I') {
        BLAS_PREC_INDIGENOUS
    } else if lsame(prec, 'X') || lsame(prec, 'E') {
        BLAS_PREC_EXTRA
    } else {
        -1
    }
}
