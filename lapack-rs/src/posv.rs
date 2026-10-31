//! Computes the solution to `A·X = B` for a positive definite matrix
//! (`sposv`, `dposv`, `cposv`, `zposv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `posv` factors `A` with [`crate::potrf`] and solves with
//! [`crate::potrs`].
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`: As usual.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5) and `ldb` (7).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if the leading minor of order `k` is not
//! positive definite.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::Uplo;
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};

macro_rules! posv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $potrf:ident, $potrs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(3, "NRHS must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, N)"));
            }
            let info = $potrf(uplo, n, a, lda)?;
            if info == 0 {
                $potrs(uplo, n, nrhs, a, lda, b, ldb)?;
            }
            Ok(info)
        }
    };
}

posv_wrapper!(
    /// Real Single Precision implementation of posv
    sposv,
    f32,
    spotrf,
    spotrs
);
posv_wrapper!(
    /// Real Double Precision implementation of posv
    dposv,
    f64,
    dpotrf,
    dpotrs
);
posv_wrapper!(
    /// Complex Single Precision implementation of posv
    cposv,
    Complex<f32>,
    cpotrf,
    cpotrs
);
posv_wrapper!(
    /// Complex Double Precision implementation of posv
    zposv,
    Complex<f64>,
    zpotrf,
    zpotrs
);
