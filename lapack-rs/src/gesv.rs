//! Computes the solution to a system of linear equations `A·X = B`
//! (`sgesv`, `dgesv`, `cgesv`, `zgesv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesv` factors `A = P·L·U` with [`crate::getrf`] and solves with
//! [`crate::getrs`].
//!
//! # Arguments
//! - `n`, `nrhs`, `a`, `lda`: The order, the number of right hand sides and
//!   the matrix (overwritten by its factors).
//! - `ipiv`: `[out]` pivot indices.
//! - `b`, `ldb`: `[in,out]` the right hand sides, overwritten by `X`.
//!
//! # Errors
//! Validates `n` (1), `nrhs` (2), `lda` (4) and `ldb` (7).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `U(k,k)` is exactly zero (no solution).

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::getrf::{cgetrf, dgetrf, sgetrf, zgetrf};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::options::Trans;

macro_rules! gesv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $getrf:ident, $getrs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(2, "NRHS must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, N)"));
            }
            let info = $getrf(n, n, a, lda, ipiv)?;
            if info == 0 {
                $getrs(Trans::NoTranspose, n, nrhs, a, lda, ipiv, b, ldb)?;
            }
            Ok(info)
        }
    };
}

gesv_wrapper!(
    /// Real Single Precision implementation of gesv
    sgesv,
    f32,
    sgetrf,
    sgetrs
);
gesv_wrapper!(
    /// Real Double Precision implementation of gesv
    dgesv,
    f64,
    dgetrf,
    dgetrs
);
gesv_wrapper!(
    /// Complex Single Precision implementation of gesv
    cgesv,
    Complex<f32>,
    cgetrf,
    cgetrs
);
gesv_wrapper!(
    /// Complex Double Precision implementation of gesv
    zgesv,
    Complex<f64>,
    zgetrf,
    zgetrs
);
