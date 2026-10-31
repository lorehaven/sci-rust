//! Computes the inverse of a positive definite matrix from its Cholesky
//! factor (`spotri`, `dpotri`, `cpotri`, `zpotri`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `potri` inverts the triangular factor with [`crate::trtri`] and forms
//! `U⁻¹·U⁻ᴴ` (`L⁻ᴴ·L⁻¹`) with [`crate::lauum`].
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: As usual; the chosen triangle of `A⁻¹` is
//!   returned.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `A(k,k)` is zero (singular, not inverted).

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::lauum::{clauum, dlauum, slauum, zlauum};
use crate::options::{Diag, Uplo};
use crate::trtri::{ctrtri, dtrtri, strtri, ztrtri};

macro_rules! potri_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $trtri:ident, $lauum:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            if n == 0 {
                return Ok(0);
            }
            let info = $trtri(uplo, Diag::NonUnit, n, a, lda)?;
            if info > 0 {
                return Ok(info);
            }
            $lauum(uplo, n, a, lda)?;
            Ok(0)
        }
    };
}

potri_wrapper!(
    /// Real Single Precision implementation of potri
    spotri,
    f32,
    strtri,
    slauum
);
potri_wrapper!(
    /// Real Double Precision implementation of potri
    dpotri,
    f64,
    dtrtri,
    dlauum
);
potri_wrapper!(
    /// Complex Single Precision implementation of potri
    cpotri,
    Complex<f32>,
    ctrtri,
    clauum
);
potri_wrapper!(
    /// Complex Double Precision implementation of potri
    zpotri,
    Complex<f64>,
    ztrtri,
    zlauum
);
