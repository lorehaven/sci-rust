//! Solves a system of linear equations with a Cholesky-factored positive
//! definite matrix (`spotrs`, `dpotrs`, `cpotrs`, `zpotrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `potrs` solves `A·X = B` using the factorization `A = Uᴴ·U` or `A = L·Lᴴ`
//! computed by [`crate::potrf`].
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`: As usual.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5) and `ldb` (7).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::needless_late_init,
    clippy::if_not_else
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::lu::trsm_two;
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! potrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $tr:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32) -> Result<()> {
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
            if n == 0 || nrhs == 0 {
                return Ok(());
            }
            potrs_kernel(uplo, n as usize, nrhs as usize, a.get_data(), lda as usize, b.get_data_mut(), ldb as usize, $tr);
            Ok(())
        }
    };
}

potrs_wrapper!(
    /// Real Single Precision implementation of potrs
    spotrs,
    f32,
    Trans::Transpose
);
potrs_wrapper!(
    /// Real Double Precision implementation of potrs
    dpotrs,
    f64,
    Trans::Transpose
);
potrs_wrapper!(
    /// Complex Single Precision implementation of potrs
    cpotrs,
    Complex<f32>,
    Trans::ConjugateTranspose
);
potrs_wrapper!(
    /// Complex Double Precision implementation of potrs
    zpotrs,
    Complex<f64>,
    Trans::ConjugateTranspose
);

/// The solve on slices with `tr` = `Transpose` (real) / `ConjugateTranspose`.
pub(crate) fn potrs_kernel<T: Scalar + Number>(
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    b: &mut [T],
    ldb: usize,
    tr: Trans,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let one = T::one();
    if uplo == Uplo::Upper {
        trsm_two(
            Side::Left,
            Uplo::Upper,
            tr,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        trsm_two(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
    } else {
        trsm_two(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
        trsm_two(
            Side::Left,
            Uplo::Lower,
            tr,
            Diag::NonUnit,
            n,
            nrhs,
            one,
            a,
            0,
            lda,
            b,
            0,
            ldb,
        );
    }
}
