//! Inverse from a Bunch-Kaufman factorization, blocked: `sytri2`, `sytri2x`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytri2` (`hetri2`) computes the inverse of a matrix factorized by
//! `sytrf` (`hetrf`); it runs the unblocked `sytri` when the block size
//! covers the matrix and otherwise `sytri2x`, which works in blocks of `nb`
//! columns after converting the factors with `syconv`.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`, `ipiv`: As in the reference; `a` is
//!   overwritten by the inverse.
//! - `work`: For `sytri2`, at least `sytri2_work_size`; for `sytri2x`,
//!   `(n + nb + 1) * (nb + 3)` entries.
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and, for `sytri2`, `work` (7).
//!
//! # Returns
//! `Ok(info)`: a positive `info` is a zero diagonal block (singular `D`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::heswapr::{cheswapr, zheswapr};
use crate::ilaenv::ilaenv;
use crate::options::Uplo;
use crate::syswapr::{csyswapr, dsyswapr, ssyswapr, zsyswapr};
use crate::sytri::sytri;
use crate::sytri_3::{Swapr, sytri_3x};
use crate::sytrs2::syconv;

macro_rules! sytri2_wrapper {
    ($(#[$doc:meta])* $name:ident, $namex:ident, $size:ident, $t:ty, $herm:expr, $ge:expr,
     $nbname:literal, $trname:literal, $swapr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let nbmax = ilaenv(1, $nbname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
            let minsize = $size(uplo, n);
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            } else if work.get_data().len() < minsize {
                return Err(LapackError::invalid_argument(7, "LWORK is too small"));
            }
            if n == 0 {
                return Ok(0);
            }
            if nbmax >= n {
                Ok(sytri::<$t>(
                    false, $herm, uplo, n as usize, a.get_data_mut(), lda as usize,
                    ipiv.get_data(), work.get_data_mut(),
                ))
            } else {
                $namex(uplo, n, a, lda, ipiv, work, nbmax)
            }
        }

        /// The blocked kernel with an explicit block size `nb`.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $namex(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$t>, nb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            if n == 0 {
                return Ok(0);
            }
            let nb = nb.max(1);
            syconv(
                uplo, true, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data(),
                &mut work.get_data_mut()[..n as usize],
            );
            let swapr: Swapr<$t> = $swapr;
            Ok(sytri_3x::<$t>(
                $herm, uplo, n as usize, a, lda as usize, &[], ipiv.get_data(),
                work.get_data_mut(), nb as usize, swapr, $trname, Some($ge),
            ))
        }

        /// The `work` length `sytri2` needs.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            let nbmax = i64::from(ilaenv(1, $nbname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1));
            let n = i64::from(n);
            let m = if n == 0 && ($herm || !$ge) {
                1
            } else if nbmax >= n {
                n
            } else {
                (n + nbmax + 1) * (nbmax + 3)
            };
            m.max(0) as usize
        }
    };
}

sytri2_wrapper!(
    /// Real Single Precision implementation of `sytri2`
    ssytri2,
    ssytri2x,
    ssytri2_work_size,
    f32,
    false,
    false,
    "SSYTRF",
    "STRTRI",
    ssyswapr
);
sytri2_wrapper!(
    /// Real Double Precision implementation of `sytri2`
    dsytri2,
    dsytri2x,
    dsytri2_work_size,
    f64,
    false,
    false,
    "DSYTRI2",
    "DTRTRI",
    dsyswapr
);
sytri2_wrapper!(
    /// Complex Single Precision implementation of `sytri2` (symmetric)
    csytri2,
    csytri2x,
    csytri2_work_size,
    Complex<f32>,
    false,
    true,
    "CSYTRI2",
    "CTRTRI",
    csyswapr
);
sytri2_wrapper!(
    /// Complex Double Precision implementation of `sytri2` (symmetric)
    zsytri2,
    zsytri2x,
    zsytri2_work_size,
    Complex<f64>,
    false,
    true,
    "ZSYTRI2",
    "ZTRTRI",
    zsyswapr
);
sytri2_wrapper!(
    /// Complex Single Precision implementation of `hetri2` (Hermitian)
    chetri2,
    chetri2x,
    chetri2_work_size,
    Complex<f32>,
    true,
    true,
    "CHETRF",
    "CTRTRI",
    cheswapr
);
sytri2_wrapper!(
    /// Complex Double Precision implementation of `hetri2` (Hermitian)
    zhetri2,
    zhetri2x,
    zhetri2_work_size,
    Complex<f64>,
    true,
    true,
    "ZHETRF",
    "ZTRTRI",
    zheswapr
);
