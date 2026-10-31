//! Solves a general band system `A·X = B` (`sgbsv`, `dgbsv`, `cgbsv`,
//! `zgbsv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbsv` factors the band matrix with [`crate::gbtrf`] and solves with
//! [`crate::gbtrs`].
//!
//! # Arguments
//! - `n`, `kl`, `ku`, `nrhs`: The order, bandwidths and right hand sides.
//! - `ab`, `ldab`: `[in,out]` the band matrix (`ldab >= 2·kl + ku + 1`);
//!   overwritten by the factors.
//! - `ipiv`: `[out]` the pivots.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (1), `kl` (2), `ku` (3), `nrhs` (4), `ldab` (6) and `ldb`
//! (9).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `U(i,i)` is exactly zero.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::Result;
use crate::gbtrf::gbtrf;
use crate::gbtrs::{check, gbtrs};
use crate::options::Trans;

macro_rules! gbsv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $sname:expr, $complex:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, kl: i32, ku: i32, nrhs: i32, ab: &mut FortranArray<$t>, ldab: i32, ipiv: &mut FortranArray<i32>,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            check(n, kl, ku, nrhs, ldab, ldb, 1)?;
            let info = gbtrf($sname, n, n, kl, ku, ab.get_data_mut(), ldab, ipiv.get_data_mut());
            if info == 0 {
                gbtrs($complex, Trans::NoTranspose, n, kl, ku, nrhs, ab.get_data(), ldab, ipiv.get_data(), b.get_data_mut(), ldb);
            }
            Ok(info)
        }
    };
}

gbsv_wrapper!(
    /// Real Single Precision implementation of gbsv
    sgbsv,
    f32,
    "SGBTRF",
    false
);
gbsv_wrapper!(
    /// Real Double Precision implementation of gbsv
    dgbsv,
    f64,
    "DGBTRF",
    false
);
gbsv_wrapper!(
    /// Complex Single Precision implementation of gbsv
    cgbsv,
    Complex<f32>,
    "CGBTRF",
    true
);
gbsv_wrapper!(
    /// Complex Double Precision implementation of gbsv
    zgbsv,
    Complex<f64>,
    "ZGBTRF",
    true
);
