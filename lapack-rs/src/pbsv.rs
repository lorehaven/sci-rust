//! Solves a positive definite band system `A·X = B` (`spbsv`, `dpbsv`,
//! `cpbsv`, `zpbsv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbsv` factors with [`crate::pbtrf`] and solves with [`crate::pbtrs`].
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `nrhs`, `ab`, `ldab`: The band system (overwritten by
//!   the factor); `b`, `ldb`: the right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `kd` (3), `nrhs` (4), `ldab` (6) and `ldb` (8).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the leading minor of order `i` is not
//! positive definite.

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
use crate::options::Uplo;
use crate::pbtrf::pbtrf;
use crate::pbtrs::{check, pbtrs};

macro_rules! pbsv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $sname:expr, $cx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, nrhs: i32, ab: &mut FortranArray<$t>, ldab: i32,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            check(n, kd, nrhs, ldab, ldb)?;
            let info = pbtrf($sname, $cx, uplo, n, kd, ab.get_data_mut(), ldab);
            if info == 0 {
                pbtrs($cx, uplo, n, kd, nrhs, ab, ldab, b.get_data_mut(), ldb);
            }
            Ok(info)
        }
    };
}

pbsv_wrapper!(
    /// Real Single Precision implementation of pbsv
    spbsv,
    f32,
    "SPBTRF",
    false
);
pbsv_wrapper!(
    /// Real Double Precision implementation of pbsv
    dpbsv,
    f64,
    "DPBTRF",
    false
);
pbsv_wrapper!(
    /// Complex Single Precision implementation of pbsv
    cpbsv,
    Complex<f32>,
    "CPBTRF",
    true
);
pbsv_wrapper!(
    /// Complex Double Precision implementation of pbsv
    zpbsv,
    Complex<f64>,
    "ZPBTRF",
    true
);
