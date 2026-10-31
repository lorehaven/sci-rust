//! Solves a positive definite tridiagonal system (`sptsv`, `dptsv`,
//! `cptsv`, `zptsv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ptsv` factors `A = L·D·Lᴴ` with [`crate::pttrf`] and solves `A·X = B`
//! with [`crate::pttrs`].
//!
//! # Arguments
//! - `n`, `nrhs`: The order and the number of right hand sides.
//! - `d`, `e`: `[in,out]` the diagonal and subdiagonal; overwritten by the
//!   factorization.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (1), `nrhs` (2) and `ldb` (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the leading minor of order `i` is not
//! positive definite (no solution computed).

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

use crate::error::{LapackError, Result};
use crate::options::Uplo;
use crate::pttrf::pttrf;
use crate::pttrs::pttrs;

macro_rules! ptsv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $complex:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, nrhs: i32, d: &mut FortranArray<$r>, e: &mut FortranArray<$t>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            } else if nrhs < 0 {
                return Err(LapackError::invalid_argument(2, "NRHS must be non-negative"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(6, "LDB must be at least max(1, N)"));
            }
            let info = pttrf::<$t>(n as usize, d.get_data_mut(), e.get_data_mut());
            if info == 0 {
                pttrs::<$t>($complex, Uplo::Lower, "PTSV", n, nrhs, d.get_data(), e.get_data(), b.get_data_mut(), ldb);
            }
            Ok(info)
        }
    };
}

ptsv_wrapper!(
    /// Real Single Precision implementation of ptsv
    sptsv,
    f32,
    f32,
    false
);
ptsv_wrapper!(
    /// Real Double Precision implementation of ptsv
    dptsv,
    f64,
    f64,
    false
);
ptsv_wrapper!(
    /// Complex Single Precision implementation of ptsv
    cptsv,
    Complex<f32>,
    f32,
    true
);
ptsv_wrapper!(
    /// Complex Double Precision implementation of ptsv
    zptsv,
    Complex<f64>,
    f64,
    true
);
