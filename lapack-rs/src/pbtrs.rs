//! Solves a positive definite band system with the Cholesky factor from
//! `pbtrf` (`spbtrs`, `dpbtrs`, `cpbtrs`, `zpbtrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbtrs` solves `A·X = B` with the factorization `A = Uᴴ·U` or `L·Lᴴ`.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `nrhs`, `ab`, `ldab`: The system and its factor.
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `kd` (3), `nrhs` (4), `ldab` (6) and `ldb` (8).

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

use crate::blas::tbsv::tbsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::options::{Diag, Trans, Uplo};

pub(crate) fn check(n: i32, kd: i32, nrhs: i32, ldab: i32, ldb: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(3, "KD must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            4,
            "NRHS must be non-negative",
        ));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            6,
            "LDAB must be at least KD + 1",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

macro_rules! pbtrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, nrhs: i32, ab: &FortranArray<$t>, ldab: i32, b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<()> {
            check(n, kd, nrhs, ldab, ldb)?;
            pbtrs($cx, uplo, n, kd, nrhs, ab, ldab, b.get_data_mut(), ldb);
            Ok(())
        }
    };
}

pbtrs_wrapper!(
    /// Real Single Precision implementation of pbtrs
    spbtrs,
    f32,
    false
);
pbtrs_wrapper!(
    /// Real Double Precision implementation of pbtrs
    dpbtrs,
    f64,
    false
);
pbtrs_wrapper!(
    /// Complex Single Precision implementation of pbtrs
    cpbtrs,
    Complex<f32>,
    true
);
pbtrs_wrapper!(
    /// Complex Double Precision implementation of pbtrs
    zpbtrs,
    Complex<f64>,
    true
);

/// The two triangular band solves for each right hand side.
pub(crate) fn pbtrs<T: Scalar + Number>(
    cx: bool,
    uplo: Uplo,
    n: i32,
    kd: i32,
    nrhs: i32,
    ab: &FortranArray<T>,
    ldab: i32,
    b: &mut [T],
    ldb: i32,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let (nu, ldbu) = (n as usize, ldb as usize);
    let ct = if cx {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let (first, second) = if uplo == Uplo::Upper {
        (ct, Trans::NoTranspose)
    } else {
        (Trans::NoTranspose, ct)
    };
    for j in 0..nrhs as usize {
        let mut x = vector(&b[j * ldbu..j * ldbu + nu]);
        let _ = tbsv(uplo, first, Diag::NonUnit, n, kd, ab, ldab, &mut x, 1);
        let _ = tbsv(uplo, second, Diag::NonUnit, n, kd, ab, ldab, &mut x, 1);
        b[j * ldbu..j * ldbu + nu].copy_from_slice(&x.get_data()[..nu]);
    }
}
