//! Solves a system of linear equations with an LU-factored general matrix
//! (`sgetrs`, `dgetrs`, `cgetrs`, `zgetrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getrs` solves `A·X = B`, `Aᵀ·X = B` or `Aᴴ·X = B` using the factorization
//! `A = P·L·U` computed by [`crate::getrf`].
//!
//! # Arguments
//! - `trans`: Which system to solve (for real types `ConjugateTranspose` is
//!   the same as `Transpose`).
//! - `n`, `nrhs`, `a`, `lda`, `ipiv`: The order, the number of right hand
//!   sides, the factors and the pivots.
//! - `b`, `ldb`: `[in,out]` the right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5) and `ldb` (8).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::needless_late_init,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::lu::{laswp, trsm_two};
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! getrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $complex:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            trans: Trans, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32,
            ipiv: &FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            getrs(trans, n, nrhs, a.get_data(), lda, ipiv.get_data(), b.get_data_mut(), ldb, $complex)
        }
    };
}

getrs_wrapper!(
    /// Real Single Precision implementation of getrs
    sgetrs,
    f32,
    false
);
getrs_wrapper!(
    /// Real Double Precision implementation of getrs
    dgetrs,
    f64,
    false
);
getrs_wrapper!(
    /// Complex Single Precision implementation of getrs
    cgetrs,
    Complex<f32>,
    true
);
getrs_wrapper!(
    /// Complex Double Precision implementation of getrs
    zgetrs,
    Complex<f64>,
    true
);

pub(crate) fn getrs<T: Scalar + Number>(
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &[T],
    lda: i32,
    ipiv: &[i32],
    b: &mut [T],
    ldb: i32,
    complex: bool,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDB must be at least max(1, N)",
        ));
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let (nu, rh, ld, ldbu) = (n as usize, nrhs as usize, lda as usize, ldb as usize);
    let one = T::one();
    if trans == Trans::NoTranspose {
        laswp(rh, b, 0, ldbu, 1, nu, ipiv, true);
        trsm_two(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            nu,
            rh,
            one,
            a,
            0,
            ld,
            b,
            0,
            ldbu,
        );
        trsm_two(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            nu,
            rh,
            one,
            a,
            0,
            ld,
            b,
            0,
            ldbu,
        );
    } else {
        // Real routines treat 'C' like 'T'; the complex ones pass TRANS through.
        let t = if complex { trans } else { Trans::Transpose };
        trsm_two(
            Side::Left,
            Uplo::Upper,
            t,
            Diag::NonUnit,
            nu,
            rh,
            one,
            a,
            0,
            ld,
            b,
            0,
            ldbu,
        );
        trsm_two(
            Side::Left,
            Uplo::Lower,
            t,
            Diag::Unit,
            nu,
            rh,
            one,
            a,
            0,
            ld,
            b,
            0,
            ldbu,
        );
        laswp(rh, b, 0, ldbu, 1, nu, ipiv, false);
    }
    Ok(())
}
