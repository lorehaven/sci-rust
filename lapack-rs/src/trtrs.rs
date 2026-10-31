//! Solves a triangular system of linear equations (`strtrs`, `dtrtrs`,
//! `ctrtrs`, `ztrtrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trtrs` solves `A·X = B`, `Aᵀ·X = B` or `Aᴴ·X = B` with a triangular
//! matrix, after checking that `A` is nonsingular.
//!
//! # Arguments
//! - `uplo`, `trans`, `diag`, `n`, `nrhs`, `a`, `lda`, `b`, `ldb`: As usual.
//!
//! # Errors
//! Validates `n` (4), `nrhs` (5), `lda` (7) and `ldb` (9).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `A(k,k)` is exactly zero (no solve done).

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

macro_rules! trtrs_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, a: &FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(4, "N must be non-negative"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(5, "NRHS must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDA must be at least max(1, N)"));
            }
            if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(9, "LDB must be at least max(1, N)"));
            }
            Ok(trtrs_kernel(uplo, trans, diag, n as usize, nrhs as usize, a.get_data(), lda as usize, b.get_data_mut(), ldb as usize))
        }
    };
}

trtrs_wrapper!(
    /// Real Single Precision implementation of trtrs
    strtrs,
    f32
);
trtrs_wrapper!(
    /// Real Double Precision implementation of trtrs
    dtrtrs,
    f64
);
trtrs_wrapper!(
    /// Complex Single Precision implementation of trtrs
    ctrtrs,
    Complex<f32>
);
trtrs_wrapper!(
    /// Complex Double Precision implementation of trtrs
    ztrtrs,
    Complex<f64>
);

/// The solve on slices: returns `k > 0` if `A(k,k)` is exactly zero.
pub(crate) fn trtrs_kernel<T: Scalar + Number>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    n: usize,
    nrhs: usize,
    a: &[T],
    lda: usize,
    b: &mut [T],
    ldb: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    if diag == Diag::NonUnit {
        for k in 1..=n {
            if a[(k - 1) + (k - 1) * lda] == T::zero() {
                return k as i32;
            }
        }
    }
    trsm_two(
        Side::Left,
        uplo,
        trans,
        diag,
        n,
        nrhs,
        T::one(),
        a,
        0,
        lda,
        b,
        0,
        ldb,
    );
    0
}
