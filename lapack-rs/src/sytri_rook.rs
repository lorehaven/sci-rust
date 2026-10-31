//! Inverse from the rook Bunch-Kaufman: `sytri_rook`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the inverse of `A` from the factorization computed by
//! [`crate::sytrf_rook`] / [`crate::hetrf_rook`].
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The factors; overwritten by the triangle of the
//!   inverse.
//! - `ipiv`: The pivot details from the factorization.
//! - `work`: Workspace of `n` entries.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero (singular).

#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::Result;
use crate::options::Uplo;
use crate::sytf2::check;
use crate::sytri::sytri;

macro_rules! sytri_rook_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, lda)?;
            Ok(sytri::<$t>(
                true, $herm, uplo, n as usize, a.get_data_mut(), lda as usize, ipiv.get_data(),
                work.get_data_mut(),
            ))
        }
    };
}

sytri_rook_wrapper!(
    /// Real Single Precision implementation of `sytri_rook`
    ssytri_rook,
    f32,
    false
);
sytri_rook_wrapper!(
    /// Real Double Precision implementation of `sytri_rook`
    dsytri_rook,
    f64,
    false
);
sytri_rook_wrapper!(
    /// Complex Single Precision implementation of `sytri_rook` (symmetric)
    csytri_rook,
    Complex<f32>,
    false
);
sytri_rook_wrapper!(
    /// Complex Double Precision implementation of `sytri_rook` (symmetric)
    zsytri_rook,
    Complex<f64>,
    false
);
sytri_rook_wrapper!(
    /// Complex Single Precision implementation of `hetri_rook` (Hermitian)
    chetri_rook,
    Complex<f32>,
    true
);
sytri_rook_wrapper!(
    /// Complex Double Precision implementation of `hetri_rook` (Hermitian)
    zhetri_rook,
    Complex<f64>,
    true
);
