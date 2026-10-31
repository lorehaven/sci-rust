//! Driver for the rook Bunch-Kaufman: `sysv_rook`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Factors `A` with [`crate::sytrf_rook`] and solves with
//! [`crate::sytrs_rook`].
//!
//! # Arguments
//! - `uplo`, `n`, `nrhs`, `a`, `lda`, `ipiv`, `b`, `ldb`, `work`: As in
//!   [`crate::sysv`]; `work` has at least one entry, and `*_work_size`
//!   returns the optimal length.
//!
//! # Errors
//! Validates `n` (2), `nrhs` (3), `lda` (5), `ldb` (8) and that `work` is not
//! empty (10).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `D(i,i)` is exactly zero (no solution).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jsv::Jsv;
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::Uplo;
use crate::pttrf::PtElem;
use crate::sytrf_rook::sytrf_rook;
use crate::sytrs::check;
use crate::sytrs_rook::sytrs_rook;

macro_rules! sysv_rook_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $herm:expr, $sname:expr, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            ipiv: &mut FortranArray<i32>, b: &mut FortranArray<$t>, ldb: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, nrhs, lda, ldb)?;
            if work.get_data().is_empty() {
                return Err(LapackError::invalid_argument(10, "LWORK must be at least 1"));
            }
            Ok(sysv_rook::<$t>(
                $herm, $sname, uplo, n as usize, nrhs as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), b.get_data_mut(), ldb as usize, work.get_data_mut(),
                $lam(MachineParam::SafeMin),
            ))
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            if n == 0 {
                return 1;
            }
            let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
            1.max(n.max(0) as usize * nb.max(0) as usize)
        }
    };
}

sysv_rook_wrapper!(
    /// Real Single Precision implementation of `sysv_rook`
    ssysv_rook,
    ssysv_rook_work_size,
    f32,
    false,
    "SSYTRF_ROOK",
    slamch
);
sysv_rook_wrapper!(
    /// Real Double Precision implementation of `sysv_rook`
    dsysv_rook,
    dsysv_rook_work_size,
    f64,
    false,
    "DSYTRF_ROOK",
    dlamch
);
sysv_rook_wrapper!(
    /// Complex Single Precision implementation of `sysv_rook` (symmetric)
    csysv_rook,
    csysv_rook_work_size,
    Complex<f32>,
    false,
    "CSYTRF_ROOK",
    slamch
);
sysv_rook_wrapper!(
    /// Complex Double Precision implementation of `sysv_rook` (symmetric)
    zsysv_rook,
    zsysv_rook_work_size,
    Complex<f64>,
    false,
    "ZSYTRF_ROOK",
    dlamch
);
sysv_rook_wrapper!(
    /// Complex Single Precision implementation of `hesv_rook` (Hermitian)
    chesv_rook,
    chesv_rook_work_size,
    Complex<f32>,
    true,
    "CHETRF_ROOK",
    slamch
);
sysv_rook_wrapper!(
    /// Complex Double Precision implementation of `hesv_rook` (Hermitian)
    zhesv_rook,
    zhesv_rook_work_size,
    Complex<f64>,
    true,
    "ZHETRF_ROOK",
    dlamch
);

fn sysv_rook<T>(
    herm: bool,
    name: &str,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    b: &mut [T],
    ldb: usize,
    work: &mut [T],
    sfmin: T::Real,
) -> i32
where
    T: PtElem + Jsv,
    T::Real: num_core::Float,
{
    let lwork = work.len();
    let lwkopt = if n == 0 {
        1
    } else {
        let nb = ilaenv(
            1,
            name,
            if uplo == Uplo::Upper { "U" } else { "L" },
            n as i32,
            -1,
            -1,
            -1,
        );
        1.max(n * nb.max(0) as usize)
    };
    let info = sytrf_rook::<T>(herm, name, uplo, n, a, lda, ipiv, work, lwork, sfmin, None);
    if info == 0 {
        sytrs_rook::<T>(herm, uplo, n, nrhs, a, lda, ipiv, b, ldb);
    }
    work[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    info
}

macro_rules! sysv_rk_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $herm:expr, $sname:expr, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs; for the `_rk` forms `ldb` is argument 9 and `work` 11.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<$t>, lda: i32,
            e: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>, b: &mut FortranArray<$t>,
            ldb: i32, work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, nrhs, lda, ldb).map_err(|err| {
                if err.info() == -8 {
                    LapackError::invalid_argument(9, "LDB must be at least max(1, N)")
                } else {
                    err
                }
            })?;
            if work.get_data().is_empty() {
                return Err(LapackError::invalid_argument(11, "LWORK must be at least 1"));
            }
            let lwork = work.get_data().len();
            let lwkopt = if n == 0 {
                1
            } else {
                let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
                1.max(n as usize * nb.max(0) as usize)
            };
            let info = sytrf_rook::<$t>(
                $herm, $sname, uplo, n as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), work.get_data_mut(), lwork, $lam(MachineParam::SafeMin),
                Some(e.get_data_mut()),
            );
            if info == 0 {
                crate::sytrs_3::sytrs_3::<$t>(
                    $herm, uplo, n as usize, nrhs as usize, a.get_data(), lda as usize,
                    e.get_data(), ipiv.get_data(), b.get_data_mut(), ldb as usize,
                )?;
            }
            work.get_data_mut()[0] =
                <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(lwkopt).unwrap());
            Ok(info)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            if n == 0 {
                return 1;
            }
            let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
            1.max(n.max(0) as usize * nb.max(0) as usize)
        }
    };
}

sysv_rk_wrapper!(
    /// Real Single Precision implementation of `sysv_rk`
    ssysv_rk,
    ssysv_rk_work_size,
    f32,
    false,
    "SSYTRF_RK",
    slamch
);
sysv_rk_wrapper!(
    /// Real Double Precision implementation of `sysv_rk`
    dsysv_rk,
    dsysv_rk_work_size,
    f64,
    false,
    "DSYTRF_RK",
    dlamch
);
sysv_rk_wrapper!(
    /// Complex Single Precision implementation of `sysv_rk` (symmetric)
    csysv_rk,
    csysv_rk_work_size,
    Complex<f32>,
    false,
    "CSYTRF_RK",
    slamch
);
sysv_rk_wrapper!(
    /// Complex Double Precision implementation of `sysv_rk` (symmetric)
    zsysv_rk,
    zsysv_rk_work_size,
    Complex<f64>,
    false,
    "ZSYTRF_RK",
    dlamch
);
sysv_rk_wrapper!(
    /// Complex Single Precision implementation of `hesv_rk` (Hermitian)
    chesv_rk,
    chesv_rk_work_size,
    Complex<f32>,
    true,
    "CHETRF_RK",
    slamch
);
sysv_rk_wrapper!(
    /// Complex Double Precision implementation of `hesv_rk` (Hermitian)
    zhesv_rk,
    zhesv_rk_work_size,
    Complex<f64>,
    true,
    "ZHETRF_RK",
    dlamch
);
