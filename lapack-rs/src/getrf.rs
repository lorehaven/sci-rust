//! Computes an LU factorization of a general matrix using partial pivoting,
//! blocked (`sgetrf`, `dgetrf`, `cgetrf`, `zgetrf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getrf` computes `A = P·L·U` by factoring column panels with
//! [`crate::getrf2`] and updating the trailing matrix with `laswp`, `trsm`
//! and `gemm`; falls back to `getrf2` for small matrices.
//!
//! # Arguments
//! As for [`crate::getrf2`].
//!
//! # Errors
//! Validates `m` (1), `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `U(k,k)` is exactly zero.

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
use crate::getrf2::getrf2;
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::lu::{gemm_buf, laswp, trsm_buf};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! getrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $nm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>) -> Result<i32> {
            getrf(m, n, a.get_data_mut(), lda, ipiv.get_data_mut(), $nm)
        }
    };
}

getrf_wrapper!(
    /// Real Single Precision implementation of getrf
    sgetrf,
    f32,
    "SGETRF"
);
getrf_wrapper!(
    /// Real Double Precision implementation of getrf
    dgetrf,
    f64,
    "DGETRF"
);
getrf_wrapper!(
    /// Complex Single Precision implementation of getrf
    cgetrf,
    Complex<f32>,
    "CGETRF"
);
getrf_wrapper!(
    /// Complex Double Precision implementation of getrf
    zgetrf,
    Complex<f64>,
    "ZGETRF"
);

pub(crate) fn getrf<T>(
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
    ipiv: &mut [i32],
    name: &str,
) -> Result<i32>
where
    T: Jsv + Scalar,
    T::Real: Ops,
{
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let nb = ilaenv(1, name, " ", m, n, -1, -1);
    let mn = mu.min(nu);
    if nb <= 1 || nb as usize >= mn {
        return Ok(getrf2(mu, nu, a, 0, ld, ipiv));
    }
    let nb = nb as usize;
    let (one, minus_one) = (
        T::one(),
        T::one().scale_real(-<T::Real as num_core::One>::one()),
    );
    let mut info = 0;
    let mut j = 1;
    while j <= mn {
        let jb = (mn - j + 1).min(nb);
        let iinfo = getrf2(
            mu - j + 1,
            jb,
            a,
            (j - 1) + (j - 1) * ld,
            ld,
            &mut ipiv[j - 1..],
        );
        if info == 0 && iinfo > 0 {
            info = iinfo + j as i32 - 1;
        }
        for i in j..=mu.min(j + jb - 1) {
            ipiv[i - 1] += j as i32 - 1;
        }
        laswp(j - 1, a, 0, ld, j, j + jb - 1, ipiv, true);
        if j + jb <= nu {
            laswp(
                nu - j - jb + 1,
                a,
                (j + jb - 1) * ld,
                ld,
                j,
                j + jb - 1,
                ipiv,
                true,
            );
            trsm_buf(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                jb,
                nu - j - jb + 1,
                one,
                a,
                (j - 1) + (j - 1) * ld,
                ld,
                (j - 1) + (j + jb - 1) * ld,
                ld,
            );
            if j + jb <= mu {
                gemm_buf(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    mu - j - jb + 1,
                    nu - j - jb + 1,
                    jb,
                    minus_one,
                    a,
                    (j + jb - 1) + (j - 1) * ld,
                    ld,
                    (j - 1) + (j + jb - 1) * ld,
                    ld,
                    one,
                    (j + jb - 1) + (j + jb - 1) * ld,
                    ld,
                );
            }
        }
        j += nb;
    }
    Ok(info)
}
