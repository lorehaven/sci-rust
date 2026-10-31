//! Computes the inverse of a triangular matrix, blocked (`strtri`, `dtrtri`,
//! `ctrtri`, `ztrtri`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trtri` inverts an upper or lower triangular matrix in place, blocking with
//! `trmm`/`trsm` and [`crate::trti2`] on the diagonal blocks.
//!
//! # Arguments
//! As for [`crate::trti2`].
//!
//! # Errors
//! Validates `n` (3) and `lda` (5).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(k)` if `A(k,k)` is exactly zero (singular).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::needless_late_init
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::lu::{trmm_buf, trsm_buf};
use crate::ilaenv::ilaenv;
use crate::options::{Diag, Side, Trans, Uplo};
use crate::trti2::trti2;

macro_rules! trtri_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $nm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, diag: Diag, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<i32> {
            trtri(uplo, diag, n, a.get_data_mut(), lda, $nm)
        }
    };
}

trtri_wrapper!(
    /// Real Single Precision implementation of trtri
    strtri,
    f32,
    "STRTRI"
);
trtri_wrapper!(
    /// Real Double Precision implementation of trtri
    dtrtri,
    f64,
    "DTRTRI"
);
trtri_wrapper!(
    /// Complex Single Precision implementation of trtri
    ctrtri,
    Complex<f32>,
    "CTRTRI"
);
trtri_wrapper!(
    /// Complex Double Precision implementation of trtri
    ztrtri,
    Complex<f64>,
    "ZTRTRI"
);

pub(crate) fn trtri<T: Scalar + Number>(
    uplo: Uplo,
    diag: Diag,
    n: i32,
    a: &mut [T],
    lda: i32,
    name: &str,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let (nu, ld) = (n as usize, lda as usize);
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    let nounit = diag == Diag::NonUnit;
    if nounit {
        for k in 1..=nu {
            if a[ix(k, k)] == T::zero() {
                return Ok(k as i32);
            }
        }
    }
    let opts = format!("{}{}", uplo.to_char(), diag.to_char());
    let nb = ilaenv(1, name, &opts, n, -1, -1, -1);
    let (one, mone) = (
        T::one(),
        T::one().scale_real(-<T::Real as num_core::One>::one()),
    );
    if nb <= 1 || nb >= n {
        trti2(uplo, diag, nu, a, 0, ld);
    } else {
        let nb = nb as usize;
        if uplo == Uplo::Upper {
            let mut j = 1;
            while j <= nu {
                let jb = nb.min(nu - j + 1);
                trmm_buf(
                    Side::Left,
                    Uplo::Upper,
                    Trans::NoTranspose,
                    diag,
                    j - 1,
                    jb,
                    one,
                    a,
                    0,
                    ld,
                    ix(1, j),
                    ld,
                );
                trsm_buf(
                    Side::Right,
                    Uplo::Upper,
                    Trans::NoTranspose,
                    diag,
                    j - 1,
                    jb,
                    mone,
                    a,
                    ix(j, j),
                    ld,
                    ix(1, j),
                    ld,
                );
                trti2(Uplo::Upper, diag, jb, a, ix(j, j), ld);
                j += nb;
            }
        } else {
            let nn = ((nu - 1) / nb) * nb + 1;
            let mut j = nn as i64;
            while j >= 1 {
                let ju = j as usize;
                let jb = nb.min(nu - ju + 1);
                if ju + jb <= nu {
                    trmm_buf(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        nu - ju - jb + 1,
                        jb,
                        one,
                        a,
                        ix(ju + jb, ju + jb),
                        ld,
                        ix(ju + jb, ju),
                        ld,
                    );
                    trsm_buf(
                        Side::Right,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        diag,
                        nu - ju - jb + 1,
                        jb,
                        mone,
                        a,
                        ix(ju, ju),
                        ld,
                        ix(ju + jb, ju),
                        ld,
                    );
                }
                trti2(Uplo::Lower, diag, jb, a, ix(ju, ju), ld);
                j -= nb as i64;
            }
        }
    }
    Ok(0)
}
