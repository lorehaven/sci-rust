//! Computes the inverse of a triangular matrix, unblocked (`strti2`, `dtrti2`,
//! `ctrti2`, `ztrti2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trti2` overwrites the upper or lower triangular matrix `A` with its inverse
//! column by column, using `trmv` and `scal`.
//!
//! # Arguments
//! - `uplo`, `diag`: Which triangle is stored and whether `A` is unit
//!   triangular.
//! - `n`, `a`, `lda`: The order, the matrix and its leading dimension.
//!
//! # Errors
//! Validates `n` (3) and `lda` (5).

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
use crate::helpers::lu::{scal_inc, trmv_buf};
use crate::options::{Diag, Trans, Uplo};

macro_rules! trti2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, diag: Diag, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            trti2(uplo, diag, n as usize, a.get_data_mut(), 0, lda as usize);
            Ok(())
        }
    };
}

trti2_wrapper!(
    /// Real Single Precision implementation of trti2
    strti2,
    f32
);
trti2_wrapper!(
    /// Real Double Precision implementation of trti2
    dtrti2,
    f64
);
trti2_wrapper!(
    /// Complex Single Precision implementation of trti2
    ctrti2,
    Complex<f32>
);
trti2_wrapper!(
    /// Complex Double Precision implementation of trti2
    ztrti2,
    Complex<f64>
);

/// The kernel on `A(off)`.
pub(crate) fn trti2<T: Scalar + Number>(
    uplo: Uplo,
    diag: Diag,
    n: usize,
    a: &mut [T],
    off: usize,
    lda: usize,
) {
    if n == 0 {
        return;
    }
    let nounit = diag == Diag::NonUnit;
    let m1 = T::one().scale_real(-<T::Real as num_core::One>::one());
    let ix = |i: usize, j: usize| off + (i - 1) + (j - 1) * lda;
    if uplo == Uplo::Upper {
        for j in 1..=n {
            let ajj;
            if nounit {
                a[ix(j, j)] = T::one().fortran_div(a[ix(j, j)]);
                ajj = a[ix(j, j)].scale_real(-<T::Real as num_core::One>::one());
            } else {
                ajj = m1;
            }
            trmv_buf(
                Uplo::Upper,
                Trans::NoTranspose,
                diag,
                j - 1,
                a,
                off,
                lda,
                ix(1, j),
                1,
            );
            scal_inc(j - 1, ajj, a, ix(1, j), 1);
        }
    } else {
        for j in (1..=n).rev() {
            let ajj;
            if nounit {
                a[ix(j, j)] = T::one().fortran_div(a[ix(j, j)]);
                ajj = a[ix(j, j)].scale_real(-<T::Real as num_core::One>::one());
            } else {
                ajj = m1;
            }
            if j < n {
                trmv_buf(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    diag,
                    n - j,
                    a,
                    ix(j + 1, j + 1),
                    lda,
                    ix(j + 1, j),
                    1,
                );
                scal_inc(n - j, ajj, a, ix(j + 1, j), 1);
            }
        }
    }
}
