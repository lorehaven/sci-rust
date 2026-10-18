//! Computes the product `Uᴴ·U` or `L·Lᴴ` of a triangular matrix, blocked
//! (`slauum`, `dlauum`, `clauum`, `zlauum`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Blocked version of [`crate::lauu2`] using `trmm`, `gemm` and `syrk`/`herk`.
//!
//! # Arguments
//! As for [`crate::lauu2`].
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::needless_late_init
)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::lu::{gemm_buf, rk_buf, trmm_buf};
use crate::ilaenv::ilaenv;
use crate::lauu2::lauu2;
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! lauum_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cplx:expr, $nm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<()> {
            lauum(uplo, n, a.get_data_mut(), lda, $cplx, $nm)
        }
    };
}

lauum_wrapper!(
    /// Real Single Precision implementation of lauum
    slauum, f32, false, "SLAUUM"
);
lauum_wrapper!(
    /// Real Double Precision implementation of lauum
    dlauum, f64, false, "DLAUUM"
);
lauum_wrapper!(
    /// Complex Single Precision implementation of lauum
    clauum, Complex<f32>, true, "CLAUUM"
);
lauum_wrapper!(
    /// Complex Double Precision implementation of lauum
    zlauum, Complex<f64>, true, "ZLAUUM"
);

pub(crate) fn lauum<T: Scalar + Number>(
    uplo: Uplo,
    n: i32,
    a: &mut [T],
    lda: i32,
    complex: bool,
    name: &str,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let (nu, ld) = (n as usize, lda as usize);
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    let nb = ilaenv(1, name, &uplo.to_char().to_string(), n, -1, -1, -1);
    if nb <= 1 || nb >= n {
        lauu2(uplo, nu, a, 0, ld, complex);
        return Ok(());
    }
    let nb = nb as usize;
    let one = T::one();
    let (tr, tr2) = if complex {
        (Trans::ConjugateTranspose, Trans::ConjugateTranspose)
    } else {
        (Trans::Transpose, Trans::Transpose)
    };
    let mut i = 1;
    while i <= nu {
        let ib = nb.min(nu - i + 1);
        if uplo == Uplo::Upper {
            trmm_buf(
                Side::Right,
                Uplo::Upper,
                tr,
                Diag::NonUnit,
                i - 1,
                ib,
                one,
                a,
                ix(i, i),
                ld,
                ix(1, i),
                ld,
            );
            lauu2(Uplo::Upper, ib, a, ix(i, i), ld, complex);
            if i + ib <= nu {
                gemm_buf(
                    Trans::NoTranspose,
                    tr,
                    i - 1,
                    ib,
                    nu - i - ib + 1,
                    one,
                    a,
                    ix(1, i + ib),
                    ld,
                    ix(i, i + ib),
                    ld,
                    one,
                    ix(1, i),
                    ld,
                );
                rk_buf(
                    complex,
                    true,
                    true,
                    ib,
                    nu - i - ib + 1,
                    one,
                    a,
                    ix(i, i + ib),
                    ld,
                    one,
                    ix(i, i),
                    ld,
                );
            }
        } else {
            trmm_buf(
                Side::Left,
                Uplo::Lower,
                tr2,
                Diag::NonUnit,
                ib,
                i - 1,
                one,
                a,
                ix(i, i),
                ld,
                ix(i, 1),
                ld,
            );
            lauu2(Uplo::Lower, ib, a, ix(i, i), ld, complex);
            if i + ib <= nu {
                gemm_buf(
                    tr,
                    Trans::NoTranspose,
                    ib,
                    i - 1,
                    nu - i - ib + 1,
                    one,
                    a,
                    ix(i + ib, i),
                    ld,
                    ix(i + ib, 1),
                    ld,
                    one,
                    ix(i, 1),
                    ld,
                );
                rk_buf(
                    complex,
                    false,
                    false,
                    ib,
                    nu - i - ib + 1,
                    one,
                    a,
                    ix(i + ib, i),
                    ld,
                    one,
                    ix(i, i),
                    ld,
                );
            }
        }
        i += nb;
    }
    Ok(())
}
