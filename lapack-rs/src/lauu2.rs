//! Computes the product `Uᴴ·U` or `L·Lᴴ` of a triangular matrix, unblocked
//! (`slauu2`, `dlauu2`, `clauu2`, `zlauu2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lauu2` overwrites the triangular factor `U` (or `L`) of `A` with the upper
//! (lower) triangle of the product `U·Uᴴ` (`Lᴴ·L`).
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: Which triangle, the order, the matrix.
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
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::lu::{dot_buf, gemm_buf, gemv_buf, lacgv_inc, rscal_inc, scal_inc};
use crate::options::{Trans, Uplo};

macro_rules! lauu2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cplx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            }
            if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            lauu2(uplo, n as usize, a.get_data_mut(), 0, lda as usize, $cplx);
            Ok(())
        }
    };
}

lauu2_wrapper!(
    /// Real Single Precision implementation of lauu2
    slauu2,
    f32,
    false
);
lauu2_wrapper!(
    /// Real Double Precision implementation of lauu2
    dlauu2,
    f64,
    false
);
lauu2_wrapper!(
    /// Complex Single Precision implementation of lauu2
    clauu2,
    Complex<f32>,
    true
);
lauu2_wrapper!(
    /// Complex Double Precision implementation of lauu2
    zlauu2,
    Complex<f64>,
    true
);

/// The kernel on `A(off)`.
pub(crate) fn lauu2<T: Scalar + Number>(
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    off: usize,
    lda: usize,
    complex: bool,
) {
    if n == 0 {
        return;
    }
    let one = T::one();
    let ix = |i: usize, j: usize| off + (i - 1) + (j - 1) * lda;
    if complex {
        // Level-3 form: each diagonal entry multiplies its own column (row)
        // after a one-column `GEMM`, and is then forced real.
        if uplo == Uplo::Upper {
            for j in 1..=n {
                let ajj = a[ix(j, j)].conjugate();
                if j == n {
                    scal_inc(n, ajj, a, ix(1, n), 1);
                } else {
                    gemm_buf(
                        Trans::NoTranspose,
                        Trans::ConjugateTranspose,
                        j,
                        1,
                        n - j,
                        one,
                        a,
                        ix(1, j + 1),
                        lda,
                        ix(j, j + 1),
                        lda,
                        ajj,
                        ix(1, j),
                        lda,
                    );
                }
                a[ix(j, j)] = T::from_real(a[ix(j, j)].real_part());
            }
        } else {
            for i in 1..=n {
                let aii = a[ix(i, i)].conjugate();
                if i == n {
                    scal_inc(n, aii, a, ix(n, 1), lda);
                } else {
                    gemm_buf(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        1,
                        i,
                        n - i,
                        one,
                        a,
                        ix(i + 1, i),
                        lda,
                        ix(i + 1, 1),
                        lda,
                        aii,
                        ix(i, 1),
                        lda,
                    );
                }
                a[ix(i, i)] = T::from_real(a[ix(i, i)].real_part());
            }
        }
        return;
    }
    if uplo == Uplo::Upper {
        for i in 1..=n {
            let aii = a[ix(i, i)];
            if i < n {
                if complex {
                    let r = aii.real_part();
                    let d = dot_buf(n - i, a, ix(i, i + 1), lda, ix(i, i + 1), lda, true);
                    a[ix(i, i)] = T::from_real(r * r + d.real_part());
                    lacgv_inc(n - i, a, ix(i, i + 1), lda);
                    gemv_buf(
                        Trans::NoTranspose,
                        i - 1,
                        n - i,
                        one,
                        a,
                        ix(1, i + 1),
                        lda,
                        ix(i, i + 1),
                        lda,
                        T::from_real(r),
                        ix(1, i),
                        1,
                    );
                    lacgv_inc(n - i, a, ix(i, i + 1), lda);
                } else {
                    a[ix(i, i)] = dot_buf(n - i + 1, a, ix(i, i), lda, ix(i, i), lda, false);
                    gemv_buf(
                        Trans::NoTranspose,
                        i - 1,
                        n - i,
                        one,
                        a,
                        ix(1, i + 1),
                        lda,
                        ix(i, i + 1),
                        lda,
                        aii,
                        ix(1, i),
                        1,
                    );
                }
            } else if complex {
                rscal_inc::<T>(i, aii.real_part(), a, ix(1, i), 1);
            } else {
                scal_inc(i, aii, a, ix(1, i), 1);
            }
        }
    } else {
        for i in 1..=n {
            let aii = a[ix(i, i)];
            if i < n {
                if complex {
                    let r = aii.real_part();
                    let d = dot_buf(n - i, a, ix(i + 1, i), 1, ix(i + 1, i), 1, true);
                    a[ix(i, i)] = T::from_real(r * r + d.real_part());
                    lacgv_inc(i - 1, a, ix(i, 1), lda);
                    gemv_buf(
                        Trans::ConjugateTranspose,
                        n - i,
                        i - 1,
                        one,
                        a,
                        ix(i + 1, 1),
                        lda,
                        ix(i + 1, i),
                        1,
                        T::from_real(r),
                        ix(i, 1),
                        lda,
                    );
                    lacgv_inc(i - 1, a, ix(i, 1), lda);
                } else {
                    a[ix(i, i)] = dot_buf(n - i + 1, a, ix(i, i), 1, ix(i, i), 1, false);
                    gemv_buf(
                        Trans::Transpose,
                        n - i,
                        i - 1,
                        one,
                        a,
                        ix(i + 1, 1),
                        lda,
                        ix(i + 1, i),
                        1,
                        aii,
                        ix(i, 1),
                        lda,
                    );
                }
            } else if complex {
                rscal_inc::<T>(i, aii.real_part(), a, ix(i, 1), lda);
            } else {
                scal_inc(i, aii, a, ix(i, 1), lda);
            }
        }
    }
}
