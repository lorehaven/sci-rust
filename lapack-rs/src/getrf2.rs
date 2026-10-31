//! Computes an LU factorization of a general matrix using the recursive
//! algorithm (`sgetrf2`, `dgetrf2`, `cgetrf2`, `zgetrf2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `getrf2` computes `A = P·L·U` with partial pivoting by splitting the
//! columns in half and recursing: factor the left half, update the right half
//! (`laswp`, `trsm`, `gemm`), factor the trailing block.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix, overwritten with `L` (unit diagonal not
//!   stored) and `U`.
//! - `ipiv`: `[out]` pivot indices, dimension `min(m, n)`.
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
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::missing_const_for_fn,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::lu::{gemm_buf, laswp, trsm_buf};
use crate::options::{Diag, Side, Trans, Uplo};

macro_rules! getrf2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>) -> Result<i32> {
            getrf2_checked(m, n, a.get_data_mut(), lda, ipiv.get_data_mut())
        }
    };
}

getrf2_wrapper!(
    /// Real Single Precision implementation of getrf2
    sgetrf2,
    f32
);
getrf2_wrapper!(
    /// Real Double Precision implementation of getrf2
    dgetrf2,
    f64
);
getrf2_wrapper!(
    /// Complex Single Precision implementation of getrf2
    cgetrf2,
    Complex<f32>
);
getrf2_wrapper!(
    /// Complex Double Precision implementation of getrf2
    zgetrf2,
    Complex<f64>
);

fn getrf2_checked<T>(m: i32, n: i32, a: &mut [T], lda: i32, ipiv: &mut [i32]) -> Result<i32>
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
    Ok(getrf2(m as usize, n as usize, a, 0, lda as usize, ipiv))
}

/// The recursive kernel on `A(off)`, returning `INFO`.
pub(crate) fn getrf2<T>(
    m: usize,
    n: usize,
    a: &mut [T],
    off: usize,
    lda: usize,
    ipiv: &mut [i32],
) -> i32
where
    T: Jsv + Scalar,
    T::Real: Ops,
{
    if m == 0 || n == 0 {
        return 0;
    }
    let (zero, one) = (T::zero(), T::one());
    let mut info = 0;
    if m == 1 {
        ipiv[0] = 1;
        if a[off] == zero {
            info = 1;
        }
    } else if n == 1 {
        let sfmin = <T::Real as Ops>::safe_min();
        let col: Vec<T> = a[off..off + m].to_vec();
        let i = T::iamax(&col);
        ipiv[0] = i as i32;
        if a[off + i - 1] != zero {
            if i != 1 {
                a.swap(off, off + i - 1);
            }
            if a[off].modulus() >= sfmin {
                let alpha = one.fortran_div(a[off]);
                crate::helpers::lu::scal_window(m - 1, alpha, a, off + 1);
            } else {
                for k in 1..m {
                    a[off + k] = a[off + k].fortran_div(a[off]);
                }
            }
        } else {
            info = 1;
        }
    } else {
        let n1 = m.min(n) / 2;
        let n2 = n - n1;
        let iinfo = getrf2(m, n1, a, off, lda, ipiv);
        if info == 0 && iinfo > 0 {
            info = iinfo;
        }
        laswp(n2, a, off + n1 * lda, lda, 1, n1, ipiv, true);
        trsm_buf(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            n1,
            n2,
            one,
            a,
            off,
            lda,
            off + n1 * lda,
            lda,
        );
        gemm_buf(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m - n1,
            n2,
            n1,
            one.scale_real(-<T::Real as num_core::One>::one()),
            a,
            off + n1,
            lda,
            off + n1 * lda,
            lda,
            one,
            off + n1 + n1 * lda,
            lda,
        );
        let iinfo = getrf2(m - n1, n2, a, off + n1 + n1 * lda, lda, &mut ipiv[n1..]);
        if info == 0 && iinfo > 0 {
            info = iinfo + n1 as i32;
        }
        for i in n1..m.min(n) {
            ipiv[i] += n1 as i32;
        }
        laswp(n1, a, off, lda, n1 + 1, m.min(n), ipiv, true);
    }
    info
}

#[allow(dead_code)]
fn _unused(_: &FortranArray<f64>) {
    let _ = vector::<f64>;
}
