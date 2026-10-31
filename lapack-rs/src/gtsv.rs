//! Solves a general tridiagonal system `A·X = B` (`sgtsv`, `dgtsv`, `cgtsv`,
//! `zgtsv`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gtsv` solves the system by Gaussian elimination with partial pivoting.
//!
//! # Arguments
//! - `n`, `nrhs`: The order and the number of right hand sides.
//! - `dl`, `d`, `du`: `[in,out]` the sub-, main and super-diagonals (`dl`
//!   gains the second superdiagonal of `U`).
//! - `b`, `ldb`: The right hand sides, overwritten by the solution.
//!
//! # Errors
//! Validates `n` (1), `nrhs` (2) and `ldb` (7).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `U(i,i)` is exactly zero (no solution).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::unnecessary_cast,
    clippy::assign_op_pattern,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unnecessary_operation,
    clippy::redundant_closure_call,
    clippy::type_complexity,
    clippy::manual_memcpy,
    clippy::zero_prefixed_literal,
    clippy::if_not_else
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};

macro_rules! gtsv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $kernel:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, nrhs: i32, dl: &mut FortranArray<$t>, d: &mut FortranArray<$t>, du: &mut FortranArray<$t>,
            b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(2, "NRHS must be non-negative"));
            }
            if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(7, "LDB must be at least max(1, N)"));
            }
            Ok($kernel(n as usize, nrhs as usize, dl.get_data_mut(), d.get_data_mut(), du.get_data_mut(), b.get_data_mut(), ldb as usize))
        }
    };
}

gtsv_wrapper!(
    /// Real Single Precision implementation of gtsv
    sgtsv,
    f32,
    gtsv_real
);
gtsv_wrapper!(
    /// Real Double Precision implementation of gtsv
    dgtsv,
    f64,
    gtsv_real
);
gtsv_wrapper!(
    /// Complex Single Precision implementation of gtsv
    cgtsv,
    Complex<f32>,
    gtsv_complex
);
gtsv_wrapper!(
    /// Complex Double Precision implementation of gtsv
    zgtsv,
    Complex<f64>,
    gtsv_complex
);

/// Back substitution shared by both forms (`DL` holds the second
/// superdiagonal).
fn back_substitute<T: Scalar + Number>(
    n: usize,
    nrhs: usize,
    dl: &[T],
    d: &[T],
    du: &[T],
    b: &mut [T],
    ldb: usize,
) {
    for j in 0..nrhs {
        let col = &mut b[j * ldb..j * ldb + n];
        col[n - 1] = col[n - 1].fortran_div(d[n - 1]);
        if n > 1 {
            col[n - 2] = (col[n - 2] - du[n - 2] * col[n - 1]).fortran_div(d[n - 2]);
        }
        for i in (0..n.saturating_sub(2)).rev() {
            col[i] = (col[i] - du[i] * col[i + 1] - dl[i] * col[i + 2]).fortran_div(d[i]);
        }
    }
}

pub(crate) fn gtsv_real<T: Scalar + Number>(
    n: usize,
    nrhs: usize,
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    b: &mut [T],
    ldb: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let zero = <T::Real as num_core::Zero>::zero();
    let m1 = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    // Rows 1..n-2 (0-based 0..n-2), then the last pivot row n-2.
    for i in 0..n.saturating_sub(1) {
        let tail = i + 1 >= n - 1; // the final elimination step has no DL/DU(i+1) updates
        if d[i].abs1() >= dl[i].abs1() {
            if d[i].abs1() != zero {
                let fact = dl[i].fortran_div(d[i]);
                d[i + 1] = d[i + 1] - fact * du[i];
                for j in 0..nrhs {
                    b[i + 1 + j * ldb] = b[i + 1 + j * ldb] - fact * b[i + j * ldb];
                }
            } else {
                return i as i32 + 1;
            }
            if !tail {
                dl[i] = T::zero();
            }
        } else {
            let fact = d[i].fortran_div(dl[i]);
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            if !tail {
                dl[i] = du[i + 1];
                du[i + 1] = m1(fact * dl[i]);
            }
            du[i] = temp;
            for j in 0..nrhs {
                let t = b[i + j * ldb];
                b[i + j * ldb] = b[i + 1 + j * ldb];
                b[i + 1 + j * ldb] = t - fact * b[i + 1 + j * ldb];
            }
        }
    }
    if d[n - 1].abs1() == zero {
        return n as i32;
    }
    back_substitute(n, nrhs, dl, d, du, b, ldb);
    0
}

pub(crate) fn gtsv_complex<T: Scalar + Number>(
    n: usize,
    nrhs: usize,
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    b: &mut [T],
    ldb: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let zero = T::zero();
    let m1 = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    for k in 0..n - 1 {
        if dl[k] == zero {
            if d[k] == zero {
                return k as i32 + 1;
            }
        } else if d[k].abs1() >= dl[k].abs1() {
            let mult = dl[k].fortran_div(d[k]);
            d[k + 1] = d[k + 1] - mult * du[k];
            for j in 0..nrhs {
                b[k + 1 + j * ldb] = b[k + 1 + j * ldb] - mult * b[k + j * ldb];
            }
            if k + 1 < n - 1 {
                dl[k] = zero;
            }
        } else {
            let mult = d[k].fortran_div(dl[k]);
            d[k] = dl[k];
            let temp = d[k + 1];
            d[k + 1] = du[k] - mult * temp;
            if k + 1 < n - 1 {
                dl[k] = du[k + 1];
                du[k + 1] = m1(mult * dl[k]);
            }
            du[k] = temp;
            for j in 0..nrhs {
                let t = b[k + j * ldb];
                b[k + j * ldb] = b[k + 1 + j * ldb];
                b[k + 1 + j * ldb] = t - mult * b[k + 1 + j * ldb];
            }
        }
    }
    if d[n - 1] == zero {
        return n as i32;
    }
    back_substitute(n, nrhs, dl, d, du, b, ldb);
    0
}
