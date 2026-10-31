//! Computes an LU factorization of a general tridiagonal matrix (`sgttrf`,
//! `dgttrf`, `cgttrf`, `zgttrf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gttrf` factors `A = L·U` of an `n`-by-`n` tridiagonal matrix with partial
//! pivoting and row interchanges.
//!
//! # Arguments
//! - `n`: The order.
//! - `dl`, `d`, `du`: `[in,out]` the sub-, main and super-diagonals; on exit
//!   the multipliers of `L`, the diagonal of `U` and its first superdiagonal.
//! - `du2`: `[out]` the second superdiagonal of `U` (`n - 2` entries).
//! - `ipiv`: `[out]` the pivot indices.
//!
//! # Errors
//! Validates `n` (1).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `U(i,i)` is exactly zero.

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
    clippy::zero_prefixed_literal
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};

macro_rules! gttrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, dl: &mut FortranArray<$t>, d: &mut FortranArray<$t>, du: &mut FortranArray<$t>,
            du2: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            }
            Ok(gttrf(n as usize, dl.get_data_mut(), d.get_data_mut(), du.get_data_mut(), du2.get_data_mut(), ipiv.get_data_mut()))
        }
    };
}

gttrf_wrapper!(
    /// Real Single Precision implementation of gttrf
    sgttrf,
    f32
);
gttrf_wrapper!(
    /// Real Double Precision implementation of gttrf
    dgttrf,
    f64
);
gttrf_wrapper!(
    /// Complex Single Precision implementation of gttrf
    cgttrf,
    Complex<f32>
);
gttrf_wrapper!(
    /// Complex Double Precision implementation of gttrf
    zgttrf,
    Complex<f64>
);

#[allow(clippy::float_cmp)]
pub(crate) fn gttrf<T: Scalar + Number>(
    n: usize,
    dl: &mut [T],
    d: &mut [T],
    du: &mut [T],
    du2: &mut [T],
    ipiv: &mut [i32],
) -> i32 {
    if n == 0 {
        return 0;
    }
    let zero = <T::Real as num_core::Zero>::zero();
    for i in 0..n {
        ipiv[i] = i as i32 + 1;
    }
    for i in 0..n.saturating_sub(2) {
        du2[i] = T::zero();
    }
    // One elimination step at row `i` (0-based); `with_du2` is false for the
    // last step.
    let step = |i: usize,
                with_du2: bool,
                dl: &mut [T],
                d: &mut [T],
                du: &mut [T],
                du2: &mut [T],
                ipiv: &mut [i32]| {
        if d[i].abs1() >= dl[i].abs1() {
            if d[i].abs1() != zero {
                let fact = dl[i].fortran_div(d[i]);
                dl[i] = fact;
                d[i + 1] = d[i + 1] - fact * du[i];
            }
        } else {
            let fact = d[i].fortran_div(dl[i]);
            d[i] = dl[i];
            dl[i] = fact;
            let temp = du[i];
            du[i] = d[i + 1];
            d[i + 1] = temp - fact * d[i + 1];
            if with_du2 {
                du2[i] = du[i + 1];
                du[i + 1] = neg(fact * du[i + 1]);
            }
            ipiv[i] = i as i32 + 2;
        }
    };
    for i in 0..n.saturating_sub(2) {
        step(i, true, dl, d, du, du2, ipiv);
    }
    if n > 1 {
        step(n - 2, false, dl, d, du, du2, ipiv);
    }
    for i in 0..n {
        if d[i].abs1() == zero {
            return i as i32 + 1;
        }
    }
    0
}

fn neg<T: Scalar + Number>(z: T) -> T {
    z.scale_real(-<T::Real as num_core::One>::one())
}
