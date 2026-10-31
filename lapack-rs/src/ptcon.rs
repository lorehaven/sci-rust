//! Condition estimate for a positive definite tridiagonal matrix (`sptcon`, `dptcon`, `cptcon`, `zptcon`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ptcon` computes `1 / (‖A‖ · ‖A⁻¹‖)` in the 1-norm using the
//! factorization from [`crate::pttrf`].
//!
//! # Arguments
//! - `n`, `d`, `e`: The order and the factors.
//! - `anorm`: The 1-norm of the original matrix.
//! - `work`: `n` real entries (`rwork` for the complex routines).
//!
//! # Errors
//! Validates `n` (1) and `anorm` (4, negative).
//!
//! # Returns
//! The reciprocal condition number.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::pttrf::PtElem;

macro_rules! ptcon_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, d: &FortranArray<$r>, e: &FortranArray<$t>, anorm: $r, work: &mut FortranArray<$r>,
        ) -> Result<$r> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            } else if anorm < 0.0 {
                return Err(LapackError::invalid_argument(4, "ANORM must be non-negative"));
            }
            Ok(ptcon::<$t>(n as usize, d.get_data(), e.get_data(), anorm, work.get_data_mut()))
        }
    };
}

ptcon_wrapper!(
    /// Real Single Precision implementation of ptcon
    sptcon,
    f32,
    f32
);
ptcon_wrapper!(
    /// Real Double Precision implementation of ptcon
    dptcon,
    f64,
    f64
);
ptcon_wrapper!(
    /// Complex Single Precision implementation of ptcon
    cptcon,
    Complex<f32>,
    f32
);
ptcon_wrapper!(
    /// Complex Double Precision implementation of ptcon
    zptcon,
    Complex<f64>,
    f64
);

fn ptcon<T: PtElem>(
    n: usize,
    d: &[T::Real],
    e: &[T],
    anorm: T::Real,
    work: &mut [T::Real],
) -> T::Real {
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    if n == 0 {
        return one;
    } else if anorm == zero {
        return zero;
    }
    if d[..n].iter().any(|&x| x <= zero) {
        return zero;
    }
    work[0] = one;
    for i in 1..n {
        work[i] = one + work[i - 1] * e[i - 1].modulus();
    }
    work[n - 1] = work[n - 1] / d[n - 1];
    for i in (0..n - 1).rev() {
        work[i] = work[i] / d[i] + work[i + 1] * e[i].modulus();
    }
    // IDAMAX: first index of the largest magnitude
    let mut ix = 0;
    let mut dmax = work[0].abs1();
    for i in 1..n {
        if work[i].abs1() > dmax {
            ix = i;
            dmax = work[i].abs1();
        }
    }
    let ainvnm = work[ix].abs1();
    if ainvnm != zero {
        (one / ainvnm) / anorm
    } else {
        zero
    }
}
