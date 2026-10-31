//! Factorization of a positive definite tridiagonal matrix (`spttrf`, `dpttrf`, `cpttrf`, `zpttrf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pttrf` factors a symmetric (Hermitian) positive definite tridiagonal
//! matrix `A = L·D·Lᴴ`.
//!
//! # Arguments
//! - `n`: The order.
//! - `d`: `[in,out]` the diagonal (real); on exit the diagonal of `D`.
//! - `e`: `[in,out]` the subdiagonal; on exit the subdiagonal of `L`.
//!
//! # Errors
//! Validates `n` (1).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the leading minor of order `i` is not
//! positive definite.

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

/// The element-type specific pieces of the tridiagonal positive definite
/// routines (the diagonal is always real).
pub(crate) trait PtElem: Scalar + Number {
    /// One elimination step: the new `E(i)` and the updated `D(i+1)`.
    fn pt_step(e: Self, d: Self::Real, dnext: Self::Real) -> (Self, Self::Real);
    /// Division by a real, component by component.
    fn div_real(self, r: Self::Real) -> Self;
}

macro_rules! pt_real {
    ($t:ty) => {
        impl PtElem for $t {
            fn pt_step(e: Self, d: Self, dnext: Self) -> (Self, Self) {
                let ne = e / d;
                (ne, dnext - ne * e)
            }
            fn div_real(self, r: Self) -> Self {
                self / r
            }
        }
    };
}
pt_real!(f32);
pt_real!(f64);

macro_rules! pt_complex {
    ($r:ty) => {
        impl PtElem for Complex<$r> {
            fn pt_step(e: Self, d: $r, dnext: $r) -> (Self, $r) {
                let (eir, eii) = (e.re, e.im);
                let f = eir / d;
                let g = eii / d;
                (Complex::new(f, g), dnext - f * eir - g * eii)
            }
            fn div_real(self, r: $r) -> Self {
                Complex::new(self.re / r, self.im / r)
            }
        }
    };
}
pt_complex!(f32);
pt_complex!(f64);

macro_rules! pttrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(n: i32, d: &mut FortranArray<$r>, e: &mut FortranArray<$t>) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            }
            Ok(pttrf(n as usize, d.get_data_mut(), e.get_data_mut()))
        }
    };
}

pttrf_wrapper!(
    /// Real Single Precision implementation of pttrf
    spttrf,
    f32,
    f32
);
pttrf_wrapper!(
    /// Real Double Precision implementation of pttrf
    dpttrf,
    f64,
    f64
);
pttrf_wrapper!(
    /// Complex Single Precision implementation of pttrf
    cpttrf,
    Complex<f32>,
    f32
);
pttrf_wrapper!(
    /// Complex Double Precision implementation of pttrf
    zpttrf,
    Complex<f64>,
    f64
);

/// The factorization; the reference unrolls the loop by four but the
/// arithmetic and the early exit are those of this plain loop.
pub(crate) fn pttrf<T: PtElem>(n: usize, d: &mut [T::Real], e: &mut [T]) -> i32 {
    if n == 0 {
        return 0;
    }
    let zero = <T::Real as num_core::Zero>::zero();
    for i in 0..n - 1 {
        if d[i] <= zero {
            return i as i32 + 1;
        }
        let (ne, dn) = T::pt_step(e[i], d[i], d[i + 1]);
        e[i] = ne;
        d[i + 1] = dn;
    }
    if d[n - 1] <= zero {
        return n as i32;
    }
    0
}
