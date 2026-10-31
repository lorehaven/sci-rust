//! Equilibrates a positive definite matrix: `poequ`, `poequb` (s/d/c/z).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `poequ` computes `S` so that `diag(S)·A·diag(S)` has unit diagonal;
//! `poequb` restricts `S` to powers of the radix.
//!
//! # Arguments
//! - `n`, `a`, `lda`: The matrix (only the diagonal is read).
//! - `s`: `[out]` the scale factors.
//! - `scond`, `amax`: `[out]` `min(S)/max(S)` and `max |a_ii|`.
//!
//! # Errors
//! Validates `n` (1) and `lda` (3).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the `i`-th diagonal element is not
//! positive.

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{Float, ToPrimitive};

use crate::error::{LapackError, Result};

macro_rules! poequ_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $radix:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, a: &FortranArray<$t>, lda: i32, s: &mut FortranArray<<$t as Scalar>::Real>,
            scond: &mut <$t as Scalar>::Real, amax: &mut <$t as Scalar>::Real,
        ) -> Result<i32> {
            poequ(n, a.get_data(), lda, s.get_data_mut(), scond, amax, $radix)
        }
    };
}

poequ_wrapper!(
    /// Real Single Precision implementation of poequ
    spoequ,
    f32,
    false
);
poequ_wrapper!(
    /// Real Double Precision implementation of poequ
    dpoequ,
    f64,
    false
);
poequ_wrapper!(
    /// Complex Single Precision implementation of poequ
    cpoequ,
    Complex<f32>,
    false
);
poequ_wrapper!(
    /// Complex Double Precision implementation of poequ
    zpoequ,
    Complex<f64>,
    false
);
poequ_wrapper!(
    /// Real Single Precision implementation of poequb
    spoequb,
    f32,
    true
);
poequ_wrapper!(
    /// Real Double Precision implementation of poequb
    dpoequb,
    f64,
    true
);
poequ_wrapper!(
    /// Complex Single Precision implementation of poequb
    cpoequb,
    Complex<f32>,
    true
);
poequ_wrapper!(
    /// Complex Double Precision implementation of poequb
    zpoequb,
    Complex<f64>,
    true
);

fn poequ<T: Scalar + Number>(
    n: i32,
    a: &[T],
    lda: i32,
    s: &mut [T::Real],
    scond: &mut T::Real,
    amax: &mut T::Real,
    radix_scaling: bool,
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            3,
            "LDA must be at least max(1, N)",
        ));
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    if n == 0 {
        *scond = one;
        *amax = zero;
        return Ok(0);
    }
    let (nu, ld) = (n as usize, lda as usize);
    let base = <T::Real as num_core::NumCast>::from(2).unwrap();
    let tmp = -(<T::Real as num_core::NumCast>::from(0.5).unwrap()) / base.ln();
    s[0] = a[0].real_part();
    let mut smin = s[0];
    *amax = s[0];
    for i in 1..nu {
        s[i] = a[i + i * ld].real_part();
        smin = smin.min(s[i]);
        *amax = (*amax).gmax(s[i]);
    }
    if smin <= zero {
        for (i, si) in s.iter().take(nu).enumerate() {
            if *si <= zero {
                return Ok(i as i32 + 1);
            }
        }
    } else {
        for si in s.iter_mut().take(nu) {
            *si = if radix_scaling {
                base.powi((tmp * si.ln()).to_i32().unwrap())
            } else {
                one / si.sqrt()
            };
        }
        *scond = smin.sqrt() / amax.sqrt();
    }
    Ok(0)
}
