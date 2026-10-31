//! Scale factors for a positive definite band matrix (`spbequ`, `dpbequ`,
//! `cpbequ`, `zpbequ`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbequ` computes `s(i) = 1/sqrt(a(i,i))` equilibrating a symmetric
//! (Hermitian) positive definite band matrix.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The band matrix.
//! - `s`, `scond`, `amax`: `[out]` the factors, their ratio and the largest
//!   diagonal entry.
//!
//! # Errors
//! Validates `n` (2), `kd` (3) and `ldab` (5).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if the `i`-th diagonal entry is not positive.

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

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::Result;
use crate::options::Uplo;
use crate::pbtf2::check;

macro_rules! pbequ_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, ab: &FortranArray<$t>, ldab: i32, s: &mut FortranArray<$r>,
            scond: &mut $r, amax: &mut $r,
        ) -> Result<i32> {
            check(n, kd, ldab, 2)?;
            let nu = n as usize;
            if nu == 0 {
                *scond = 1.0;
                *amax = 0.0;
                return Ok(0);
            }
            let j = if uplo == Uplo::Upper { kd as usize } else { 0 };
            let ld = ldab as usize;
            let (abd, sd) = (ab.get_data(), s.get_data_mut());
            sd[0] = abd[j].real_part();
            let mut smin = sd[0];
            *amax = sd[0];
            for i in 1..nu {
                sd[i] = abd[j + i * ld].real_part();
                smin = smin.min(sd[i]);
                *amax = (*amax).gmax(sd[i]);
            }
            if smin <= 0.0 {
                for i in 0..nu {
                    if sd[i] <= 0.0 {
                        return Ok(i as i32 + 1);
                    }
                }
            } else {
                for v in sd.iter_mut().take(nu) {
                    *v = 1.0 / v.sqrt();
                }
                *scond = smin.sqrt() / amax.sqrt();
            }
            Ok(0)
        }
    };
}

pbequ_wrapper!(
    /// Real Single Precision implementation of pbequ
    spbequ,
    f32,
    f32
);
pbequ_wrapper!(
    /// Real Double Precision implementation of pbequ
    dpbequ,
    f64,
    f64
);
pbequ_wrapper!(
    /// Complex Single Precision implementation of pbequ
    cpbequ,
    Complex<f32>,
    f32
);
pbequ_wrapper!(
    /// Complex Double Precision implementation of pbequ
    zpbequ,
    Complex<f64>,
    f64
);
