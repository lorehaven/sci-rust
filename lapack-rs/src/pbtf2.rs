//! Unblocked Cholesky factorization of a positive definite band matrix
//! (`spbtf2`, `dpbtf2`, `cpbtf2`, `zpbtf2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbtf2` computes `A = Uᴴ·U` or `A = L·Lᴴ` of a symmetric (Hermitian)
//! positive definite band matrix with `kd` super- or sub-diagonals.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`: The band storage; overwritten by the factor.
//!
//! # Errors
//! Validates `n` (2), `kd` (3) and `ldab` (5).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(j)` if the leading minor of order `j` is not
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
use num_core::Float;
use num_core::complex::Complex;

use crate::blas::syr::syr;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget};
use crate::options::Uplo;

pub(crate) const fn check(n: i32, kd: i32, ldab: i32, pos: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(pos, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(
            pos + 1,
            "KD must be non-negative",
        ));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            pos + 3,
            "LDAB must be at least KD + 1",
        ));
    }
    Ok(())
}

macro_rules! pbtf2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $cx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32) -> Result<i32> {
            check(n, kd, ldab, 2)?;
            Ok(pbtf2::<$t>($cx, uplo, n as usize, kd as usize, ab.get_data_mut(), ldab as usize))
        }
    };
}

pbtf2_wrapper!(
    /// Real Single Precision implementation of pbtf2
    spbtf2,
    f32,
    false
);
pbtf2_wrapper!(
    /// Real Double Precision implementation of pbtf2
    dpbtf2,
    f64,
    false
);
pbtf2_wrapper!(
    /// Complex Single Precision implementation of pbtf2
    cpbtf2,
    Complex<f32>,
    true
);
pbtf2_wrapper!(
    /// Complex Double Precision implementation of pbtf2
    zpbtf2,
    Complex<f64>,
    true
);

/// The factorization kernel; returns `INFO`.
pub(crate) fn pbtf2<T: Scalar + Number>(
    cx: bool,
    uplo: Uplo,
    n: usize,
    kd: usize,
    ab: &mut [T],
    ldab: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let zero = <T::Real as num_core::Zero>::zero();
    let one = <T::Real as num_core::One>::one();
    let kld = 1.max(ldab.saturating_sub(1));
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ldab;
    let upper = uplo == Uplo::Upper;
    let mone = T::from_real(-one);
    for j in 1..=n {
        let d = if upper { ix(kd + 1, j) } else { ix(1, j) };
        let ajj = ab[d].real_part();
        if ajj <= zero {
            if cx {
                ab[d] = T::from_real(ajj);
            }
            return j as i32;
        }
        let ajj = ajj.sqrt();
        ab[d] = T::from_real(ajj);
        let kn = kd.min(n - j);
        if kn > 0 {
            let r = one / ajj;
            if upper {
                let xo = ix(kd, j + 1);
                for t in 0..kn {
                    ab[xo + t * kld] = ab[xo + t * kld].scale_real(r);
                }
                if cx {
                    for t in 0..kn {
                        ab[xo + t * kld] = ab[xo + t * kld].conjugate();
                    }
                }
                let x = vget(ab, xo, kld, kn);
                let ao = ix(kd + 1, j + 1);
                let mut a = block(ab, ao, kld, kn, kn);
                let _ = syr(
                    cx,
                    Uplo::Upper,
                    kn as i32,
                    mone,
                    &x,
                    1,
                    &mut a,
                    kn.max(1) as i32,
                );
                put_block(ab, ao, kld, kn, kn, &a);
                if cx {
                    for t in 0..kn {
                        ab[xo + t * kld] = ab[xo + t * kld].conjugate();
                    }
                }
            } else {
                let xo = ix(2, j);
                for t in 0..kn {
                    ab[xo + t] = ab[xo + t].scale_real(r);
                }
                let x = vget(ab, xo, 1, kn);
                let ao = ix(1, j + 1);
                let mut a = block(ab, ao, kld, kn, kn);
                let _ = syr(
                    cx,
                    Uplo::Lower,
                    kn as i32,
                    mone,
                    &x,
                    1,
                    &mut a,
                    kn.max(1) as i32,
                );
                put_block(ab, ao, kld, kn, kn, &a);
            }
        }
    }
    0
}
