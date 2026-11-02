//! Unblocked LU factorization of a general band matrix (`sgbtf2`, `dgbtf2`,
//! `cgbtf2`, `zgbtf2`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbtf2` computes `A = P·L·U` of an `m`-by-`n` band matrix with `kl`
//! sub- and `ku` superdiagonals, stored in `ab` (`ldab >= 2·kl + ku + 1`,
//! with `kl` extra rows at the top for fill-in) by partial pivoting.
//!
//! # Arguments
//! - `m`, `n`, `kl`, `ku`: The shape and bandwidths.
//! - `ab`, `ldab`: `[in,out]` the band matrix; on exit the factors.
//! - `ipiv`: `[out]` the pivot indices.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `kl` (3), `ku` (4) and `ldab` (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` if `U(i,i)` is exactly zero.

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

use crate::blas::ger::ger_s;
use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::jsv::Jsv;
use crate::helpers::lu::scal_window;

pub(crate) const fn check(m: i32, n: i32, kl: i32, ku: i32, ldab: i32) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kl < 0 {
        return Err(LapackError::invalid_argument(3, "KL must be non-negative"));
    } else if ku < 0 {
        return Err(LapackError::invalid_argument(4, "KU must be non-negative"));
    } else if ldab < kl + kl + ku + 1 {
        return Err(LapackError::invalid_argument(
            6,
            "LDAB must be at least 2*KL + KU + 1",
        ));
    }
    Ok(())
}

macro_rules! gbtf2_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, kl: i32, ku: i32, ab: &mut FortranArray<$t>, ldab: i32, ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            check(m, n, kl, ku, ldab)?;
            Ok(gbtf2(m, n, kl, ku, ab.get_data_mut(), ldab, ipiv.get_data_mut()))
        }
    };
}

gbtf2_wrapper!(
    /// Real Single Precision implementation of gbtf2
    sgbtf2,
    f32
);
gbtf2_wrapper!(
    /// Real Double Precision implementation of gbtf2
    dgbtf2,
    f64
);
gbtf2_wrapper!(
    /// Complex Single Precision implementation of gbtf2
    cgbtf2,
    Complex<f32>
);
gbtf2_wrapper!(
    /// Complex Double Precision implementation of gbtf2
    zgbtf2,
    Complex<f64>
);

/// `ab` elementwise swaps of `cnt` entries at stride `s`, starting at
/// `p` and `q` (the reference's `xSWAP` on two strided vectors).
pub(crate) fn swap_strided<T: Copy>(ab: &mut [T], cnt: usize, p: usize, q: usize, s: usize) {
    for k in 0..cnt {
        ab.swap(p + k * s, q + k * s);
    }
}

/// `GER` on the band: `A(km x nc) -= x·yᵀ` with `x` contiguous at `xo`,
/// `y` strided by `s` at `yo` and `A` at `ao` with leading dimension `s`.
pub(crate) fn ger_band<T: Scalar + Number>(
    km: usize,
    nc: usize,
    ab: &mut [T],
    xo: usize,
    yo: usize,
    ao: usize,
    s: usize,
) {
    // `x` and `y` lie in the band between the entries `A` updates, so they are copied out first;
    // they are short (at most `kl` and `kl + ku` entries), so that is done on the stack.
    const LIM: usize = 64;
    let alpha = T::one().scale_real(-<T::Real as num_core::One>::one());
    let mut xs = [T::zero(); LIM];
    let mut ys = [T::zero(); LIM];
    let (xv, yv);
    let (xh, yh);
    if km <= LIM && nc <= LIM {
        xs[..km].copy_from_slice(&ab[xo..xo + km]);
        for (k, v) in ys[..nc].iter_mut().enumerate() {
            *v = ab[yo + k * s];
        }
        (xv, yv) = (&xs[..km], &ys[..nc]);
    } else {
        xh = ab[xo..xo + km].to_vec();
        yh = (0..nc).map(|k| ab[yo + k * s]).collect::<Vec<T>>();
        (xv, yv) = (&xh[..], &yh[..]);
    }
    let _ = ger_s(
        false, km as i32, nc as i32, alpha, xv, 0, 1, yv, 0, 1, ab, ao, s as i32,
    );
}

/// The factorization; returns `INFO`.
pub(crate) fn gbtf2<T>(
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &mut [T],
    ldab: i32,
    ipiv: &mut [i32],
) -> i32
where
    T: Scalar + Number + Jsv,
    T::Real: Ops,
{
    let (m, n, kl, ku, ldab) = (
        m as usize,
        n as usize,
        kl as usize,
        ku as usize,
        ldab as usize,
    );
    let kv = ku + kl;
    if m == 0 || n == 0 {
        return 0;
    }
    let zero = T::zero();
    let one = T::one();
    // 1-based AB(i, j)
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ldab;
    let s = ldab - 1;
    for j in ku + 2..=kv.min(n) {
        for i in (kv + 2 - j).max(1)..=kl {
            ab[ix(i, j)] = zero;
        }
    }
    let mut ju = 1usize;
    let mut info = 0;
    for j in 1..=m.min(n) {
        if j + kv <= n {
            for i in 1..=kl {
                ab[ix(i, j + kv)] = zero;
            }
        }
        let km = kl.min(m - j);
        let jp = T::iamax(&ab[ix(kv + 1, j)..=ix(kv + 1, j) + km]);
        ipiv[j - 1] = (jp + j - 1) as i32;
        if ab[ix(kv + jp, j)] != zero {
            ju = ju.max((j + ku + jp - 1).min(n));
            if jp != 1 {
                swap_strided(ab, ju - j + 1, ix(kv + jp, j), ix(kv + 1, j), s);
            }
            if km > 0 {
                let pivot = ab[ix(kv + 1, j)];
                if pivot.modulus() >= <T::Real as Ops>::safe_min() {
                    let alpha = one.fortran_div(pivot);
                    scal_window(km, alpha, ab, ix(kv + 2, j));
                } else {
                    // reciprocal would overflow: divide instead
                    for i in 1..=km {
                        let idx = ix(kv + 1 + i, j);
                        ab[idx] = ab[idx].fortran_div(pivot);
                    }
                }
                if ju > j {
                    ger_band(
                        km,
                        ju - j,
                        ab,
                        ix(kv + 2, j),
                        ix(kv, j + 1),
                        ix(kv + 1, j + 1),
                        s,
                    );
                }
            }
        } else if info == 0 {
            info = j as i32;
        }
    }
    info
}
