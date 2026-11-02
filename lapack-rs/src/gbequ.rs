//! Row and column scalings of a general band matrix (`gbequ`, `gbequb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbequ` computes row and column scale factors that equilibrate an
//! `m`-by-`n` band matrix and reduce its condition number; `gbequb` rounds
//! the factors to powers of the radix so scaling is exact.
//!
//! # Arguments
//! - `m`, `n`, `kl`, `ku`, `ab`, `ldab`: The band matrix.
//! - `r`, `c`: `[out]` the row and column scale factors.
//! - `rowcnd`, `colcnd`, `amax`: `[out]` ratios of the smallest to largest
//!   row/column scale factor and the largest absolute entry.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `kl` (3), `ku` (4) and `ldab` (6).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i <= m` if row `i` is exactly zero,
//! `Ok(m + j)` if column `j` is.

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
use num_core::{Float, ToPrimitive};

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;

macro_rules! gbequ_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $radix:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, kl: i32, ku: i32, ab: &FortranArray<$t>, ldab: i32,
            r: &mut FortranArray<<$t as Scalar>::Real>, c: &mut FortranArray<<$t as Scalar>::Real>,
            rowcnd: &mut <$t as Scalar>::Real, colcnd: &mut <$t as Scalar>::Real, amax: &mut <$t as Scalar>::Real,
        ) -> Result<i32> {
            gbequ(m, n, kl, ku, ab.get_data(), ldab, r.get_data_mut(), c.get_data_mut(), rowcnd, colcnd, amax, $radix)
        }
    };
}

gbequ_wrapper!(
    /// Real Single Precision implementation of gbequ
    sgbequ,
    f32,
    false
);
gbequ_wrapper!(
    /// Real Double Precision implementation of gbequ
    dgbequ,
    f64,
    false
);
gbequ_wrapper!(
    /// Complex Single Precision implementation of gbequ
    cgbequ,
    Complex<f32>,
    false
);
gbequ_wrapper!(
    /// Complex Double Precision implementation of gbequ
    zgbequ,
    Complex<f64>,
    false
);
gbequ_wrapper!(
    /// Real Single Precision implementation of gbequb
    sgbequb,
    f32,
    true
);
gbequ_wrapper!(
    /// Real Double Precision implementation of gbequb
    dgbequb,
    f64,
    true
);
gbequ_wrapper!(
    /// Complex Single Precision implementation of gbequb
    cgbequb,
    Complex<f32>,
    true
);
gbequ_wrapper!(
    /// Complex Double Precision implementation of gbequb
    zgbequb,
    Complex<f64>,
    true
);

fn gbequ<T>(
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &[T],
    ldab: i32,
    r: &mut [T::Real],
    c: &mut [T::Real],
    rowcnd: &mut T::Real,
    colcnd: &mut T::Real,
    amax: &mut T::Real,
    radix_scaling: bool,
) -> Result<i32>
where
    T: Scalar + Number,
    T::Real: Ops,
{
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if kl < 0 {
        return Err(LapackError::invalid_argument(3, "KL must be non-negative"));
    } else if ku < 0 {
        return Err(LapackError::invalid_argument(4, "KU must be non-negative"));
    } else if ldab < kl + ku + 1 {
        return Err(LapackError::invalid_argument(
            6,
            "LDAB must be at least KL + KU + 1",
        ));
    }
    let (zero, one) = (
        <T::Real as num_core::Zero>::zero(),
        <T::Real as num_core::One>::one(),
    );
    if m == 0 || n == 0 {
        *rowcnd = one;
        *colcnd = one;
        *amax = zero;
        return Ok(0);
    }
    let (mu, nu, ld, klu, kuu) = (
        m as usize,
        n as usize,
        ldab as usize,
        kl as usize,
        ku as usize,
    );
    let smlnum = <T::Real as Ops>::safe_min();
    let bignum = one / smlnum;
    let radix = <T::Real as num_core::NumCast>::from(2).unwrap();
    let logrdx = radix.ln();
    let pow = |x: T::Real| -> T::Real { radix.powi((x.ln() / logrdx).to_i32().unwrap()) };
    for ri in r.iter_mut().take(mu) {
        *ri = zero;
    }
    // rows `lo..=hi` of column `j` and where they sit in `ab`
    let span = |j: usize| {
        let (lo, hi) = (1.max(j.saturating_sub(kuu)), mu.min(j + klu));
        (lo, hi, (kuu + lo - j) + (j - 1) * ld)
    };
    for j in 1..=nu {
        let (lo, hi, base) = span(j);
        if lo <= hi {
            for (ri, x) in r[lo - 1..hi].iter_mut().zip(&ab[base..=base + hi - lo]) {
                *ri = ri.max(x.abs1());
            }
        }
    }
    if radix_scaling {
        for ri in r.iter_mut().take(mu) {
            if *ri > zero {
                *ri = pow(*ri);
            }
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = zero;
    for ri in r.iter().take(mu) {
        rcmax = rcmax.max(*ri);
        rcmin = rcmin.min(*ri);
    }
    *amax = rcmax;
    if rcmin == zero {
        for (i, ri) in r.iter().take(mu).enumerate() {
            if *ri == zero {
                return Ok(i as i32 + 1);
            }
        }
    } else {
        for ri in r.iter_mut().take(mu) {
            *ri = one / (*ri).max(smlnum).min(bignum);
        }
        *rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
    }
    for cj in c.iter_mut().take(nu) {
        *cj = zero;
    }
    for j in 1..=nu {
        let (lo, hi, base) = span(j);
        let mut cj = c[j - 1];
        if lo <= hi {
            for (ri, x) in r[lo - 1..hi].iter().zip(&ab[base..=base + hi - lo]) {
                cj = cj.max(x.abs1() * *ri);
            }
        }
        c[j - 1] = cj;
        if radix_scaling && c[j - 1] > zero {
            c[j - 1] = pow(c[j - 1]);
        }
    }
    rcmin = bignum;
    rcmax = zero;
    for cj in c.iter().take(nu) {
        rcmin = rcmin.min(*cj);
        rcmax = rcmax.max(*cj);
    }
    if rcmin == zero {
        for (j, cj) in c.iter().take(nu).enumerate() {
            if *cj == zero {
                return Ok(m + j as i32 + 1);
            }
        }
    } else {
        for cj in c.iter_mut().take(nu) {
            *cj = one / (*cj).max(smlnum).min(bignum);
        }
        *colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
    }
    Ok(0)
}
