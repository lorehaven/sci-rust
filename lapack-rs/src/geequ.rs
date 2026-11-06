//! Equilibrates a general matrix: `geequ`, `geequb` (s/d/c/z).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geequ` computes `R` and `C` so that `diag(R)·A·diag(C)` has entries of
//! largest magnitude about one in every row and column; `geequb` restricts the
//! scale factors to exact powers of the floating point radix so that scaling
//! introduces no rounding.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix.
//! - `r`, `c`: `[out]` the row and column scale factors.
//! - `rowcnd`, `colcnd`, `amax`: `[out]` the ratios of the smallest to the
//!   largest row / column scale factor and the largest absolute entry.
//!
//! # Errors
//! Validates `m` (1), `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `1 <= i <= m` if row `i` is exactly zero,
//! `Ok(m + j)` if column `j` is (outputs not set past the failing point, as in
//! the reference).

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{Float, ToPrimitive};

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;

macro_rules! geequ_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $radix:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, a: &FortranArray<$t>, lda: i32, r: &mut FortranArray<<$t as Scalar>::Real>,
            c: &mut FortranArray<<$t as Scalar>::Real>, rowcnd: &mut <$t as Scalar>::Real,
            colcnd: &mut <$t as Scalar>::Real, amax: &mut <$t as Scalar>::Real,
        ) -> Result<i32> {
            geequ(m, n, a.get_data(), lda, r.get_data_mut(), c.get_data_mut(), rowcnd, colcnd, amax, $radix)
        }
    };
}

geequ_wrapper!(
    /// Real Single Precision implementation of geequ
    sgeequ,
    f32,
    false
);
geequ_wrapper!(
    /// Real Double Precision implementation of geequ
    dgeequ,
    f64,
    false
);
geequ_wrapper!(
    /// Complex Single Precision implementation of geequ
    cgeequ,
    Complex<f32>,
    false
);
geequ_wrapper!(
    /// Complex Double Precision implementation of geequ
    zgeequ,
    Complex<f64>,
    false
);
geequ_wrapper!(
    /// Real Single Precision implementation of geequb
    sgeequb,
    f32,
    true
);
geequ_wrapper!(
    /// Real Double Precision implementation of geequb
    dgeequb,
    f64,
    true
);
geequ_wrapper!(
    /// Complex Single Precision implementation of geequb
    cgeequb,
    Complex<f32>,
    true
);
geequ_wrapper!(
    /// Complex Double Precision implementation of geequb
    zgeequb,
    Complex<f64>,
    true
);

fn geequ<T>(
    m: i32,
    n: i32,
    a: &[T],
    lda: i32,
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
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let smlnum = <T::Real as Ops>::safe_min();
    let bignum = one / smlnum;
    let radix = <T::Real as num_core::NumCast>::from(2).unwrap();
    let logrdx = radix.ln();
    let pow = |x: T::Real| -> T::Real { radix.powi((x.ln() / logrdx).to_i32().unwrap()) };
    for ri in r.iter_mut().take(mu) {
        *ri = zero;
    }
    // Column slices, not `a[i + j * ld]`: no index arithmetic or bounds check per element, so the
    // row maxima vectorise (the operations and their order are the same).
    for col in a.chunks(ld).take(nu) {
        for (ri, v) in r[..mu].iter_mut().zip(&col[..mu]) {
            *ri = ri.max(v.abs1());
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
    for (cj, col) in c[..nu].iter_mut().zip(a.chunks(ld)) {
        let mut acc = *cj;
        for (v, ri) in col[..mu].iter().zip(&r[..mu]) {
            acc = acc.max(v.abs1() * *ri);
        }
        *cj = acc;
        if radix_scaling && *cj > zero {
            *cj = pow(*cj);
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
