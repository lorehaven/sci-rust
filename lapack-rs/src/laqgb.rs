//! Equilibrates a general band matrix using the scale factors from
//! `gbequ` (`slaqgb`, `dlaqgb`, `claqgb`, `zlaqgb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqgb` scales the band matrix by `R` (rows) and/or `C` (columns) when
//! the scalings computed by [`crate::gbequ`] indicate it is worthwhile.
//!
//! # Arguments
//! - `m`, `n`, `kl`, `ku`, `ab`, `ldab`: The band matrix (overwritten when
//!   scaled).
//! - `r`, `c`, `rowcnd`, `colcnd`, `amax`: The scale factors and their
//!   summary values from `gbequ`.
//!
//! # Returns
//! The [`Equed`] form of equilibration applied.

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

use crate::helpers::jacobi::Ops;
use crate::options::Equed;

macro_rules! laqgb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            m: i32, n: i32, kl: i32, ku: i32, ab: &mut FortranArray<$t>, ldab: i32,
            r: &FortranArray<<$t as Scalar>::Real>, c: &FortranArray<<$t as Scalar>::Real>,
            rowcnd: <$t as Scalar>::Real, colcnd: <$t as Scalar>::Real, amax: <$t as Scalar>::Real,
        ) -> Equed {
            laqgb(m, n, kl, ku, ab.get_data_mut(), ldab, r.get_data(), c.get_data(), rowcnd, colcnd, amax)
        }
    };
}

laqgb_wrapper!(
    /// Real Single Precision implementation of laqgb
    slaqgb,
    f32
);
laqgb_wrapper!(
    /// Real Double Precision implementation of laqgb
    dlaqgb,
    f64
);
laqgb_wrapper!(
    /// Complex Single Precision implementation of laqgb
    claqgb,
    Complex<f32>
);
laqgb_wrapper!(
    /// Complex Double Precision implementation of laqgb
    zlaqgb,
    Complex<f64>
);

fn laqgb<T>(
    m: i32,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &mut [T],
    ldab: i32,
    r: &[T::Real],
    c: &[T::Real],
    rowcnd: T::Real,
    colcnd: T::Real,
    amax: T::Real,
) -> Equed
where
    T: Scalar + Number,
    T::Real: Ops,
{
    if m <= 0 || n <= 0 {
        return Equed::None;
    }
    let (mu, nu, ld, klu, kuu) = (
        m as usize,
        n as usize,
        ldab as usize,
        kl as usize,
        ku as usize,
    );
    let one = <T::Real as num_core::One>::one();
    let thresh = <T::Real as num_core::NumCast>::from(0.1).unwrap();
    let small = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() + <T::Real as Ops>::eps());
    let large = one / small;
    let idx = |i: usize, j: usize| (kuu + i - j) + (j - 1) * ld;
    let lo = |j: usize| 1.max(j.saturating_sub(kuu));
    let hi = |j: usize| mu.min(j + klu);
    if rowcnd >= thresh && amax >= small && amax <= large {
        if colcnd >= thresh {
            Equed::None
        } else {
            for j in 1..=nu {
                let cj = c[j - 1];
                for i in lo(j)..=hi(j) {
                    ab[idx(i, j)] = T::from_real(cj) * ab[idx(i, j)];
                }
            }
            Equed::Column
        }
    } else if colcnd >= thresh {
        for j in 1..=nu {
            for i in lo(j)..=hi(j) {
                ab[idx(i, j)] = T::from_real(r[i - 1]) * ab[idx(i, j)];
            }
        }
        Equed::Row
    } else {
        for j in 1..=nu {
            let cj = c[j - 1];
            for i in lo(j)..=hi(j) {
                ab[idx(i, j)] = T::from_real(cj * r[i - 1]) * ab[idx(i, j)];
            }
        }
        Equed::Both
    }
}
