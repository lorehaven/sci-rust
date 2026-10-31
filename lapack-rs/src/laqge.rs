//! Equilibrates a general matrix using the scale factors from
//! [`crate::geequ`] (`slaqge`, `dlaqge`, `claqge`, `zlaqge`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqge` scales `A` by `R` (rows) and/or `C` (columns) when the scalings
//! computed by `geequ` indicate it is worthwhile.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix (overwritten when scaled).
//! - `r`, `c`, `rowcnd`, `colcnd`, `amax`: The outputs of `geequ`.
//!
//! # Returns
//! The [`Equed`] form of equilibration applied.

#![allow(clippy::cast_sign_loss, clippy::too_many_arguments)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::helpers::jacobi::Ops;
use crate::options::Equed;

macro_rules! laqge_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, r: &FortranArray<<$t as Scalar>::Real>,
            c: &FortranArray<<$t as Scalar>::Real>, rowcnd: <$t as Scalar>::Real,
            colcnd: <$t as Scalar>::Real, amax: <$t as Scalar>::Real,
        ) -> Equed {
            laqge(m, n, a.get_data_mut(), lda, r.get_data(), c.get_data(), rowcnd, colcnd, amax)
        }
    };
}

laqge_wrapper!(
    /// Real Single Precision implementation of laqge
    slaqge,
    f32
);
laqge_wrapper!(
    /// Real Double Precision implementation of laqge
    dlaqge,
    f64
);
laqge_wrapper!(
    /// Complex Single Precision implementation of laqge
    claqge,
    Complex<f32>
);
laqge_wrapper!(
    /// Complex Double Precision implementation of laqge
    zlaqge,
    Complex<f64>
);

fn laqge<T>(
    m: i32,
    n: i32,
    a: &mut [T],
    lda: i32,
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
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    let one = <T::Real as num_core::One>::one();
    let thresh = <T::Real as num_core::NumCast>::from(0.1).unwrap();
    let small = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() + <T::Real as Ops>::eps());
    let large = one / small;
    if rowcnd >= thresh && amax >= small && amax <= large {
        if colcnd >= thresh {
            Equed::None
        } else {
            for j in 0..nu {
                let cj = c[j];
                for i in 0..mu {
                    a[i + j * ld] = T::from_real(cj) * a[i + j * ld];
                }
            }
            Equed::Column
        }
    } else if colcnd >= thresh {
        for j in 0..nu {
            for i in 0..mu {
                a[i + j * ld] = T::from_real(r[i]) * a[i + j * ld];
            }
        }
        Equed::Row
    } else {
        for j in 0..nu {
            let cj = c[j];
            for i in 0..mu {
                a[i + j * ld] = T::from_real(cj * r[i]) * a[i + j * ld];
            }
        }
        Equed::Both
    }
}
