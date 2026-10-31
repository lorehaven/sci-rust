//! Applies `poequ` scalings to a symmetric or Hermitian matrix: `laqsy`, `laqhe`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Scales the chosen triangle of `A` to `diag(S)·A·diag(S)` if `scond` is
//! small or `amax` is out of range.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: Which triangle, the order, the matrix.
//! - `s`, `scond`, `amax`: The outputs of `poequ`.
//!
//! # Returns
//! `true` if equilibration was applied (`EQUED = 'Y'`).

#![allow(clippy::cast_sign_loss, clippy::too_many_arguments)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::helpers::jacobi::Ops;
use crate::options::Uplo;

macro_rules! laqsy_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, s: &FortranArray<<$t as Scalar>::Real>,
            scond: <$t as Scalar>::Real, amax: <$t as Scalar>::Real,
        ) -> bool {
            laqsy(uplo, n, a.get_data_mut(), lda, s.get_data(), scond, amax, $herm)
        }
    };
}

laqsy_wrapper!(
    /// Real Single Precision implementation of laqsy
    slaqsy,
    f32,
    false
);
laqsy_wrapper!(
    /// Real Double Precision implementation of laqsy
    dlaqsy,
    f64,
    false
);
laqsy_wrapper!(
    /// Complex Single Precision implementation of laqsy
    claqsy,
    Complex<f32>,
    false
);
laqsy_wrapper!(
    /// Complex Double Precision implementation of laqsy
    zlaqsy,
    Complex<f64>,
    false
);
laqsy_wrapper!(
    /// Complex Single Precision implementation of laqhe
    claqhe,
    Complex<f32>,
    true
);
laqsy_wrapper!(
    /// Complex Double Precision implementation of laqhe
    zlaqhe,
    Complex<f64>,
    true
);

fn laqsy<T>(
    uplo: Uplo,
    n: i32,
    a: &mut [T],
    lda: i32,
    s: &[T::Real],
    scond: T::Real,
    amax: T::Real,
    herm: bool,
) -> bool
where
    T: Scalar + Number,
    T::Real: Ops,
{
    if n <= 0 {
        return false;
    }
    let (nu, ld) = (n as usize, lda as usize);
    let one = <T::Real as num_core::One>::one();
    let thresh = <T::Real as num_core::NumCast>::from(0.1).unwrap();
    let small = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() + <T::Real as Ops>::eps());
    let large = one / small;
    if scond >= thresh && amax >= small && amax <= large {
        return false;
    }
    for j in 0..nu {
        let cj = s[j];
        if uplo == Uplo::Upper {
            let end = if herm { j } else { j + 1 };
            for i in 0..end {
                a[i + j * ld] = T::from_real(cj * s[i]) * a[i + j * ld];
            }
            if herm {
                a[j + j * ld] = T::from_real(cj * cj * a[j + j * ld].real_part());
            }
        } else {
            if herm {
                a[j + j * ld] = T::from_real(cj * cj * a[j + j * ld].real_part());
            }
            let start = if herm { j + 1 } else { j };
            for i in start..nu {
                a[i + j * ld] = T::from_real(cj * s[i]) * a[i + j * ld];
            }
        }
    }
    true
}
