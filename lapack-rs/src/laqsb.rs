//! Equilibrates a symmetric (Hermitian) band matrix (`laqsb`, `laqhb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laqsb` replaces `A` by `diag(S)·A·diag(S)` if the scalings from
//! [`crate::pbequ`] indicate it is worthwhile; `laqhb` is the Hermitian form.
//!
//! # Arguments
//! - `uplo`, `n`, `kd`, `ab`, `ldab`, `s`, `scond`, `amax`: The band matrix
//!   (scaled in place) and the factors.
//!
//! # Returns
//! `true` if the matrix was scaled (`EQUED = 'Y'`).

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
use crate::options::Uplo;

macro_rules! laqsb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32, s: &FortranArray<$r>, scond: $r,
            amax: $r,
        ) -> bool {
            laqsb::<$t>($herm, uplo, n, kd, ab.get_data_mut(), ldab, s.get_data(), scond, amax)
        }
    };
}

laqsb_wrapper!(
    /// Real Single Precision implementation of laqsb
    slaqsb,
    f32,
    f32,
    false
);
laqsb_wrapper!(
    /// Real Double Precision implementation of laqsb
    dlaqsb,
    f64,
    f64,
    false
);
laqsb_wrapper!(
    /// Complex Single Precision implementation of laqsb (symmetric)
    claqsb,
    Complex<f32>,
    f32,
    false
);
laqsb_wrapper!(
    /// Complex Double Precision implementation of laqsb (symmetric)
    zlaqsb,
    Complex<f64>,
    f64,
    false
);
laqsb_wrapper!(
    /// Complex Single Precision implementation of laqsb (Hermitian)
    claqhb,
    Complex<f32>,
    f32,
    true
);
laqsb_wrapper!(
    /// Complex Double Precision implementation of laqsb (Hermitian)
    zlaqhb,
    Complex<f64>,
    f64,
    true
);

fn laqsb<T>(
    herm: bool,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut [T],
    ldab: i32,
    s: &[T::Real],
    scond: T::Real,
    amax: T::Real,
) -> bool
where
    T: Scalar + Number,
    T::Real: Ops,
{
    if n <= 0 {
        return false;
    }
    let (nu, kdu, ld) = (n as usize, kd as usize, ldab as usize);
    let one = <T::Real as num_core::One>::one();
    let thresh = <T::Real as num_core::NumCast>::from(0.1).unwrap();
    let small = <T::Real as Ops>::safe_min() / (<T::Real as Ops>::eps() + <T::Real as Ops>::eps());
    let large = one / small;
    if scond >= thresh && amax >= small && amax <= large {
        return false;
    }
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    if uplo == Uplo::Upper {
        for j in 1..=nu {
            let cj = s[j - 1];
            let top = if herm { j - 1 } else { j };
            for i in 1.max(j.saturating_sub(kdu))..=top {
                let k = ix(kdu + 1 + i - j, j);
                ab[k] = T::from_real(cj * s[i - 1]) * ab[k];
            }
            if herm {
                let k = ix(kdu + 1, j);
                ab[k] = T::from_real(cj * cj * ab[k].real_part());
            }
        }
    } else {
        for j in 1..=nu {
            let cj = s[j - 1];
            let start = if herm {
                let k = ix(1, j);
                ab[k] = T::from_real(cj * cj * ab[k].real_part());
                j + 1
            } else {
                j
            };
            for i in start..=nu.min(j + kdu) {
                let k = ix(1 + i - j, j);
                ab[k] = T::from_real(cj * s[i - 1]) * ab[k];
            }
        }
    }
    true
}
