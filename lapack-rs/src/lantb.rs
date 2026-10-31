//! Norm of a triangular band matrix (`slantb`, `dlantb`, `clantb`,
//! `zlantb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lantb` returns the max-modulus, one, infinity or Frobenius norm of an
//! `n`-by-`n` triangular band matrix with `k` off-diagonals.
//!
//! # Arguments
//! - `norm`, `uplo`, `diag`: Which norm, triangle and diagonal kind.
//! - `n`, `k`, `ab`, `ldab`: The order, bandwidth and band storage.
//! - `work`: `n` real entries, used for the infinity norm.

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

use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::options::{Diag, Norm, Uplo};

macro_rules! lantb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lassq:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, k: i32, ab: &FortranArray<$t>, ldab: i32,
            work: &mut FortranArray<$r>,
        ) -> $r {
            lantb(norm, uplo, diag, n, k, ab, ldab, work.get_data_mut(), $lassq)
        }
    };
}

lantb_wrapper!(
    /// Real Single Precision implementation of lantb
    slantb,
    f32,
    f32,
    slassq
);
lantb_wrapper!(
    /// Real Double Precision implementation of lantb
    dlantb,
    f64,
    f64,
    dlassq
);
lantb_wrapper!(
    /// Complex Single Precision implementation of lantb
    clantb,
    num_core::complex::Complex<f32>,
    f32,
    classq
);
lantb_wrapper!(
    /// Complex Double Precision implementation of lantb
    zlantb,
    num_core::complex::Complex<f64>,
    f64,
    zlassq
);

fn lantb<T>(
    norm: Norm,
    uplo: Uplo,
    diag: Diag,
    n: i32,
    k: i32,
    ab_fa: &FortranArray<T>,
    ldab: i32,
    work: &mut [T::Real],
    lassq: fn(i32, &FortranArray<T>, i32, &mut T::Real, &mut T::Real),
) -> T::Real
where
    T: Scalar + Number,
    T::Real: Float + Number,
{
    type R<T> = <T as Scalar>::Real;
    let (zero, one) = (
        <R<T> as num_core::Zero>::zero(),
        <R<T> as num_core::One>::one(),
    );
    if n <= 0 {
        return zero;
    }
    let ab = ab_fa.get_data();
    let (nu, ku, ld) = (n as usize, k.max(0) as usize, ldab as usize);
    let a = |i: usize, j: usize| ab[(i - 1) + (j - 1) * ld].modulus();
    let upper = uplo == Uplo::Upper;
    let udiag = diag == Diag::Unit;
    // 1-based start row of the stored part of column j
    let ustart = |j: usize| (ku + 2).saturating_sub(j).max(1);
    let upd = |value: &mut R<T>, sum: R<T>| {
        if *value < sum || sum.is_nan() {
            *value = sum;
        }
    };
    match norm {
        Norm::Max => {
            let mut value = if udiag { one } else { zero };
            for j in 1..=nu {
                let (lo, hi) = match (upper, udiag) {
                    (true, true) => (ustart(j), ku),
                    (true, false) => (ustart(j), ku + 1),
                    (false, true) => (2, (nu + 1 - j).min(ku + 1)),
                    (false, false) => (1, (nu + 1 - j).min(ku + 1)),
                };
                for i in lo..=hi {
                    upd(&mut value, a(i, j));
                }
            }
            value
        }
        Norm::One => {
            let mut value = zero;
            for j in 1..=nu {
                let mut sum;
                let (lo, hi);
                if upper {
                    lo = ustart(j);
                    hi = if udiag { ku } else { ku + 1 };
                } else {
                    lo = if udiag { 2 } else { 1 };
                    hi = (nu + 1 - j).min(ku + 1);
                }
                sum = if udiag { one } else { zero };
                for i in lo..=hi {
                    sum = sum + a(i, j);
                }
                upd(&mut value, sum);
            }
            value
        }
        Norm::Inf => {
            let init = if udiag { one } else { zero };
            for w in work.iter_mut().take(nu) {
                *w = init;
            }
            for j in 1..=nu {
                if upper {
                    let top = if udiag { j - 1 } else { j };
                    for i in 1.max(j.saturating_sub(ku))..=top {
                        let row = (ku + 1 + i) - j;
                        work[i - 1] = work[i - 1] + a(row, j);
                    }
                } else {
                    let start = if udiag { j + 1 } else { j };
                    for i in start..=nu.min(j + ku) {
                        let row = 1 + i - j;
                        work[i - 1] = work[i - 1] + a(row, j);
                    }
                }
            }
            let mut value = zero;
            for i in 0..nu {
                upd(&mut value, work[i]);
            }
            value
        }
        Norm::Frobenius => {
            let col = |off_row: usize, j: usize, len: usize| {
                let v: Vec<T> = (0..len)
                    .map(|t| ab[(off_row - 1) + t + (j - 1) * ld])
                    .collect();
                if v.is_empty() {
                    FortranArray::new(&[T::zero()], &[1])
                } else {
                    FortranArray::new(&v, &[len])
                }
            };
            let (mut scale, mut sum);
            if upper {
                if udiag {
                    scale = one;
                    sum = <R<T> as num_core::NumCast>::from(nu).unwrap();
                    if ku > 0 {
                        for j in 2..=nu {
                            let len = (j - 1).min(ku);
                            lassq(len as i32, &col(ustart(j), j, len), 1, &mut scale, &mut sum);
                        }
                    }
                } else {
                    scale = zero;
                    sum = one;
                    for j in 1..=nu {
                        let len = j.min(ku + 1);
                        lassq(len as i32, &col(ustart(j), j, len), 1, &mut scale, &mut sum);
                    }
                }
            } else if udiag {
                scale = one;
                sum = <R<T> as num_core::NumCast>::from(nu).unwrap();
                if ku > 0 {
                    for j in 1..nu {
                        let len = (nu - j).min(ku);
                        lassq(len as i32, &col(2, j, len), 1, &mut scale, &mut sum);
                    }
                }
            } else {
                scale = zero;
                sum = one;
                for j in 1..=nu {
                    let len = (nu - j + 1).min(ku + 1);
                    lassq(len as i32, &col(1, j, len), 1, &mut scale, &mut sum);
                }
            }
            scale * sum.sqrt()
        }
    }
}
