//! Equilibrates a symmetric (Hermitian) matrix to powers of the radix: `syequb`, `heequb`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes row and column scale factors `s`, restricted to exact powers of
//! the floating point radix, so that `diag(s)·A·diag(s)` has a row and column
//! norm of about one, by the iterative algorithm of Livne and Golub.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix (one triangle is referenced).
//! - `s`: `[out]` the scale factors.
//! - `scond`, `amax`: `[out]` the ratio of the smallest to the largest scale
//!   factor and the largest absolute entry.
//! - `work`: `3n` entries.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok(0)`, or `Ok(-1)` when the iteration meets a non-positive discriminant.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::lassq::lassq_slice;
use crate::options::Uplo;

/// Fortran `MAX(a, b)`.
fn mx<R: RealScalar>(a: R, b: R) -> R {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
fn mn<R: RealScalar>(a: R, b: R) -> R {
    if b < a { b } else { a }
}

macro_rules! syequb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &FortranArray<$t>, lda: i32, s: &mut FortranArray<$r>,
            scond: &mut $r, amax: &mut $r, work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            Ok(syequb::<$t, $r>(
                uplo, n as usize, a.get_data(), lda as usize, s.get_data_mut(), scond, amax,
                work.get_data_mut(),
            ))
        }
    };
}

syequb_wrapper!(
    /// Real Single Precision implementation of `syequb`
    ssyequb,
    f32,
    f32
);
syequb_wrapper!(
    /// Real Double Precision implementation of `syequb`
    dsyequb,
    f64,
    f64
);
syequb_wrapper!(
    /// Complex Single Precision implementation of `syequb`
    csyequb,
    Complex<f32>,
    f32
);
syequb_wrapper!(
    /// Complex Double Precision implementation of `syequb`
    zsyequb,
    Complex<f64>,
    f64
);
syequb_wrapper!(
    /// Complex Single Precision implementation of `heequb`
    cheequb,
    Complex<f32>,
    f32
);
syequb_wrapper!(
    /// Complex Double Precision implementation of `heequb`
    zheequb,
    Complex<f64>,
    f64
);

fn syequb<T: Scalar<Real = R> + Number, R: RealScalar + Number + Ops>(
    uplo: Uplo,
    n: usize,
    a: &[T],
    lda: usize,
    s: &mut [R],
    scond: &mut R,
    amax: &mut R,
    work: &mut [R],
) -> i32 {
    const MAX_ITER: usize = 100;
    let (zero, one) = (R::zero(), R::one());
    let up = uplo == Uplo::Upper;
    *amax = zero;
    if n == 0 {
        *scond = one;
        return 0;
    }
    let nr = R::from(n).expect("n");
    let two = R::from(2).expect("2");
    let ab = |i: usize, j: usize| a[(i - 1) + (j - 1) * lda].abs1();
    let sv = |s: &[R], i: usize| s[i - 1];
    for v in &mut s[..n] {
        *v = zero;
    }
    if up {
        for j in 1..=n {
            for i in 1..j {
                s[i - 1] = mx(s[i - 1], ab(i, j));
                s[j - 1] = mx(s[j - 1], ab(i, j));
                *amax = mx(*amax, ab(i, j));
            }
            s[j - 1] = mx(s[j - 1], ab(j, j));
            *amax = mx(*amax, ab(j, j));
        }
    } else {
        for j in 1..=n {
            s[j - 1] = mx(s[j - 1], ab(j, j));
            *amax = mx(*amax, ab(j, j));
            for i in j + 1..=n {
                s[i - 1] = mx(s[i - 1], ab(i, j));
                s[j - 1] = mx(s[j - 1], ab(i, j));
                *amax = mx(*amax, ab(i, j));
            }
        }
    }
    for v in &mut s[..n] {
        *v = one / *v;
    }
    let tol = one / (two * nr).sqrt();
    let mut avg = zero;
    let mut converged = false;
    for _iter in 1..=MAX_ITER {
        for v in &mut work[..n] {
            *v = zero;
        }
        if up {
            for j in 1..=n {
                for i in 1..j {
                    work[i - 1] = work[i - 1] + ab(i, j) * sv(s, j);
                    work[j - 1] = work[j - 1] + ab(i, j) * sv(s, i);
                }
                work[j - 1] = work[j - 1] + ab(j, j) * sv(s, j);
            }
        } else {
            for j in 1..=n {
                work[j - 1] = work[j - 1] + ab(j, j) * sv(s, j);
                for i in j + 1..=n {
                    work[i - 1] = work[i - 1] + ab(i, j) * sv(s, j);
                    work[j - 1] = work[j - 1] + ab(i, j) * sv(s, i);
                }
            }
        }
        avg = zero;
        for i in 1..=n {
            avg = avg + s[i - 1] * work[i - 1];
        }
        avg = avg / nr;
        for i in n + 1..=2 * n {
            work[i - 1] = s[i - n - 1] * work[i - n - 1] - avg;
        }
        let (mut scale, mut sumsq) = (zero, zero);
        lassq_slice(&work[n..2 * n], &mut scale, &mut sumsq);
        let std = scale * (sumsq / nr).sqrt();
        if std < tol * avg {
            converged = true;
            break;
        }
        for i in 1..=n {
            let mut t = ab(i, i);
            let mut si = s[i - 1];
            let c2 = R::from(n - 1).expect("n") * t;
            let c1 = R::from(n as i64 - 2).expect("n") * (work[i - 1] - t * si);
            let c0 = -(t * si) * si + two * work[i - 1] * si - nr * avg;
            let mut d = c1 * c1 - R::from(4).expect("4") * c0 * c2;
            if d <= zero {
                return -1;
            }
            si = -two * c0 / (c1 + d.sqrt());
            d = si - s[i - 1];
            let mut u = zero;
            if up {
                for j in 1..=i {
                    t = ab(j, i);
                    u = u + s[j - 1] * t;
                    work[j - 1] = work[j - 1] + d * t;
                }
                for j in i + 1..=n {
                    t = ab(i, j);
                    u = u + s[j - 1] * t;
                    work[j - 1] = work[j - 1] + d * t;
                }
            } else {
                for j in 1..=i {
                    t = ab(i, j);
                    u = u + s[j - 1] * t;
                    work[j - 1] = work[j - 1] + d * t;
                }
                for j in i + 1..=n {
                    t = ab(j, i);
                    u = u + s[j - 1] * t;
                    work[j - 1] = work[j - 1] + d * t;
                }
            }
            avg = avg + (u + work[i - 1]) * d / nr;
            s[i - 1] = si;
        }
    }
    let _ = converged;
    let smlnum = R::safe_min();
    let bignum = one / smlnum;
    let mut smin = bignum;
    let mut smax = zero;
    let t = one / avg.sqrt();
    let base = R::from(2).expect("2");
    let u = one / base.ln();
    for v in &mut s[..n] {
        let e = (u * (*v * t).ln()).to_i32().unwrap_or(0);
        *v = base.powi(e);
        smin = mn(smin, *v);
        smax = mx(smax, *v);
    }
    *scond = mx(smin, smlnum) / mn(smax, bignum);
    0
}
