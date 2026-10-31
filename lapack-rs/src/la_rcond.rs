//! Condition numbers for extra-precise refinement: `la_gercond` and its relatives.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Each function estimates the infinity-norm condition number of
//! `op(A) * diag(c)` (`_c`: the scaling `c` is real, `cmode` chooses how it is
//! applied for the real routines; `_x`: the scaling `x` is a complex vector)
//! from the factorization of `A`, using the Higham estimator.
//!
//! # Arguments
//! - `trans`/`uplo`, `n`, `a`, `lda`, `af`, `ldaf`, `ipiv`: The matrix and its
//!   factorization (band routines also `kl`, `ku`, `ab`, `ldab`, `afb`, `ldafb`).
//! - `cmode`/`capply`, `c` or `x`: The scaling.
//! - `work`, `iwork`/`rwork`: Workspace.
//!
//! # Errors
//! The dimension arguments (`info` of the reference, as an error).
//!
//! # Returns
//! `Ok(cond)`; zero when the estimate is not available.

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
use num_core::{One, Zero};

use crate::error::{LapackError, Result};
use crate::gbtrs::{cgbtrs, dgbtrs, sgbtrs, zgbtrs};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{Trans, Uplo};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};
use crate::sytrs::{chetrs, csytrs, dsytrs, ssytrs, zhetrs, zsytrs};

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// `len` entries of `x` from the 1-based `start` as a dense array.
fn fwin<X: Number>(x: &Fa<X>, start: i32, len: i32) -> Fa<X> {
    let (s, l) = ((start - 1) as usize, len.max(0) as usize);
    if l == 0 {
        return FortranArray::new(&[X::zero()], &[1]);
    }
    FortranArray::new(&x.get_data()[s..s + l], &[l])
}

/// Writes `v` back to `x` from the 1-based `start`.
fn fput<X: Number>(x: &mut Fa<X>, start: i32, len: i32, v: &Fa<X>) {
    let (s, l) = ((start - 1) as usize, len.max(0) as usize);
    x.get_data_mut()[s..s + l].copy_from_slice(&v.get_data()[..l]);
}

/// Real Single Precision implementation of `sla_gercond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sla_gercond(
    trans: Trans,
    n: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut sla_gercond: f32 = zero;
    sla_gercond = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(sla_gercond);
        }
    }
    if (n == 0) {
        sla_gercond = one;
        {
            return Ok(sla_gercond);
        }
    }
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            slacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        sgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        sgetrs(Trans::Transpose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        sgetrs(Trans::Transpose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        sgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        sla_gercond = (one / ainvnm);
    }
    {
        return Ok(sla_gercond);
    }

    Ok(sla_gercond)
}

/// Real Single Precision implementation of `sla_gbrcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sla_gbrcond(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<f32>,
    ldab: i32,
    afb: &Fa<f32>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut sla_gbrcond: f32 = zero;
    sla_gbrcond = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(sla_gbrcond);
        }
    }
    if (n == 0) {
        sla_gbrcond = one;
        {
            return Ok(sla_gbrcond);
        }
    }
    kd = (ku + 1);
    ke = (kl + 1);
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            slacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        sgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        sgbtrs(Trans::Transpose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        sgbtrs(Trans::Transpose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        sgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        sla_gbrcond = (one / ainvnm);
    }
    {
        return Ok(sla_gbrcond);
    }

    Ok(sla_gbrcond)
}

/// Real Single Precision implementation of `sla_porcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sla_porcond(
    uplo: Uplo,
    n: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    cmode: i32,
    c: &Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut up: bool = false;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut sla_porcond: f32 = zero;
    sla_porcond = zero;
    info = 0;
    if (n < 0) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(sla_porcond);
        }
    }
    if (n == 0) {
        sla_porcond = one;
        {
            return Ok(sla_porcond);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            slacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if up {
                    {
                        spotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        spotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        spotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        spotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        sla_porcond = (one / ainvnm);
    }
    {
        return Ok(sla_porcond);
    }

    Ok(sla_porcond)
}

/// Real Single Precision implementation of `sla_syrcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn sla_syrcond(
    uplo: Uplo,
    n: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut tmp: f32 = zero;
    let mut up: bool = false;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut sla_syrcond: f32 = zero;
    sla_syrcond = zero;
    info = 0;
    if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(sla_syrcond);
        }
    }
    if (n == 0) {
        sla_syrcond = one;
        {
            return Ok(sla_syrcond);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    smlnum = slamch(MachineParam::SafeMin);
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            slacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if up {
                    {
                        ssytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        ssytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        ssytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        ssytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        sla_syrcond = (one / ainvnm);
    }
    {
        return Ok(sla_syrcond);
    }

    Ok(sla_syrcond)
}

/// Real Double Precision implementation of `dla_gercond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dla_gercond(
    trans: Trans,
    n: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut dla_gercond: f64 = zero;
    dla_gercond = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(dla_gercond);
        }
    }
    if (n == 0) {
        dla_gercond = one;
        {
            return Ok(dla_gercond);
        }
    }
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            dlacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        dgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dgetrs(Trans::Transpose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        dgetrs(Trans::Transpose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        dla_gercond = (one / ainvnm);
    }
    {
        return Ok(dla_gercond);
    }

    Ok(dla_gercond)
}

/// Real Double Precision implementation of `dla_gbrcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dla_gbrcond(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<f64>,
    ldab: i32,
    afb: &Fa<f64>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut dla_gbrcond: f64 = zero;
    dla_gbrcond = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(dla_gbrcond);
        }
    }
    if (n == 0) {
        dla_gbrcond = one;
        {
            return Ok(dla_gbrcond);
        }
    }
    kd = (ku + 1);
    ke = (kl + 1);
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            dlacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        dgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dgbtrs(Trans::Transpose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        dgbtrs(Trans::Transpose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        dla_gbrcond = (one / ainvnm);
    }
    {
        return Ok(dla_gbrcond);
    }

    Ok(dla_gbrcond)
}

/// Real Double Precision implementation of `dla_porcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dla_porcond(
    uplo: Uplo,
    n: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    cmode: i32,
    c: &Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut up: bool = false;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut dla_porcond: f64 = zero;
    dla_porcond = zero;
    info = 0;
    if (n < 0) {
        info = -(2);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(dla_porcond);
        }
    }
    if (n == 0) {
        dla_porcond = one;
        {
            return Ok(dla_porcond);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            dlacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if up {
                    {
                        dpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        dpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        dla_porcond = (one / ainvnm);
    }
    {
        return Ok(dla_porcond);
    }

    Ok(dla_porcond)
}

/// Real Double Precision implementation of `dla_syrcond`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn dla_syrcond(
    uplo: Uplo,
    n: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    cmode: i32,
    c: &Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut tmp: f64 = zero;
    let mut up: bool = false;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut dla_syrcond: f64 = zero;
    dla_syrcond = zero;
    info = 0;
    if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(dla_syrcond);
        }
    }
    if (n == 0) {
        dla_syrcond = one;
        {
            return Ok(dla_syrcond);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] * c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] * c[j]).abs());
                            j += st_;
                        }
                    }
                } else if (cmode == 0) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs());
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)] / c[j]).abs());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)] / c[j]).abs());
                            j += st_;
                        }
                    }
                }
                work[((2 * n) + i)] = tmp;
                i += st_;
            }
        }
    }
    smlnum = dlamch(MachineParam::SafeMin);
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            dlacn2(
                n_,
                &mut v_,
                &mut x_,
                iwork,
                &mut ainvnm,
                &mut kase,
                &mut isave,
            );
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
                if up {
                    {
                        dsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
            } else {
                if (cmode == 1) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] / c[i]);
                            i += st_;
                        }
                    }
                } else if (cmode == -(1)) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * c[i]);
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        dsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        dsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * work[((2 * n) + i)]);
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        dla_syrcond = (one / ainvnm);
    }
    {
        return Ok(dla_syrcond);
    }

    Ok(dla_syrcond)
}

/// Complex Single Precision implementation of `cla_gercond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_gercond_c(
    trans: Trans,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f32>,
    capply: bool,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_gercond_c: f32 = zero;
    cla_gercond_c = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_gercond_c);
        }
    }
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_gercond_c = one;
        {
            return Ok(cla_gercond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_gercond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        cgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_gercond_c = (one / ainvnm);
    }
    {
        return Ok(cla_gercond_c);
    }

    Ok(cla_gercond_c)
}

/// Complex Single Precision implementation of `cla_gercond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_gercond_x(
    trans: Trans,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_gercond_x: f32 = zero;
    cla_gercond_x = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_gercond_x);
        }
    }
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_gercond_x = one;
        {
            return Ok(cla_gercond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_gercond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_gercond_x = (one / ainvnm);
    }
    {
        return Ok(cla_gercond_x);
    }

    Ok(cla_gercond_x)
}

/// Complex Single Precision implementation of `cla_gbrcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_gbrcond_c(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<Complex<f32>>,
    ldab: i32,
    afb: &Fa<Complex<f32>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f32>,
    capply: bool,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_gbrcond_c: f32 = zero;
    cla_gbrcond_c = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_gbrcond_c);
        }
    }
    anorm = zero;
    kd = (ku + 1);
    ke = (kl + 1);
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((ab[(((kd + i) - j), j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((ab[(((ke - i) + j), i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_gbrcond_c = one;
        {
            return Ok(cla_gbrcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_gbrcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        cgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                } else {
                    {
                        cgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_gbrcond_c = (one / ainvnm);
    }
    {
        return Ok(cla_gbrcond_c);
    }

    Ok(cla_gbrcond_c)
}

/// Complex Single Precision implementation of `cla_gbrcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_gbrcond_x(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<Complex<f32>>,
    ldab: i32,
    afb: &Fa<Complex<f32>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_gbrcond_x: f32 = zero;
    cla_gbrcond_x = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_gbrcond_x);
        }
    }
    kd = (ku + 1);
    ke = (kl + 1);
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (imax((i - kl), 1), imin((i + ku), n), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (ab[(((kd + i) - j), j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (imax((i - kl), 1), imin((i + ku), n), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (ab[(((ke - i) + j), i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_gbrcond_x = one;
        {
            return Ok(cla_gbrcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_gbrcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        cgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                } else {
                    {
                        cgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_gbrcond_x = (one / ainvnm);
    }
    {
        return Ok(cla_gbrcond_x);
    }

    Ok(cla_gbrcond_x)
}

/// Complex Single Precision implementation of `cla_porcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_porcond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    c: &Fa<f32>,
    capply: bool,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_porcond_c: f32 = zero;
    cla_porcond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_porcond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_porcond_c = one;
        {
            return Ok(cla_porcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_porcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        cpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        cpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_porcond_c = (one / ainvnm);
    }
    {
        return Ok(cla_porcond_c);
    }

    Ok(cla_porcond_c)
}

/// Complex Single Precision implementation of `cla_porcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_porcond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    x: &Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_porcond_x: f32 = zero;
    cla_porcond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_porcond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_porcond_x = one;
        {
            return Ok(cla_porcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_porcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        cpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        cpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        cpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_porcond_x = (one / ainvnm);
    }
    {
        return Ok(cla_porcond_x);
    }

    Ok(cla_porcond_x)
}

/// Complex Single Precision implementation of `cla_syrcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_syrcond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f32>,
    capply: bool,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_syrcond_c: f32 = zero;
    cla_syrcond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_syrcond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_syrcond_c = one;
        {
            return Ok(cla_syrcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_syrcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        csytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        csytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        csytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        csytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_syrcond_c = (one / ainvnm);
    }
    {
        return Ok(cla_syrcond_c);
    }

    Ok(cla_syrcond_c)
}

/// Complex Single Precision implementation of `cla_syrcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_syrcond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_syrcond_x: f32 = zero;
    cla_syrcond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_syrcond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_syrcond_x = one;
        {
            return Ok(cla_syrcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_syrcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        csytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        csytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        csytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        csytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_syrcond_x = (one / ainvnm);
    }
    {
        return Ok(cla_syrcond_x);
    }

    Ok(cla_syrcond_x)
}

/// Complex Single Precision implementation of `cla_hercond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_hercond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f32>,
    capply: bool,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_hercond_c: f32 = zero;
    cla_hercond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_hercond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_hercond_c = one;
        {
            return Ok(cla_hercond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_hercond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        chetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        chetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        chetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        chetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_hercond_c = (one / ainvnm);
    }
    {
        return Ok(cla_hercond_c);
    }

    Ok(cla_hercond_c)
}

/// Complex Single Precision implementation of `cla_hercond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn cla_hercond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f32 = zero;
    let mut anorm: f32 = zero;
    let mut tmp: f32 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut cla_hercond_x: f32 = zero;
    cla_hercond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(cla_hercond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        cla_hercond_x = one;
        {
            return Ok(cla_hercond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(cla_hercond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            clacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        chetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        chetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        chetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        chetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        cla_hercond_x = (one / ainvnm);
    }
    {
        return Ok(cla_hercond_x);
    }

    Ok(cla_hercond_x)
}

/// Complex Double Precision implementation of `zla_gercond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_gercond_c(
    trans: Trans,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f64>,
    capply: bool,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_gercond_c: f64 = zero;
    zla_gercond_c = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_gercond_c);
        }
    }
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_gercond_c = one;
        {
            return Ok(zla_gercond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_gercond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        zgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_gercond_c = (one / ainvnm);
    }
    {
        return Ok(zla_gercond_c);
    }

    Ok(zla_gercond_c)
}

/// Complex Double Precision implementation of `zla_gercond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_gercond_x(
    trans: Trans,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_gercond_x: f64 = zero;
    zla_gercond_x = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_gercond_x);
        }
    }
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_gercond_x = one;
        {
            return Ok(zla_gercond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_gercond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgetrs(Trans::ConjugateTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgetrs(Trans::NoTranspose, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_gercond_x = (one / ainvnm);
    }
    {
        return Ok(zla_gercond_x);
    }

    Ok(zla_gercond_x)
}

/// Complex Double Precision implementation of `zla_gbrcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_gbrcond_c(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<Complex<f64>>,
    ldab: i32,
    afb: &Fa<Complex<f64>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f64>,
    capply: bool,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_gbrcond_c: f64 = zero;
    zla_gbrcond_c = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_gbrcond_c);
        }
    }
    anorm = zero;
    kd = (ku + 1);
    ke = (kl + 1);
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((ab[(((kd + i) - j), j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((kd + i) - j), j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((ab[(((ke - i) + j), i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) =
                            (imax((i - kl), 1), imin((i + ku), n), 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (ab[(((ke - i) + j), i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_gbrcond_c = one;
        {
            return Ok(zla_gbrcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_gbrcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if notrans {
                    {
                        zgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                } else {
                    {
                        zgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_gbrcond_c = (one / ainvnm);
    }
    {
        return Ok(zla_gbrcond_c);
    }

    Ok(zla_gbrcond_c)
}

/// Complex Double Precision implementation of `zla_gbrcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_gbrcond_x(
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    ab: &Fa<Complex<f64>>,
    ldab: i32,
    afb: &Fa<Complex<f64>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut kd: i32 = 0;
    let mut ke: i32 = 0;
    let mut info: i32 = 0;
    let mut notrans: bool = false;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_gbrcond_x: f64 = zero;
    zla_gbrcond_x = zero;
    info = 0;
    notrans = (trans == Trans::NoTranspose);
    if ((!(notrans) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if ((kl < 0) || (kl > (n - 1))) {
        info = -(3);
    } else if ((ku < 0) || (ku > (n - 1))) {
        info = -(4);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(6);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(8);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_gbrcond_x);
        }
    }
    kd = (ku + 1);
    ke = (kl + 1);
    anorm = zero;
    if notrans {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (imax((i - kl), 1), imin((i + ku), n), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (ab[(((kd + i) - j), j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) =
                        (imax((i - kl), 1), imin((i + ku), n), 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (ab[(((ke - i) + j), i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_gbrcond_x = one;
        {
            return Ok(zla_gbrcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_gbrcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if notrans {
                    {
                        zgbtrs(
                            Trans::ConjugateTranspose,
                            n,
                            kl,
                            ku,
                            1,
                            afb,
                            ldafb,
                            ipiv,
                            work,
                            n,
                        )?;
                        info = 0;
                    }
                } else {
                    {
                        zgbtrs(Trans::NoTranspose, n, kl, ku, 1, afb, ldafb, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_gbrcond_x = (one / ainvnm);
    }
    {
        return Ok(zla_gbrcond_x);
    }

    Ok(zla_gbrcond_x)
}

/// Complex Double Precision implementation of `zla_porcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_porcond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    c: &Fa<f64>,
    capply: bool,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_porcond_c: f64 = zero;
    zla_porcond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_porcond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_porcond_c = one;
        {
            return Ok(zla_porcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_porcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        zpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_porcond_c = (one / ainvnm);
    }
    {
        return Ok(zla_porcond_c);
    }

    Ok(zla_porcond_c)
}

/// Complex Double Precision implementation of `zla_porcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_porcond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    x: &Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_porcond_x: f64 = zero;
    zla_porcond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_porcond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_porcond_x = one;
        {
            return Ok(zla_porcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_porcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        zpotrs(Uplo::Upper, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zpotrs(Uplo::Lower, n, 1, af, ldaf, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_porcond_x = (one / ainvnm);
    }
    {
        return Ok(zla_porcond_x);
    }

    Ok(zla_porcond_x)
}

/// Complex Double Precision implementation of `zla_syrcond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_syrcond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f64>,
    capply: bool,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_syrcond_c: f64 = zero;
    zla_syrcond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_syrcond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_syrcond_c = one;
        {
            return Ok(zla_syrcond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_syrcond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        zsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_syrcond_c = (one / ainvnm);
    }
    {
        return Ok(zla_syrcond_c);
    }

    Ok(zla_syrcond_c)
}

/// Complex Double Precision implementation of `zla_syrcond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_syrcond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_syrcond_x: f64 = zero;
    zla_syrcond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_syrcond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_syrcond_x = one;
        {
            return Ok(zla_syrcond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_syrcond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        zsytrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zsytrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_syrcond_x = (one / ainvnm);
    }
    {
        return Ok(zla_syrcond_x);
    }

    Ok(zla_syrcond_x)
}

/// Complex Double Precision implementation of `zla_hercond_c`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_hercond_c(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    c: &Fa<f64>,
    capply: bool,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_hercond_c: f64 = zero;
    zla_hercond_c = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_hercond_c);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(i, j)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + ((a[(j, i)]).abs1() / c[j]));
                            j += st_;
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(i, j)]).abs1());
                            j += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            tmp = (tmp + (a[(j, i)]).abs1());
                            j += st_;
                        }
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_hercond_c = one;
        {
            return Ok(zla_hercond_c);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_hercond_c);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zhetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zhetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
            } else {
                if capply {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[i] = (work[i] * T::from_real(c[i]));
                            i += st_;
                        }
                    }
                }
                if up {
                    {
                        zhetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zhetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_hercond_c = (one / ainvnm);
    }
    {
        return Ok(zla_hercond_c);
    }

    Ok(zla_hercond_c)
}

/// Complex Double Precision implementation of `zla_hercond_x`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(
    unused_variables,
    unused_assignments,
    unused_mut,
    unused_parens,
    unused_imports,
    clippy::too_many_arguments,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    unreachable_code
)]
pub fn zla_hercond_x(
    uplo: Uplo,
    n: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    x: &Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<f64> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut kase: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut ainvnm: f64 = zero;
    let mut anorm: f64 = zero;
    let mut tmp: f64 = zero;
    let mut up: bool = false;
    let mut upper: bool = false;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    let mut isave: [i32; 3] = [Default::default(); 3];
    let mut zla_hercond_x: f64 = zero;
    zla_hercond_x = zero;
    info = 0;
    upper = (uplo == Uplo::Upper);
    if (!(upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldaf < imax(1, n)) {
        info = -(6);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(zla_hercond_x);
        }
    }
    up = false;
    if (uplo == Uplo::Upper) {
        up = true;
    }
    anorm = zero;
    if up {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                tmp = zero;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, i, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(i, j)] * x[j]).abs1());
                        j += st_;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((i + 1), n, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        tmp = (tmp + (a[(j, i)] * x[j]).abs1());
                        j += st_;
                    }
                }
                rwork[i] = tmp;
                anorm = fmax(anorm, tmp);
                i += st_;
            }
        }
    }
    if (n == 0) {
        zla_hercond_x = one;
        {
            return Ok(zla_hercond_x);
        }
    } else if (anorm == zero) {
        {
            return Ok(zla_hercond_x);
        }
    }
    ainvnm = zero;
    kase = 0;
    'l10: loop {
        {
            let n_ = n;
            let mut v_ = fwin(work, (n + 1), n_);
            let mut x_ = fwin(work, 1, n_);
            zlacn2(n_, &mut v_, &mut x_, &mut ainvnm, &mut kase, &mut isave);
            fput(work, (n + 1), n_, &v_);
            fput(work, 1, n_, &x_);
        }
        if (kase != 0) {
            if (kase == 2) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
                if up {
                    {
                        zhetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zhetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
            } else {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = work[i].fortran_div(x[i]);
                        i += st_;
                    }
                }
                if up {
                    {
                        zhetrs(Uplo::Upper, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                } else {
                    {
                        zhetrs(Uplo::Lower, n, 1, af, ldaf, ipiv, work, n)?;
                        info = 0;
                    }
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[i] = (work[i] * T::from_real(rwork[i]));
                        i += st_;
                    }
                }
            }
            continue 'l10;
        }
        break 'l10;
    }
    if (ainvnm != zero) {
        zla_hercond_x = (one / ainvnm);
    }
    {
        return Ok(zla_hercond_x);
    }

    Ok(zla_hercond_x)
}
