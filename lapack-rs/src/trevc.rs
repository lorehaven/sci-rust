//! Eigenvectors of quasi-triangular and Hessenberg matrices: `trevc`, `hsein`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trevc` computes some or all of the right and/or left eigenvectors of an upper quasi-triangular (triangular) matrix `T` (the Schur form from `hseqr`), optionally back-transforming them with the Schur vectors; `hsein` uses inverse iteration to find specified right and/or left eigenvectors of an upper Hessenberg matrix `H`.
//!
//! # Arguments
//! `side`: [`EigSide`], `howmny`: [`Howmny`] (`trevc`); `eigsrc` is `true` when the eigenvalues come from `hseqr` and `initv` is `true` when starting vectors are supplied (`hsein`); `select` marks the requested eigenvectors; `work` (`rwork` for the complex forms).
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `trevc`: `Ok(m)`, the number of columns used; `hsein`: `Ok((m, info))` with a positive `info` counting vectors that failed to converge.

#![allow(
    redundant_semicolons,
    non_snake_case,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    unused_imports,
    dead_code,
    clippy::wildcard_imports,
    unreachable_code,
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

use crate::blas::asum::{dzasum, scasum};
use crate::blas::axpy::{daxpy, saxpy};
use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::dot::{ddot, sdot};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::isnan::{disnan, sisnan};
use crate::laein::{claein, dlaein, slaein, zlaein};
use crate::laln2::{dlaln2, slaln2};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lanhs::{clanhs, dlanhs, slanhs, zlanhs};
use crate::latrs::{clatrs, zlatrs};
use crate::options::*;

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
#[allow(dead_code)]
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
#[allow(dead_code)]
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

#[allow(dead_code)]
const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

#[allow(dead_code)]
const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

#[allow(dead_code)]
fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
#[allow(dead_code)]
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num_core::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `strevc`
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
pub fn strevc(
    side: EigSide,
    howmny: Howmny,
    select: &mut [bool],
    n: i32,
    t_: &Fa<f32>,
    ldt: i32,
    mut vl: &mut Fa<f32>,
    ldvl: i32,
    mut vr: &mut Fa<f32>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut allv: bool = false;
    let mut bothv: bool = false;
    let mut leftv: bool = false;
    let mut over: bool = false;
    let mut pair: bool = false;
    let mut rightv: bool = false;
    let mut somev: bool = false;
    let mut i: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ii: i32 = 0;
    let mut ip: i32 = 0;
    let mut is: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jnxt: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    let mut n2: i32 = 0;
    let mut beta: f32 = zero;
    let mut bignum: f32 = zero;
    let mut emax: f32 = zero;
    let mut ovfl: f32 = zero;
    let mut rec: f32 = zero;
    let mut remax: f32 = zero;
    let mut scale: f32 = zero;
    let mut smin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    let mut vcrit: f32 = zero;
    let mut vmax: f32 = zero;
    let mut wi: f32 = zero;
    let mut wr: f32 = zero;
    let mut xnorm: f32 = zero;
    let mut x_s: Fa<f32> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let x = &mut x_s;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    allv = (howmny == Howmny::All);
    over = (howmny == Howmny::Backtransform);
    somev = (howmny == Howmny::Selected);
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if ((!(allv) && !(over)) && !(somev)) {
        info = -(2);
    } else if (n < 0) {
        info = -(4);
    } else if (ldt < imax(1, n)) {
        info = -(6);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(8);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(10);
    } else {
        if somev {
            m = 0;
            pair = false;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if pair {
                        pair = false;
                        select[((j) - 1) as usize] = false;
                    } else {
                        if (j < n) {
                            if (t_[((j + 1), j)] == zero) {
                                if select[((j) - 1) as usize] {
                                    m = (m + 1);
                                }
                            } else {
                                pair = true;
                                if (select[((j) - 1) as usize] || select[((j + 1) - 1) as usize]) {
                                    select[((j) - 1) as usize] = true;
                                    m = (m + 2);
                                }
                            }
                        } else {
                            if select[((n) - 1) as usize] {
                                m = (m + 1);
                            }
                        }
                    }

                    j += st_;
                }
            }
        } else {
            m = n;
        }
        if (mm < m) {
            info = -(11);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(m);
        }
    }
    if (n == 0) {
        {
            return Ok(m);
        }
    }
    unfl = slamch(MachineParam::SafeMin);
    ovfl = (one / unfl);
    ulp = slamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    bignum = ((one - ulp) / smlnum);
    work[1_i32] = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            work[j] = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[j] = (work[j] + (t_[(i, j)]).abs());

                    i += st_;
                }
            }

            j += st_;
        }
    }
    n2 = (2 * n);
    if rightv {
        ip = 0;
        is = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l130: {
                    if (ip == 1) {
                        break 'l130;
                    }
                    'l40: {
                        if (ki == 1) {
                            break 'l40;
                        }
                        if (t_[(ki, (ki - 1))] == zero) {
                            break 'l40;
                        }
                        ip = -(1);
                    }

                    if somev {
                        if (ip == 0) {
                            if !(select[((ki) - 1) as usize]) {
                                break 'l130;
                            }
                        } else {
                            if !(select[((ki - 1) - 1) as usize]) {
                                break 'l130;
                            }
                        }
                    }
                    wr = t_[(ki, ki)];
                    wi = zero;
                    if (ip != 0) {
                        wi = (((t_[(ki, (ki - 1))]).abs()).sqrt()
                            * ((t_[((ki - 1), ki)]).abs()).sqrt());
                    }
                    smin = fmax((ulp * ((wr).abs() + (wi).abs())), smlnum);
                    if (ip == 0) {
                        work[(ki + n)] = one;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(t_[(k, ki)]);

                                k += st_;
                            }
                        }
                        jnxt = (ki - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki - 1), 1, -(1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l60: {
                                    if (j > jnxt) {
                                        break 'l60;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j - 1);
                                    if (j > 1) {
                                        if (t_[(j, (j - 1))] != zero) {
                                            j1 = (j - 1);
                                            jnxt = (j - 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            slaln2(
                                                false, 1, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            if (work[j] > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 1),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    } else {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                ((j - 1) - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - ((j - 1) - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                (((j - 1) + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - (((j - 1) + n) - 1))
                                                        .max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            slaln2(
                                                false, 2, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            beta = fmax(work[(j - 1)], work[j]);
                                            if (beta > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                x[(2_i32, 1_i32)] = (x[(2_i32, 1_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[((j - 1) + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n)] = x[(2_i32, 1_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(2_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                scopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            ii = {
                                let w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(
                                        vr.len() as i32
                                            - (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = isamax(ki, &w2_, 1);
                                r_
                            };
                            remax = (one / (vr[(ii, is)]).abs());
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vr[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki > 1) {
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n) - 1),
                                            i32::max(1, 1 + ((ki - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 1)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 1),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[(ki + n)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            ii = {
                                let w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(
                                        vr.len() as i32
                                            - (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = isamax(n, &w2_, 1);
                                r_
                            };
                            remax = (one / (vr[(ii, ki)]).abs());
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    } else {
                        if ((t_[((ki - 1), ki)]).abs() >= (t_[(ki, (ki - 1))]).abs()) {
                            work[((ki - 1) + n)] = one;
                            work[(ki + n2)] = (wi / t_[((ki - 1), ki)]);
                        } else {
                            work[((ki - 1) + n)] = -(wi / t_[(ki, (ki - 1))]);
                            work[(ki + n2)] = one;
                        }
                        work[(ki + n)] = zero;
                        work[((ki - 1) + n2)] = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 2), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(work[((ki - 1) + n)] * t_[(k, (ki - 1))]);
                                work[(k + n2)] = -(work[(ki + n2)] * t_[(k, ki)]);

                                k += st_;
                            }
                        }
                        jnxt = (ki - 2);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki - 2), 1, -(1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l90: {
                                    if (j > jnxt) {
                                        break 'l90;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j - 1);
                                    if (j > 1) {
                                        if (t_[(j, (j - 1))] != zero) {
                                            j1 = (j - 1);
                                            jnxt = (j - 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            slaln2(
                                                false, 1, 2, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, wi, x, 2, &mut scale, &mut xnorm, &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            if (work[j] > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                x[(1_i32, 2_i32)] = (x[(1_i32, 2_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 1),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 1),
                                                -(x[(1_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    } else {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                ((j - 1) - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - ((j - 1) - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                (((j - 1) + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - (((j - 1) + n) - 1))
                                                        .max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            slaln2(
                                                false, 2, 2, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, wi, x, 2, &mut scale, &mut xnorm, &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            beta = fmax(work[(j - 1)], work[j]);
                                            if (beta > (bignum / xnorm)) {
                                                rec = (one / xnorm);
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] * rec);
                                                x[(1_i32, 2_i32)] = (x[(1_i32, 2_i32)] * rec);
                                                x[(2_i32, 1_i32)] = (x[(2_i32, 1_i32)] * rec);
                                                x[(2_i32, 2_i32)] = (x[(2_i32, 2_i32)] * rec);
                                                scale = (scale * rec);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[((j - 1) + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n)] = x[(2_i32, 1_i32)];
                                        work[((j - 1) + n2)] = x[(1_i32, 2_i32)];
                                        work[(j + n2)] = x[(2_i32, 2_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(2_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(1_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            saxpy(
                                                (j - 2),
                                                -(x[(2_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                scopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n2) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n2) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                scopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, ki, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vr[(k, (is - 1))]).abs() + (vr[(k, is)]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vr[(k, (is - 1))] = zero;
                                    vr[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki > 2) {
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n) - 1),
                                            i32::max(1, 1 + ((ki - 2) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 2)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 2),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[((ki - 1) + n)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n2) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n2) - 1),
                                            i32::max(1, 1 + ((ki - 2) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 2)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 2),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[(ki + n2)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    sscal(n, work[((ki - 1) + n)], &mut w2_, 1);
                                    vput_(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    sscal(n, work[(ki + n2)], &mut w2_, 1);
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vr[(k, (ki - 1))]).abs() + (vr[(k, ki)]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    is = (is - 1);
                    if (ip != 0) {
                        is = (is - 1);
                    }
                }

                if (ip == 1) {
                    ip = 0;
                }
                if (ip == -(1)) {
                    ip = 1;
                }

                ki += st_;
            }
        }
    }
    if leftv {
        ip = 0;
        is = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l250: {
                    if (ip == -(1)) {
                        break 'l250;
                    }
                    'l150: {
                        if (ki == n) {
                            break 'l150;
                        }
                        if (t_[((ki + 1), ki)] == zero) {
                            break 'l150;
                        }
                        ip = 1;
                    }

                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l250;
                        }
                    }
                    wr = t_[(ki, ki)];
                    wi = zero;
                    if (ip != 0) {
                        wi = (((t_[(ki, (ki + 1))]).abs()).sqrt()
                            * ((t_[((ki + 1), ki)]).abs()).sqrt());
                    }
                    smin = fmax((ulp * ((wr).abs() + (wi).abs())), smlnum);
                    if (ip == 0) {
                        work[(ki + n)] = one;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(t_[(ki, k)]);

                                k += st_;
                            }
                        }
                        vmax = one;
                        vcrit = bignum;
                        jnxt = (ki + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l170: {
                                    if (j < jnxt) {
                                        break 'l170;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j + 1);
                                    if (j < n) {
                                        if (t_[((j + 1), j)] != zero) {
                                            j2 = (j + 1);
                                            jnxt = (j + 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        if (work[j] > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            slaln2(
                                                false, 1, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        vmax = fmax((work[(j + n)]).abs(), vmax);
                                        vcrit = (bignum / vmax);
                                    } else {
                                        beta = fmax(work[j], work[(j + 1)]);
                                        if (beta > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n)] = (work[((j + 1) + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            slaln2(
                                                true, 2, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[((j + 1) + n)] = x[(2_i32, 1_i32)];
                                        vmax = fmax(
                                            fmax(
                                                (work[(j + n)]).abs(),
                                                (work[((j + 1) + n)]).abs(),
                                            ),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                scopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            ii = (({
                                let w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        vl.len() as i32
                                            - (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = isamax(((n - ki) + 1), &w2_, 1);
                                r_
                            } + ki)
                                - 1);
                            remax = (one / (vl[(ii, is)]).abs());
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                sscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vl[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki < n) {
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 1) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (n - ki)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 1) + n) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 1) + n) - 1),
                                            i32::max(1, 1 + ((n - ki) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n =
                                        (1 + ((imax((n), (n - ki)) - 1) * i32::abs((1)))).max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (n - ki),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[(ki + n)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            ii = {
                                let w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        vl.len() as i32
                                            - (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = isamax(n, &w2_, 1);
                                r_
                            };
                            remax = (one / (vl[(ii, ki)]).abs());
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    } else {
                        if ((t_[(ki, (ki + 1))]).abs() >= (t_[((ki + 1), ki)]).abs()) {
                            work[(ki + n)] = (wi / t_[(ki, (ki + 1))]);
                            work[((ki + 1) + n2)] = one;
                        } else {
                            work[(ki + n)] = one;
                            work[((ki + 1) + n2)] = -(wi / t_[((ki + 1), ki)]);
                        }
                        work[((ki + 1) + n)] = zero;
                        work[(ki + n2)] = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 2), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(work[(ki + n)] * t_[(ki, k)]);
                                work[(k + n2)] = -(work[((ki + 1) + n2)] * t_[((ki + 1), k)]);

                                k += st_;
                            }
                        }
                        vmax = one;
                        vcrit = bignum;
                        jnxt = (ki + 2);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 2), n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l200: {
                                    if (j < jnxt) {
                                        break 'l200;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j + 1);
                                    if (j < n) {
                                        if (t_[((j + 1), j)] != zero) {
                                            j2 = (j + 1);
                                            jnxt = (j + 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        if (work[j] > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[(j + n2)] = (work[(j + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            slaln2(
                                                false,
                                                1,
                                                2,
                                                smin,
                                                one,
                                                &w2_,
                                                ldt,
                                                one,
                                                one,
                                                &w4_,
                                                n,
                                                wr,
                                                -(wi),
                                                x,
                                                2,
                                                &mut scale,
                                                &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        vmax = fmax(
                                            fmax((work[(j + n)]).abs(), (work[(j + n2)]).abs()),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    } else {
                                        beta = fmax(work[j], work[(j + 1)]);
                                        if (beta > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[(j + n2)] = (work[(j + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n)] = (work[((j + 1) + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n2)] = (work[((j + 1) + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = sdot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            slaln2(
                                                true,
                                                2,
                                                2,
                                                smin,
                                                one,
                                                &w2_,
                                                ldt,
                                                one,
                                                one,
                                                &w4_,
                                                n,
                                                wr,
                                                -(wi),
                                                x,
                                                2,
                                                &mut scale,
                                                &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                sscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        work[((j + 1) + n)] = x[(2_i32, 1_i32)];
                                        work[((j + 1) + n2)] = x[(2_i32, 2_i32)];
                                        vmax = fmax(
                                            fmax(
                                                fmax(
                                                    fmax(
                                                        (x[(1_i32, 1_i32)]).abs(),
                                                        (x[(1_i32, 2_i32)]).abs(),
                                                    ),
                                                    (x[(2_i32, 1_i32)]).abs(),
                                                ),
                                                (x[(2_i32, 2_i32)]).abs(),
                                            ),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                scopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n2) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n2) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                scopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (ki, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vl[(k, is)]).abs() + (vl[(k, (is + 1))]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                sscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                sscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vl[(k, is)] = zero;
                                    vl[(k, (is + 1))] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki < (n - 1)) {
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 2) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 2) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, ((n - ki) - 1)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 2) + n) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 2) + n) - 1),
                                            i32::max(1, 1 + (((n - ki) - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n = (1
                                        + ((imax((n), ((n - ki) - 1)) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        ((n - ki) - 1),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[(ki + n)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 2) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 2) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, ((n - ki) - 1)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 2) + n2) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 2) + n2) - 1),
                                            i32::max(1, 1 + (((n - ki) - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n = (1
                                        + ((imax((n), ((n - ki) - 1)) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    sgemv(
                                        Trans::NoTranspose,
                                        n,
                                        ((n - ki) - 1),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[((ki + 1) + n2)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    sscal(n, work[(ki + n)], &mut w2_, 1);
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    sscal(n, work[((ki + 1) + n2)], &mut w2_, 1);
                                    vput_(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vl[(k, ki)]).abs() + (vl[(k, (ki + 1))]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                sscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    is = (is + 1);
                    if (ip != 0) {
                        is = (is + 1);
                    }
                }

                if (ip == -(1)) {
                    ip = 0;
                }
                if (ip == 1) {
                    ip = -(1);
                }

                ki += st_;
            }
        }
    }
    {
        return Ok(m);
    }

    Ok(m)
}

/// Real Double Precision implementation of `dtrevc`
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
pub fn dtrevc(
    side: EigSide,
    howmny: Howmny,
    select: &mut [bool],
    n: i32,
    t_: &Fa<f64>,
    ldt: i32,
    mut vl: &mut Fa<f64>,
    ldvl: i32,
    mut vr: &mut Fa<f64>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut allv: bool = false;
    let mut bothv: bool = false;
    let mut leftv: bool = false;
    let mut over: bool = false;
    let mut pair: bool = false;
    let mut rightv: bool = false;
    let mut somev: bool = false;
    let mut i: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ii: i32 = 0;
    let mut ip: i32 = 0;
    let mut is: i32 = 0;
    let mut j: i32 = 0;
    let mut j1: i32 = 0;
    let mut j2: i32 = 0;
    let mut jnxt: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    let mut n2: i32 = 0;
    let mut beta: f64 = zero;
    let mut bignum: f64 = zero;
    let mut emax: f64 = zero;
    let mut ovfl: f64 = zero;
    let mut rec: f64 = zero;
    let mut remax: f64 = zero;
    let mut scale: f64 = zero;
    let mut smin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    let mut vcrit: f64 = zero;
    let mut vmax: f64 = zero;
    let mut wi: f64 = zero;
    let mut wr: f64 = zero;
    let mut xnorm: f64 = zero;
    let mut x_s: Fa<f64> = FortranArray::new(
        &vec![zero; ((2) * (2)) as usize],
        &[(2) as usize, (2) as usize],
    );
    let x = &mut x_s;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    allv = (howmny == Howmny::All);
    over = (howmny == Howmny::Backtransform);
    somev = (howmny == Howmny::Selected);
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if ((!(allv) && !(over)) && !(somev)) {
        info = -(2);
    } else if (n < 0) {
        info = -(4);
    } else if (ldt < imax(1, n)) {
        info = -(6);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(8);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(10);
    } else {
        if somev {
            m = 0;
            pair = false;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    if pair {
                        pair = false;
                        select[((j) - 1) as usize] = false;
                    } else {
                        if (j < n) {
                            if (t_[((j + 1), j)] == zero) {
                                if select[((j) - 1) as usize] {
                                    m = (m + 1);
                                }
                            } else {
                                pair = true;
                                if (select[((j) - 1) as usize] || select[((j + 1) - 1) as usize]) {
                                    select[((j) - 1) as usize] = true;
                                    m = (m + 2);
                                }
                            }
                        } else {
                            if select[((n) - 1) as usize] {
                                m = (m + 1);
                            }
                        }
                    }

                    j += st_;
                }
            }
        } else {
            m = n;
        }
        if (mm < m) {
            info = -(11);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(m);
        }
    }
    if (n == 0) {
        {
            return Ok(m);
        }
    }
    unfl = dlamch(MachineParam::SafeMin);
    ovfl = (one / unfl);
    ulp = dlamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    bignum = ((one - ulp) / smlnum);
    work[1_i32] = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            work[j] = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, (j - 1), 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    work[j] = (work[j] + (t_[(i, j)]).abs());

                    i += st_;
                }
            }

            j += st_;
        }
    }
    n2 = (2 * n);
    if rightv {
        ip = 0;
        is = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l130: {
                    if (ip == 1) {
                        break 'l130;
                    }
                    'l40: {
                        if (ki == 1) {
                            break 'l40;
                        }
                        if (t_[(ki, (ki - 1))] == zero) {
                            break 'l40;
                        }
                        ip = -(1);
                    }

                    if somev {
                        if (ip == 0) {
                            if !(select[((ki) - 1) as usize]) {
                                break 'l130;
                            }
                        } else {
                            if !(select[((ki - 1) - 1) as usize]) {
                                break 'l130;
                            }
                        }
                    }
                    wr = t_[(ki, ki)];
                    wi = zero;
                    if (ip != 0) {
                        wi = (((t_[(ki, (ki - 1))]).abs()).sqrt()
                            * ((t_[((ki - 1), ki)]).abs()).sqrt());
                    }
                    smin = fmax((ulp * ((wr).abs() + (wi).abs())), smlnum);
                    if (ip == 0) {
                        work[(ki + n)] = one;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(t_[(k, ki)]);

                                k += st_;
                            }
                        }
                        jnxt = (ki - 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki - 1), 1, -(1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l60: {
                                    if (j > jnxt) {
                                        break 'l60;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j - 1);
                                    if (j > 1) {
                                        if (t_[(j, (j - 1))] != zero) {
                                            j1 = (j - 1);
                                            jnxt = (j - 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            dlaln2(
                                                false, 1, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            if (work[j] > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 1),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    } else {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                ((j - 1) - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - ((j - 1) - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                (((j - 1) + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - (((j - 1) + n) - 1))
                                                        .max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            dlaln2(
                                                false, 2, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            beta = fmax(work[(j - 1)], work[j]);
                                            if (beta > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                x[(2_i32, 1_i32)] = (x[(2_i32, 1_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[((j - 1) + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n)] = x[(2_i32, 1_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(2_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                dcopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            ii = {
                                let w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(
                                        vr.len() as i32
                                            - (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = idamax(ki, &w2_, 1);
                                r_
                            };
                            remax = (one / (vr[(ii, is)]).abs());
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vr[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki > 1) {
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n) - 1),
                                            i32::max(1, 1 + ((ki - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 1)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 1),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[(ki + n)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            }
                            ii = {
                                let w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(
                                        vr.len() as i32
                                            - (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = idamax(n, &w2_, 1);
                                r_
                            };
                            remax = (one / (vr[(ii, ki)]).abs());
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    } else {
                        if ((t_[((ki - 1), ki)]).abs() >= (t_[(ki, (ki - 1))]).abs()) {
                            work[((ki - 1) + n)] = one;
                            work[(ki + n2)] = (wi / t_[((ki - 1), ki)]);
                        } else {
                            work[((ki - 1) + n)] = -(wi / t_[(ki, (ki - 1))]);
                            work[(ki + n2)] = one;
                        }
                        work[(ki + n)] = zero;
                        work[((ki - 1) + n2)] = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 2), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(work[((ki - 1) + n)] * t_[(k, (ki - 1))]);
                                work[(k + n2)] = -(work[(ki + n2)] * t_[(k, ki)]);

                                k += st_;
                            }
                        }
                        jnxt = (ki - 2);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki - 2), 1, -(1));
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l90: {
                                    if (j > jnxt) {
                                        break 'l90;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j - 1);
                                    if (j > 1) {
                                        if (t_[(j, (j - 1))] != zero) {
                                            j1 = (j - 1);
                                            jnxt = (j - 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            dlaln2(
                                                false, 1, 2, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, wi, x, 2, &mut scale, &mut xnorm, &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            if (work[j] > (bignum / xnorm)) {
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] / xnorm);
                                                x[(1_i32, 2_i32)] = (x[(1_i32, 2_i32)] / xnorm);
                                                scale = (scale / xnorm);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 1),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 1) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 1),
                                                -(x[(1_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    } else {
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                ((j - 1) - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - ((j - 1) - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                (((j - 1) + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - (((j - 1) + n) - 1))
                                                        .max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            dlaln2(
                                                false, 2, 2, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, wi, x, 2, &mut scale, &mut xnorm, &mut ierr,
                                            );
                                        }
                                        if (xnorm > one) {
                                            beta = fmax(work[(j - 1)], work[j]);
                                            if (beta > (bignum / xnorm)) {
                                                rec = (one / xnorm);
                                                x[(1_i32, 1_i32)] = (x[(1_i32, 1_i32)] * rec);
                                                x[(1_i32, 2_i32)] = (x[(1_i32, 2_i32)] * rec);
                                                x[(2_i32, 1_i32)] = (x[(2_i32, 1_i32)] * rec);
                                                x[(2_i32, 2_i32)] = (x[(2_i32, 2_i32)] * rec);
                                                scale = (scale * rec);
                                            }
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n =
                                                    (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(ki, scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((1 + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[((j - 1) + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n)] = x[(2_i32, 1_i32)];
                                        work[((j - 1) + n2)] = x[(1_i32, 2_i32)];
                                        work[(j + n2)] = x[(2_i32, 2_i32)];
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(1_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(2_i32, 1_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1
                                                    + ((j - 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + ((j - 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(1_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                        {
                                            let w2_ = vwin(
                                                t_,
                                                (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - (1 - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_n = (1 + (((j - 2) - 1) * i32::abs((1)))).max(1);
                                            let mut w4_ = vwin(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                            );
                                            let w4_o = w4_.clone();
                                            daxpy(
                                                (j - 2),
                                                -(x[(2_i32, 2_i32)]),
                                                &w2_,
                                                1,
                                                &mut w4_,
                                                1,
                                            );
                                            vput_(
                                                work,
                                                ((1 + n2) - 1),
                                                i32::min(
                                                    w4_n,
                                                    i32::max(1, 1 + ((j - 2) - 1) * i32::abs((1))),
                                                ),
                                                &w4_,
                                                &w4_o,
                                            );
                                        }
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                dcopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            {
                                let w2_ = vwin(
                                    work,
                                    ((1 + n2) - 1),
                                    i32::min(
                                        work.len() as i32 - ((1 + n2) - 1),
                                        i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                dcopy(ki, &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, ki, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vr[(k, (is - 1))]).abs() + (vr[(k, is)]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((is - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(ki, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vr[(k, (is - 1))] = zero;
                                    vr[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki > 2) {
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n) - 1),
                                            i32::max(1, 1 + ((ki - 2) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 2)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 2),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[((ki - 1) + n)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                                {
                                    let w2_ = vwin(
                                        work,
                                        ((1 + n2) - 1),
                                        i32::min(
                                            work.len() as i32 - ((1 + n2) - 1),
                                            i32::max(1, 1 + ((ki - 2) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w4_n =
                                        (1 + ((imax((n), (ki - 2)) - 1) * i32::abs((1)))).max(1);
                                    let mut w4_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w4_o = w4_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (ki - 2),
                                        one,
                                        vr,
                                        ldvr,
                                        &w2_,
                                        1,
                                        work[(ki + n2)],
                                        &mut w4_,
                                        1,
                                    )?;
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w4_,
                                        &w4_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    dscal(n, work[((ki - 1) + n)], &mut w2_, 1);
                                    vput_(
                                        vr,
                                        (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    dscal(n, work[(ki + n2)], &mut w2_, 1);
                                    vput_(
                                        vr,
                                        (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vr[(k, (ki - 1))]).abs() + (vr[(k, ki)]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + ((ki - 1) - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    is = (is - 1);
                    if (ip != 0) {
                        is = (is - 1);
                    }
                }

                if (ip == 1) {
                    ip = 0;
                }
                if (ip == -(1)) {
                    ip = 1;
                }

                ki += st_;
            }
        }
    }
    if leftv {
        ip = 0;
        is = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l250: {
                    if (ip == -(1)) {
                        break 'l250;
                    }
                    'l150: {
                        if (ki == n) {
                            break 'l150;
                        }
                        if (t_[((ki + 1), ki)] == zero) {
                            break 'l150;
                        }
                        ip = 1;
                    }

                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l250;
                        }
                    }
                    wr = t_[(ki, ki)];
                    wi = zero;
                    if (ip != 0) {
                        wi = (((t_[(ki, (ki + 1))]).abs()).sqrt()
                            * ((t_[((ki + 1), ki)]).abs()).sqrt());
                    }
                    smin = fmax((ulp * ((wr).abs() + (wi).abs())), smlnum);
                    if (ip == 0) {
                        work[(ki + n)] = one;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(t_[(ki, k)]);

                                k += st_;
                            }
                        }
                        vmax = one;
                        vcrit = bignum;
                        jnxt = (ki + 1);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l170: {
                                    if (j < jnxt) {
                                        break 'l170;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j + 1);
                                    if (j < n) {
                                        if (t_[((j + 1), j)] != zero) {
                                            j2 = (j + 1);
                                            jnxt = (j + 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        if (work[j] > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            dlaln2(
                                                false, 1, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        vmax = fmax((work[(j + n)]).abs(), vmax);
                                        vcrit = (bignum / vmax);
                                    } else {
                                        beta = fmax(work[j], work[(j + 1)]);
                                        if (beta > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n)] = (work[((j + 1) + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 1) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 1) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 1) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 1) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 1) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 1), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            dlaln2(
                                                true, 2, 1, smin, one, &w2_, ldt, one, one, &w4_,
                                                n, wr, zero, x, 2, &mut scale, &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[((j + 1) + n)] = x[(2_i32, 1_i32)];
                                        vmax = fmax(
                                            fmax(
                                                (work[(j + n)]).abs(),
                                                (work[((j + 1) + n)]).abs(),
                                            ),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                dcopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            ii = (({
                                let w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        vl.len() as i32
                                            - (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = idamax(((n - ki) + 1), &w2_, 1);
                                r_
                            } + ki)
                                - 1);
                            remax = (one / (vl[(ii, is)]).abs());
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                dscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vl[(k, is)] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki < n) {
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 1) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, (n - ki)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 1) + n) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 1) + n) - 1),
                                            i32::max(1, 1 + ((n - ki) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n =
                                        (1 + ((imax((n), (n - ki)) - 1) * i32::abs((1)))).max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        (n - ki),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[(ki + n)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            }
                            ii = {
                                let w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        vl.len() as i32
                                            - (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                    ),
                                );
                                let r_ = idamax(n, &w2_, 1);
                                r_
                            };
                            remax = (one / (vl[(ii, ki)]).abs());
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    } else {
                        if ((t_[(ki, (ki + 1))]).abs() >= (t_[((ki + 1), ki)]).abs()) {
                            work[(ki + n)] = (wi / t_[(ki, (ki + 1))]);
                            work[((ki + 1) + n2)] = one;
                        } else {
                            work[(ki + n)] = one;
                            work[((ki + 1) + n2)] = -(wi / t_[((ki + 1), ki)]);
                        }
                        work[((ki + 1) + n)] = zero;
                        work[(ki + n2)] = zero;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 2), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                work[(k + n)] = -(work[(ki + n)] * t_[(ki, k)]);
                                work[(k + n2)] = -(work[((ki + 1) + n2)] * t_[((ki + 1), k)]);

                                k += st_;
                            }
                        }
                        vmax = one;
                        vcrit = bignum;
                        jnxt = (ki + 2);
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 2), n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                'l200: {
                                    if (j < jnxt) {
                                        break 'l200;
                                    }
                                    j1 = j;
                                    j2 = j;
                                    jnxt = (j + 1);
                                    if (j < n) {
                                        if (t_[((j + 1), j)] != zero) {
                                            j2 = (j + 1);
                                            jnxt = (j + 2);
                                        }
                                    }
                                    if (j1 == j2) {
                                        if (work[j] > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[(j + n2)] = (work[(j + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (1)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            dlaln2(
                                                false,
                                                1,
                                                2,
                                                smin,
                                                one,
                                                &w2_,
                                                ldt,
                                                one,
                                                one,
                                                &w4_,
                                                n,
                                                wr,
                                                -(wi),
                                                x,
                                                2,
                                                &mut scale,
                                                &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        vmax = fmax(
                                            fmax((work[(j + n)]).abs(), (work[(j + n2)]).abs()),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    } else {
                                        beta = fmax(work[j], work[(j + 1)]);
                                        if (beta > vcrit) {
                                            rec = (one / vmax);
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), rec, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            vmax = one;
                                            vcrit = bignum;
                                        }
                                        work[(j + n)] = (work[(j + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[(j + n2)] = (work[(j + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + (j - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + (j - 1) * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n)] = (work[((j + 1) + n)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        work[((j + 1) + n2)] = (work[((j + 1) + n2)] - {
                                            let w2_ = vwin(
                                                t_,
                                                ((ki + 2) - 1
                                                    + ((j + 1) - 1) * (t_.get_shape()[0] as i32)),
                                                i32::min(
                                                    t_.len() as i32
                                                        - ((ki + 2) - 1
                                                            + ((j + 1) - 1)
                                                                * (t_.get_shape()[0] as i32)),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let w4_ = vwin(
                                                work,
                                                (((ki + 2) + n2) - 1),
                                                i32::min(
                                                    work.len() as i32 - (((ki + 2) + n2) - 1),
                                                    i32::max(
                                                        1,
                                                        1 + (((j - ki) - 2) - 1) * i32::abs((1)),
                                                    ),
                                                ),
                                            );
                                            let r_ = ddot(((j - ki) - 2), &w2_, 1, &w4_, 1);
                                            r_
                                        });
                                        {
                                            let w2_ld = (ldt).max(1);
                                            let w2_ = mwin(
                                                t_,
                                                (j - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                                                w2_ld,
                                                i32::min(
                                                    ((t_.len() as i32
                                                        - (j - 1
                                                            + (j - 1)
                                                                * (t_.get_shape()[0] as i32)))
                                                        .max(1)
                                                        + w2_ld
                                                        - 1)
                                                        / w2_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            let w4_ld = (n).max(1);
                                            let w4_ = mwin(
                                                work,
                                                ((j + n) - 1),
                                                w4_ld,
                                                i32::min(
                                                    ((work.len() as i32 - ((j + n) - 1)).max(1)
                                                        + w4_ld
                                                        - 1)
                                                        / w4_ld,
                                                    i32::max(1, (2)),
                                                ),
                                            );
                                            dlaln2(
                                                true,
                                                2,
                                                2,
                                                smin,
                                                one,
                                                &w2_,
                                                ldt,
                                                one,
                                                one,
                                                &w4_,
                                                n,
                                                wr,
                                                -(wi),
                                                x,
                                                2,
                                                &mut scale,
                                                &mut xnorm,
                                                &mut ierr,
                                            );
                                        }
                                        if (scale != one) {
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                            {
                                                let w2_n = (1
                                                    + ((((n - ki) + 1) - 1) * i32::abs((1))))
                                                .max(1);
                                                let mut w2_ = vwin(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                );
                                                let w2_o = w2_.clone();
                                                dscal(((n - ki) + 1), scale, &mut w2_, 1);
                                                vput_(
                                                    work,
                                                    ((ki + n2) - 1),
                                                    i32::min(
                                                        w2_n,
                                                        i32::max(
                                                            1,
                                                            1 + (((n - ki) + 1) - 1)
                                                                * i32::abs((1)),
                                                        ),
                                                    ),
                                                    &w2_,
                                                    &w2_o,
                                                );
                                            }
                                        }
                                        work[(j + n)] = x[(1_i32, 1_i32)];
                                        work[(j + n2)] = x[(1_i32, 2_i32)];
                                        work[((j + 1) + n)] = x[(2_i32, 1_i32)];
                                        work[((j + 1) + n2)] = x[(2_i32, 2_i32)];
                                        vmax = fmax(
                                            fmax(
                                                fmax(
                                                    fmax(
                                                        (x[(1_i32, 1_i32)]).abs(),
                                                        (x[(1_i32, 2_i32)]).abs(),
                                                    ),
                                                    (x[(2_i32, 1_i32)]).abs(),
                                                ),
                                                (x[(2_i32, 2_i32)]).abs(),
                                            ),
                                            vmax,
                                        );
                                        vcrit = (bignum / vmax);
                                    }
                                }

                                j += st_;
                            }
                        }
                        if !(over) {
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                dcopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            {
                                let w2_ = vwin(
                                    work,
                                    ((ki + n2) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + n2) - 1),
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_o = w4_.clone();
                                dcopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w4_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (ki, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vl[(k, is)]).abs() + (vl[(k, (is + 1))]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                dscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w2_o = w2_.clone();
                                dscal(((n - ki) + 1), remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (ki - 1 + ((is + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(
                                        w2_n,
                                        i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                    ),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    vl[(k, is)] = zero;
                                    vl[(k, (is + 1))] = zero;

                                    k += st_;
                                }
                            }
                        } else {
                            if (ki < (n - 1)) {
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 2) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 2) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, ((n - ki) - 1)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 2) + n) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 2) + n) - 1),
                                            i32::max(1, 1 + (((n - ki) - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n = (1
                                        + ((imax((n), ((n - ki) - 1)) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        ((n - ki) - 1),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[(ki + n)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                                {
                                    let w2_ld = (ldvl).max(1);
                                    let w2_ = mwin(
                                        vl,
                                        (1 - 1 + ((ki + 2) - 1) * (vl.get_shape()[0] as i32)),
                                        w2_ld,
                                        i32::min(
                                            ((vl.len() as i32
                                                - (1 - 1
                                                    + ((ki + 2) - 1)
                                                        * (vl.get_shape()[0] as i32)))
                                                .max(1)
                                                + w2_ld
                                                - 1)
                                                / w2_ld,
                                            i32::max(1, ((n - ki) - 1)),
                                        ),
                                    );
                                    let w4_ = vwin(
                                        work,
                                        (((ki + 2) + n2) - 1),
                                        i32::min(
                                            work.len() as i32 - (((ki + 2) + n2) - 1),
                                            i32::max(1, 1 + (((n - ki) - 1) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let w6_n = (1
                                        + ((imax((n), ((n - ki) - 1)) - 1) * i32::abs((1))))
                                    .max(1);
                                    let mut w6_ = vwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w6_o = w6_.clone();
                                    dgemv(
                                        Trans::NoTranspose,
                                        n,
                                        ((n - ki) - 1),
                                        one,
                                        &w2_,
                                        ldvl,
                                        &w4_,
                                        1,
                                        work[((ki + 1) + n2)],
                                        &mut w6_,
                                        1,
                                    )?;
                                    vput_(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w6_,
                                        &w6_o,
                                    );
                                }
                            } else {
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    dscal(n, work[(ki + n)], &mut w2_, 1);
                                    vput_(
                                        vl,
                                        (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                                {
                                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                    let mut w2_ = vwin(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    );
                                    let w2_o = w2_.clone();
                                    dscal(n, work[((ki + 1) + n2)], &mut w2_, 1);
                                    vput_(
                                        vl,
                                        (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                        &w2_,
                                        &w2_o,
                                    );
                                }
                            }
                            emax = zero;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                k = lo_;
                                while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                    emax = fmax(
                                        emax,
                                        ((vl[(k, ki)]).abs() + (vl[(k, (ki + 1))]).abs()),
                                    );

                                    k += st_;
                                }
                            }
                            remax = (one / emax);
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                            {
                                let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                                let mut w2_ = vwin(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w2_o = w2_.clone();
                                dscal(n, remax, &mut w2_, 1);
                                vput_(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                    }
                    is = (is + 1);
                    if (ip != 0) {
                        is = (is + 1);
                    }
                }

                if (ip == -(1)) {
                    ip = 0;
                }
                if (ip == 1) {
                    ip = -(1);
                }

                ki += st_;
            }
        }
    }
    {
        return Ok(m);
    }

    Ok(m)
}

/// Complex Single Precision implementation of `ctrevc`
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
pub fn ctrevc(
    side: EigSide,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    mut t_: &mut Fa<Complex<f32>>,
    ldt: i32,
    mut vl: &mut Fa<Complex<f32>>,
    ldvl: i32,
    mut vr: &mut Fa<Complex<f32>>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut allv: bool = false;
    let mut bothv: bool = false;
    let mut leftv: bool = false;
    let mut over: bool = false;
    let mut rightv: bool = false;
    let mut somev: bool = false;
    let mut i: i32 = 0;
    let mut ii: i32 = 0;
    let mut is: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    let mut ovfl: f32 = zero;
    let mut remax: f32 = zero;
    let mut scale: f32 = zero;
    let mut smin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    let mut cdum: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    allv = (howmny == Howmny::All);
    over = (howmny == Howmny::Backtransform);
    somev = (howmny == Howmny::Selected);
    if somev {
        m = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if select[((j) - 1) as usize] {
                    m = (m + 1);
                }

                j += st_;
            }
        }
    } else {
        m = n;
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if ((!(allv) && !(over)) && !(somev)) {
        info = -(2);
    } else if (n < 0) {
        info = -(4);
    } else if (ldt < imax(1, n)) {
        info = -(6);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(8);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(10);
    } else if (mm < m) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(m);
        }
    }
    if (n == 0) {
        {
            return Ok(m);
        }
    }
    unfl = slamch(MachineParam::SafeMin);
    ovfl = (one / unfl);
    ulp = slamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[(i + n)] = t_[(i, i)];

            i += st_;
        }
    }
    rwork[1_i32] = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            rwork[j] = {
                let w2_ = vwin(
                    t_,
                    (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                    i32::min(
                        t_.len() as i32 - (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = scasum((j - 1), &w2_, 1);
                r_
            };

            j += st_;
        }
    }
    if rightv {
        is = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l80: {
                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l80;
                        }
                    }
                    smin = fmax((ulp * ((t_[(ki, ki)]).abs1())), smlnum);
                    work[1_i32] = cone;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            work[k] = neg(t_[(k, ki)]);

                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = (t_[(k, k)] - t_[(ki, ki)]);
                            if ((t_[(k, k)]).abs1() < smin) {
                                t_[(k, k)] = T::from_real(smin);
                            }

                            k += st_;
                        }
                    }
                    if (ki > 1) {
                        {
                            let w2_n = (ki - 1).max(1);
                            let mut w2_ =
                                vwin(work, (1 - 1), i32::min(w2_n, i32::max(1, (ki - 1))));
                            let w2_o = w2_.clone();
                            let r_ = clatrs(
                                Uplo::Upper,
                                Trans::NoTranspose,
                                Diag::NonUnit,
                                true,
                                (ki - 1),
                                t_,
                                ldt,
                                &mut w2_,
                                rwork,
                            )?;
                            scale = r_;
                            info = 0;
                            vput_(
                                work,
                                (1 - 1),
                                i32::min(w2_n, i32::max(1, (ki - 1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[ki] = T::from_real(scale);
                    }
                    if !(over) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1),
                                i32::min(
                                    work.len() as i32 - (1 - 1),
                                    i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            ccopy(ki, &w2_, 1, &mut w4_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        ii = {
                            let w2_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(
                                    vr.len() as i32
                                        - (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = icamax(ki, &w2_, 1);
                            r_
                        };
                        remax = (one / (vr[(ii, is)]).abs1());
                        {
                            let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(ki, remax, &mut w2_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                vr[(k, is)] = czero;

                                k += st_;
                            }
                        }
                    } else {
                        if (ki > 1) {
                            {
                                let w2_ = vwin(
                                    work,
                                    (1 - 1),
                                    i32::min(
                                        work.len() as i32 - (1 - 1),
                                        i32::max(1, 1 + ((ki - 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((imax((n), (ki - 1)) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                cgemv(
                                    Trans::NoTranspose,
                                    n,
                                    (ki - 1),
                                    cone,
                                    vr,
                                    ldvr,
                                    &w2_,
                                    1,
                                    T::new(scale, zero),
                                    &mut w4_,
                                    1,
                                )?;
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                        }
                        ii = {
                            let w2_ = vwin(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(
                                    vr.len() as i32
                                        - (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = icamax(n, &w2_, 1);
                            r_
                        };
                        remax = (one / (vr[(ii, ki)]).abs1());
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(n, remax, &mut w2_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = work[(k + n)];

                            k += st_;
                        }
                    }
                    is = (is - 1);
                }

                ki += st_;
            }
        }
    }
    if leftv {
        is = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l130: {
                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l130;
                        }
                    }
                    smin = fmax((ulp * ((t_[(ki, ki)]).abs1())), smlnum);
                    work[n] = cone;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            work[k] = neg((t_[(ki, k)]).conjugate());

                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = (t_[(k, k)] - t_[(ki, ki)]);
                            if ((t_[(k, k)]).abs1() < smin) {
                                t_[(k, k)] = T::from_real(smin);
                            }

                            k += st_;
                        }
                    }
                    if (ki < n) {
                        {
                            let w2_ld = (ldt).max(1);
                            let w2_ = mwin(
                                t_,
                                ((ki + 1) - 1 + ((ki + 1) - 1) * (t_.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((t_.len() as i32
                                        - ((ki + 1) - 1
                                            + ((ki + 1) - 1) * (t_.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (n - ki)),
                                ),
                            );
                            let w4_n = (n - ki).max(1);
                            let mut w4_ =
                                vwin(work, ((ki + 1) - 1), i32::min(w4_n, i32::max(1, (n - ki))));
                            let w4_o = w4_.clone();
                            let r_ = clatrs(
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                Diag::NonUnit,
                                true,
                                (n - ki),
                                &w2_,
                                ldt,
                                &mut w4_,
                                rwork,
                            )?;
                            scale = r_;
                            info = 0;
                            vput_(
                                work,
                                ((ki + 1) - 1),
                                i32::min(w4_n, i32::max(1, (n - ki))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        work[ki] = T::from_real(scale);
                    }
                    if !(over) {
                        {
                            let w2_ = vwin(
                                work,
                                (ki - 1),
                                i32::min(
                                    work.len() as i32 - (ki - 1),
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w4_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_o = w4_.clone();
                            ccopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                            vput_(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w4_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                                &w4_,
                                &w4_o,
                            );
                        }
                        ii = (({
                            let w2_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    vl.len() as i32
                                        - (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = icamax(((n - ki) + 1), &w2_, 1);
                            r_
                        } + ki)
                            - 1);
                        remax = (one / (vl[(ii, is)]).abs1());
                        {
                            let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            csscal(((n - ki) + 1), remax, &mut w2_, 1);
                            vput_(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                vl[(k, is)] = czero;

                                k += st_;
                            }
                        }
                    } else {
                        if (ki < n) {
                            {
                                let w2_ld = (ldvl).max(1);
                                let w2_ = mwin(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((vl.len() as i32
                                            - (1 - 1
                                                + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (n - ki)),
                                    ),
                                );
                                let w4_ = vwin(
                                    work,
                                    ((ki + 1) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + 1) - 1),
                                        i32::max(1, 1 + ((n - ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w6_n = (1 + ((imax((n), (n - ki)) - 1) * i32::abs((1)))).max(1);
                                let mut w6_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w6_o = w6_.clone();
                                cgemv(
                                    Trans::NoTranspose,
                                    n,
                                    (n - ki),
                                    cone,
                                    &w2_,
                                    ldvl,
                                    &w4_,
                                    1,
                                    T::new(scale, zero),
                                    &mut w6_,
                                    1,
                                )?;
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w6_,
                                    &w6_o,
                                );
                            }
                        }
                        ii = {
                            let w2_ = vwin(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    vl.len() as i32
                                        - (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = icamax(n, &w2_, 1);
                            r_
                        };
                        remax = (one / (vl[(ii, ki)]).abs1());
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            csscal(n, remax, &mut w2_, 1);
                            vput_(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = work[(k + n)];

                            k += st_;
                        }
                    }
                    is = (is + 1);
                }

                ki += st_;
            }
        }
    }
    {
        return Ok(m);
    }

    Ok(m)
}

/// Complex Double Precision implementation of `ztrevc`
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
pub fn ztrevc(
    side: EigSide,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    mut t_: &mut Fa<Complex<f64>>,
    ldt: i32,
    mut vl: &mut Fa<Complex<f64>>,
    ldvl: i32,
    mut vr: &mut Fa<Complex<f64>>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut allv: bool = false;
    let mut bothv: bool = false;
    let mut leftv: bool = false;
    let mut over: bool = false;
    let mut rightv: bool = false;
    let mut somev: bool = false;
    let mut i: i32 = 0;
    let mut ii: i32 = 0;
    let mut is: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut ki: i32 = 0;
    let mut ovfl: f64 = zero;
    let mut remax: f64 = zero;
    let mut scale: f64 = zero;
    let mut smin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    let mut cdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    allv = (howmny == Howmny::All);
    over = (howmny == Howmny::Backtransform);
    somev = (howmny == Howmny::Selected);
    if somev {
        m = 0;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if select[((j) - 1) as usize] {
                    m = (m + 1);
                }

                j += st_;
            }
        }
    } else {
        m = n;
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if ((!(allv) && !(over)) && !(somev)) {
        info = -(2);
    } else if (n < 0) {
        info = -(4);
    } else if (ldt < imax(1, n)) {
        info = -(6);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(8);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(10);
    } else if (mm < m) {
        info = -(11);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(m);
        }
    }
    if (n == 0) {
        {
            return Ok(m);
        }
    }
    unfl = dlamch(MachineParam::SafeMin);
    ovfl = (one / unfl);
    ulp = dlamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            work[(i + n)] = t_[(i, i)];

            i += st_;
        }
    }
    rwork[1_i32] = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            rwork[j] = {
                let w2_ = vwin(
                    t_,
                    (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                    i32::min(
                        t_.len() as i32 - (1 - 1 + (j - 1) * (t_.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((j - 1) - 1) * i32::abs((1))),
                    ),
                );
                let r_ = dzasum((j - 1), &w2_, 1);
                r_
            };

            j += st_;
        }
    }
    if rightv {
        is = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (n, 1, -(1));
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l80: {
                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l80;
                        }
                    }
                    smin = fmax((ulp * ((t_[(ki, ki)]).abs1())), smlnum);
                    work[1_i32] = cone;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            work[k] = neg(t_[(k, ki)]);

                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = (t_[(k, k)] - t_[(ki, ki)]);
                            if ((t_[(k, k)]).abs1() < smin) {
                                t_[(k, k)] = T::from_real(smin);
                            }

                            k += st_;
                        }
                    }
                    if (ki > 1) {
                        {
                            let w2_n = (ki - 1).max(1);
                            let mut w2_ =
                                vwin(work, (1 - 1), i32::min(w2_n, i32::max(1, (ki - 1))));
                            let w2_o = w2_.clone();
                            let r_ = zlatrs(
                                Uplo::Upper,
                                Trans::NoTranspose,
                                Diag::NonUnit,
                                true,
                                (ki - 1),
                                t_,
                                ldt,
                                &mut w2_,
                                rwork,
                            )?;
                            scale = r_;
                            info = 0;
                            vput_(
                                work,
                                (1 - 1),
                                i32::min(w2_n, i32::max(1, (ki - 1))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        work[ki] = T::from_real(scale);
                    }
                    if !(over) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1),
                                i32::min(
                                    work.len() as i32 - (1 - 1),
                                    i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            zcopy(ki, &w2_, 1, &mut w4_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        ii = {
                            let w2_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(
                                    vr.len() as i32
                                        - (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((ki) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(ki, &w2_, 1);
                            r_
                        };
                        remax = (one / (vr[(ii, is)]).abs1());
                        {
                            let w2_n = (1 + (((ki) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(ki, remax, &mut w2_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (is - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((ki) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                vr[(k, is)] = czero;

                                k += st_;
                            }
                        }
                    } else {
                        if (ki > 1) {
                            {
                                let w2_ = vwin(
                                    work,
                                    (1 - 1),
                                    i32::min(
                                        work.len() as i32 - (1 - 1),
                                        i32::max(1, 1 + ((ki - 1) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w4_n = (1 + ((imax((n), (ki - 1)) - 1) * i32::abs((1)))).max(1);
                                let mut w4_ = vwin(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w4_o = w4_.clone();
                                zgemv(
                                    Trans::NoTranspose,
                                    n,
                                    (ki - 1),
                                    cone,
                                    vr,
                                    ldvr,
                                    &w2_,
                                    1,
                                    T::new(scale, zero),
                                    &mut w4_,
                                    1,
                                )?;
                                vput_(
                                    vr,
                                    (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w4_,
                                    &w4_o,
                                );
                            }
                        }
                        ii = {
                            let w2_ = vwin(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(
                                    vr.len() as i32
                                        - (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        };
                        remax = (one / (vr[(ii, ki)]).abs1());
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(n, remax, &mut w2_, 1);
                            vput_(
                                vr,
                                (1 - 1 + (ki - 1) * (vr.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = work[(k + n)];

                            k += st_;
                        }
                    }
                    is = (is - 1);
                }

                ki += st_;
            }
        }
    }
    if leftv {
        is = 1;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            ki = lo_;
            while (st_ > 0 && ki <= hi_) || (st_ < 0 && ki >= hi_) {
                'l130: {
                    if somev {
                        if !(select[((ki) - 1) as usize]) {
                            break 'l130;
                        }
                    }
                    smin = fmax((ulp * ((t_[(ki, ki)]).abs1())), smlnum);
                    work[n] = cone;
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            work[k] = neg((t_[(ki, k)]).conjugate());

                            k += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = (t_[(k, k)] - t_[(ki, ki)]);
                            if ((t_[(k, k)]).abs1() < smin) {
                                t_[(k, k)] = T::from_real(smin);
                            }

                            k += st_;
                        }
                    }
                    if (ki < n) {
                        {
                            let w2_ld = (ldt).max(1);
                            let w2_ = mwin(
                                t_,
                                ((ki + 1) - 1 + ((ki + 1) - 1) * (t_.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((t_.len() as i32
                                        - ((ki + 1) - 1
                                            + ((ki + 1) - 1) * (t_.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, (n - ki)),
                                ),
                            );
                            let w4_n = (n - ki).max(1);
                            let mut w4_ =
                                vwin(work, ((ki + 1) - 1), i32::min(w4_n, i32::max(1, (n - ki))));
                            let w4_o = w4_.clone();
                            let r_ = zlatrs(
                                Uplo::Upper,
                                Trans::ConjugateTranspose,
                                Diag::NonUnit,
                                true,
                                (n - ki),
                                &w2_,
                                ldt,
                                &mut w4_,
                                rwork,
                            )?;
                            scale = r_;
                            info = 0;
                            vput_(
                                work,
                                ((ki + 1) - 1),
                                i32::min(w4_n, i32::max(1, (n - ki))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        work[ki] = T::from_real(scale);
                    }
                    if !(over) {
                        {
                            let w2_ = vwin(
                                work,
                                (ki - 1),
                                i32::min(
                                    work.len() as i32 - (ki - 1),
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w4_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_o = w4_.clone();
                            zcopy(((n - ki) + 1), &w2_, 1, &mut w4_, 1);
                            vput_(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w4_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                                &w4_,
                                &w4_o,
                            );
                        }
                        ii = (({
                            let w2_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    vl.len() as i32
                                        - (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(((n - ki) + 1), &w2_, 1);
                            r_
                        } + ki)
                            - 1);
                        remax = (one / (vl[(ii, is)]).abs1());
                        {
                            let w2_n = (1 + ((((n - ki) + 1) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                            );
                            let w2_o = w2_.clone();
                            zdscal(((n - ki) + 1), remax, &mut w2_, 1);
                            vput_(
                                vl,
                                (ki - 1 + (is - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    w2_n,
                                    i32::max(1, 1 + (((n - ki) + 1) - 1) * i32::abs((1))),
                                ),
                                &w2_,
                                &w2_o,
                            );
                        }
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (ki - 1), 1);
                            k = lo_;
                            while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                                vl[(k, is)] = czero;

                                k += st_;
                            }
                        }
                    } else {
                        if (ki < n) {
                            {
                                let w2_ld = (ldvl).max(1);
                                let w2_ = mwin(
                                    vl,
                                    (1 - 1 + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)),
                                    w2_ld,
                                    i32::min(
                                        ((vl.len() as i32
                                            - (1 - 1
                                                + ((ki + 1) - 1) * (vl.get_shape()[0] as i32)))
                                            .max(1)
                                            + w2_ld
                                            - 1)
                                            / w2_ld,
                                        i32::max(1, (n - ki)),
                                    ),
                                );
                                let w4_ = vwin(
                                    work,
                                    ((ki + 1) - 1),
                                    i32::min(
                                        work.len() as i32 - ((ki + 1) - 1),
                                        i32::max(1, 1 + ((n - ki) - 1) * i32::abs((1))),
                                    ),
                                );
                                let w6_n = (1 + ((imax((n), (n - ki)) - 1) * i32::abs((1)))).max(1);
                                let mut w6_ = vwin(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                );
                                let w6_o = w6_.clone();
                                zgemv(
                                    Trans::NoTranspose,
                                    n,
                                    (n - ki),
                                    cone,
                                    &w2_,
                                    ldvl,
                                    &w4_,
                                    1,
                                    T::new(scale, zero),
                                    &mut w6_,
                                    1,
                                )?;
                                vput_(
                                    vl,
                                    (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::min(w6_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                    &w6_,
                                    &w6_o,
                                );
                            }
                        }
                        ii = {
                            let w2_ = vwin(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(
                                    vl.len() as i32
                                        - (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        };
                        remax = (one / (vl[(ii, ki)]).abs1());
                        {
                            let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w2_ = vwin(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w2_o = w2_.clone();
                            zdscal(n, remax, &mut w2_, 1);
                            vput_(
                                vl,
                                (1 - 1 + (ki - 1) * (vl.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((ki + 1), n, 1);
                        k = lo_;
                        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
                            t_[(k, k)] = work[(k + n)];

                            k += st_;
                        }
                    }
                    is = (is + 1);
                }

                ki += st_;
            }
        }
    }
    {
        return Ok(m);
    }

    Ok(m)
}

/// Real Single Precision implementation of `shsein`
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
pub fn shsein(
    side: EigSide,
    eigsrc: bool,
    initv: bool,
    select: &mut [bool],
    n: i32,
    h: &Fa<f32>,
    ldh: i32,
    mut wr: &mut Fa<f32>,
    wi: &Fa<f32>,
    mut vl: &mut Fa<f32>,
    ldvl: i32,
    mut vr: &mut Fa<f32>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<f32>,
    mut ifaill: &mut Fa<i32>,
    mut ifailr: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut bothv: bool = false;
    let mut fromqr: bool = false;
    let mut leftv: bool = false;
    let mut noinit: bool = false;
    let mut pair: bool = false;
    let mut rightv: bool = false;
    let mut i: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut k: i32 = 0;
    let mut kl: i32 = 0;
    let mut kln: i32 = 0;
    let mut kr: i32 = 0;
    let mut ksi: i32 = 0;
    let mut ksr: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut bignum: f32 = zero;
    let mut eps3: f32 = zero;
    let mut hnorm: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    let mut wki: f32 = zero;
    let mut wkr: f32 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    fromqr = eigsrc;
    noinit = !initv;
    m = 0;
    pair = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if pair {
                pair = false;
                select[((k) - 1) as usize] = false;
            } else {
                if (wi[k] == zero) {
                    if select[((k) - 1) as usize] {
                        m = (m + 1);
                    }
                } else {
                    pair = true;
                    if (select[((k) - 1) as usize] || select[((k + 1) - 1) as usize]) {
                        select[((k) - 1) as usize] = true;
                        m = (m + 2);
                    }
                }
            }

            k += st_;
        }
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if (!(fromqr) && !(!eigsrc)) {
        info = -(2);
    } else if (!(noinit) && !(initv)) {
        info = -(3);
    } else if (n < 0) {
        info = -(5);
    } else if (ldh < imax(1, n)) {
        info = -(7);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(11);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(13);
    } else if (mm < m) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    }
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    unfl = slamch(MachineParam::SafeMin);
    ulp = slamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    bignum = ((one - ulp) / smlnum);
    ldwork = (n + 1);
    kl = 1;
    kln = 0;
    if fromqr {
        kr = 0;
    } else {
        kr = n;
    }
    ksr = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                if fromqr {
                    'l30: {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (kl + 1), -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (h[(i, (i - 1))] == zero) {
                                    break 'l30;
                                }

                                i += st_;
                            }
                        }
                    }

                    kl = i;
                    if (k > kr) {
                        'l50: {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (k, (n - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    if (h[((i + 1), i)] == zero) {
                                        break 'l50;
                                    }

                                    i += st_;
                                }
                            }
                        }

                        kr = i;
                    }
                }
                if (kl != kln) {
                    kln = kl;
                    hnorm = {
                        let w2_ld = (ldh).max(1);
                        let w2_ = mwin(
                            h,
                            (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((h.len() as i32
                                    - (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((kr - kl) + 1)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, w4_n);
                        let w4_o = w4_.clone();
                        let r_ = slanhs(Norm::Inf, ((kr - kl) + 1), &w2_, ldh, &mut w4_);
                        vput_(work, 0, w4_n, &w4_, &w4_o);
                        r_
                    };
                    if {
                        let r_ = sisnan(hnorm);
                        r_
                    } {
                        info = -(6);
                        {
                            return Ok((m, info));
                        }
                    } else if (hnorm > zero) {
                        eps3 = (hnorm * ulp);
                    } else {
                        eps3 = smlnum;
                    }
                }
                wkr = wr[k];
                wki = wi[k];
                'l60: loop {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), kl, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (select[((i) - 1) as usize]
                                && (((wr[i] - wkr).abs() + (wi[i] - wki).abs()) < eps3))
                            {
                                wkr = (wkr + eps3);
                                continue 'l60;
                            }

                            i += st_;
                        }
                    }
                    break 'l60;
                }
                wr[k] = wkr;
                pair = (wki != zero);
                if pair {
                    ksi = (ksr + 1);
                } else {
                    ksi = ksr;
                }
                if leftv {
                    {
                        let h__off = (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32));
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let vr__off = (kl - 1 + (ksr - 1) * (vl.get_shape()[0] as i32));
                        let mut vr_ = vwin(vl, vr__off, vl.len() as i32 - vr__off);
                        let vr__o = vr_.clone();
                        let vi__off = (kl - 1 + (ksi - 1) * (vl.get_shape()[0] as i32));
                        let mut vi_ = vwin(vl, vi__off, vl.len() as i32 - vi__off);
                        let vi__o = vi_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let wk__off = ((((n * n) + n) + 1) - 1);
                        let mut wk_ = vwin(work, wk__off, work.len() as i32 - wk__off);
                        let wk__o = wk_.clone();
                        iinfo = slaein(
                            false,
                            noinit,
                            ((n - kl) + 1) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wkr,
                            wki,
                            vr_.get_data_mut(),
                            vi_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            wk_.get_data_mut(),
                            eps3,
                            smlnum,
                            bignum,
                        );
                        vput_(vl, vr__off, vl.len() as i32 - vr__off, &vr_, &vr__o);
                        vput_(vl, vi__off, vl.len() as i32 - vi__off, &vi_, &vi__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(work, wk__off, work.len() as i32 - wk__off, &wk_, &wk__o);
                    }
                    if (iinfo > 0) {
                        if pair {
                            info = (info + 2);
                        } else {
                            info = (info + 1);
                        }
                        ifaill[ksr] = k;
                        ifaill[ksi] = k;
                    } else {
                        ifaill[ksr] = 0;
                        ifaill[ksi] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vl[(i, ksr)] = zero;

                            i += st_;
                        }
                    }
                    if pair {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vl[(i, ksi)] = zero;

                                i += st_;
                            }
                        }
                    }
                }
                if rightv {
                    {
                        let h__off = 0;
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let vr__off = (1 - 1 + (ksr - 1) * (vr.get_shape()[0] as i32));
                        let mut vr_ = vwin(vr, vr__off, vr.len() as i32 - vr__off);
                        let vr__o = vr_.clone();
                        let vi__off = (1 - 1 + (ksi - 1) * (vr.get_shape()[0] as i32));
                        let mut vi_ = vwin(vr, vi__off, vr.len() as i32 - vi__off);
                        let vi__o = vi_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let wk__off = ((((n * n) + n) + 1) - 1);
                        let mut wk_ = vwin(work, wk__off, work.len() as i32 - wk__off);
                        let wk__o = wk_.clone();
                        iinfo = slaein(
                            true,
                            noinit,
                            (kr) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wkr,
                            wki,
                            vr_.get_data_mut(),
                            vi_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            wk_.get_data_mut(),
                            eps3,
                            smlnum,
                            bignum,
                        );
                        vput_(vr, vr__off, vr.len() as i32 - vr__off, &vr_, &vr__o);
                        vput_(vr, vi__off, vr.len() as i32 - vi__off, &vi_, &vi__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(work, wk__off, work.len() as i32 - wk__off, &wk_, &wk__o);
                    }
                    if (iinfo > 0) {
                        if pair {
                            info = (info + 2);
                        } else {
                            info = (info + 1);
                        }
                        ifailr[ksr] = k;
                        ifailr[ksi] = k;
                    } else {
                        ifailr[ksr] = 0;
                        ifailr[ksi] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vr[(i, ksr)] = zero;

                            i += st_;
                        }
                    }
                    if pair {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vr[(i, ksi)] = zero;

                                i += st_;
                            }
                        }
                    }
                }
                if pair {
                    ksr = (ksr + 2);
                } else {
                    ksr = (ksr + 1);
                }
            }

            k += st_;
        }
    }
    {
        return Ok((m, info));
    }

    Ok((m, info))
}

/// Real Double Precision implementation of `dhsein`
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
pub fn dhsein(
    side: EigSide,
    eigsrc: bool,
    initv: bool,
    select: &mut [bool],
    n: i32,
    h: &Fa<f64>,
    ldh: i32,
    mut wr: &mut Fa<f64>,
    wi: &Fa<f64>,
    mut vl: &mut Fa<f64>,
    ldvl: i32,
    mut vr: &mut Fa<f64>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<f64>,
    mut ifaill: &mut Fa<i32>,
    mut ifailr: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut bothv: bool = false;
    let mut fromqr: bool = false;
    let mut leftv: bool = false;
    let mut noinit: bool = false;
    let mut pair: bool = false;
    let mut rightv: bool = false;
    let mut i: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut k: i32 = 0;
    let mut kl: i32 = 0;
    let mut kln: i32 = 0;
    let mut kr: i32 = 0;
    let mut ksi: i32 = 0;
    let mut ksr: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut bignum: f64 = zero;
    let mut eps3: f64 = zero;
    let mut hnorm: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    let mut wki: f64 = zero;
    let mut wkr: f64 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    fromqr = eigsrc;
    noinit = !initv;
    m = 0;
    pair = false;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if pair {
                pair = false;
                select[((k) - 1) as usize] = false;
            } else {
                if (wi[k] == zero) {
                    if select[((k) - 1) as usize] {
                        m = (m + 1);
                    }
                } else {
                    pair = true;
                    if (select[((k) - 1) as usize] || select[((k + 1) - 1) as usize]) {
                        select[((k) - 1) as usize] = true;
                        m = (m + 2);
                    }
                }
            }

            k += st_;
        }
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if (!(fromqr) && !(!eigsrc)) {
        info = -(2);
    } else if (!(noinit) && !(initv)) {
        info = -(3);
    } else if (n < 0) {
        info = -(5);
    } else if (ldh < imax(1, n)) {
        info = -(7);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(11);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(13);
    } else if (mm < m) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    }
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    unfl = dlamch(MachineParam::SafeMin);
    ulp = dlamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    bignum = ((one - ulp) / smlnum);
    ldwork = (n + 1);
    kl = 1;
    kln = 0;
    if fromqr {
        kr = 0;
    } else {
        kr = n;
    }
    ksr = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                if fromqr {
                    'l30: {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (kl + 1), -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (h[(i, (i - 1))] == zero) {
                                    break 'l30;
                                }

                                i += st_;
                            }
                        }
                    }

                    kl = i;
                    if (k > kr) {
                        'l50: {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (k, (n - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    if (h[((i + 1), i)] == zero) {
                                        break 'l50;
                                    }

                                    i += st_;
                                }
                            }
                        }

                        kr = i;
                    }
                }
                if (kl != kln) {
                    kln = kl;
                    hnorm = {
                        let w2_ld = (ldh).max(1);
                        let w2_ = mwin(
                            h,
                            (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((h.len() as i32
                                    - (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((kr - kl) + 1)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dlanhs(Norm::Inf, ((kr - kl) + 1), &w2_, ldh, &mut w4_);
                        vput_(work, 0, w4_n, &w4_, &w4_o);
                        r_
                    };
                    if {
                        let r_ = disnan(hnorm);
                        r_
                    } {
                        info = -(6);
                        {
                            return Ok((m, info));
                        }
                    } else if (hnorm > zero) {
                        eps3 = (hnorm * ulp);
                    } else {
                        eps3 = smlnum;
                    }
                }
                wkr = wr[k];
                wki = wi[k];
                'l60: loop {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), kl, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (select[((i) - 1) as usize]
                                && (((wr[i] - wkr).abs() + (wi[i] - wki).abs()) < eps3))
                            {
                                wkr = (wkr + eps3);
                                continue 'l60;
                            }

                            i += st_;
                        }
                    }
                    break 'l60;
                }
                wr[k] = wkr;
                pair = (wki != zero);
                if pair {
                    ksi = (ksr + 1);
                } else {
                    ksi = ksr;
                }
                if leftv {
                    {
                        let h__off = (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32));
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let vr__off = (kl - 1 + (ksr - 1) * (vl.get_shape()[0] as i32));
                        let mut vr_ = vwin(vl, vr__off, vl.len() as i32 - vr__off);
                        let vr__o = vr_.clone();
                        let vi__off = (kl - 1 + (ksi - 1) * (vl.get_shape()[0] as i32));
                        let mut vi_ = vwin(vl, vi__off, vl.len() as i32 - vi__off);
                        let vi__o = vi_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let wk__off = ((((n * n) + n) + 1) - 1);
                        let mut wk_ = vwin(work, wk__off, work.len() as i32 - wk__off);
                        let wk__o = wk_.clone();
                        iinfo = dlaein(
                            false,
                            noinit,
                            ((n - kl) + 1) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wkr,
                            wki,
                            vr_.get_data_mut(),
                            vi_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            wk_.get_data_mut(),
                            eps3,
                            smlnum,
                            bignum,
                        );
                        vput_(vl, vr__off, vl.len() as i32 - vr__off, &vr_, &vr__o);
                        vput_(vl, vi__off, vl.len() as i32 - vi__off, &vi_, &vi__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(work, wk__off, work.len() as i32 - wk__off, &wk_, &wk__o);
                    }
                    if (iinfo > 0) {
                        if pair {
                            info = (info + 2);
                        } else {
                            info = (info + 1);
                        }
                        ifaill[ksr] = k;
                        ifaill[ksi] = k;
                    } else {
                        ifaill[ksr] = 0;
                        ifaill[ksi] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vl[(i, ksr)] = zero;

                            i += st_;
                        }
                    }
                    if pair {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vl[(i, ksi)] = zero;

                                i += st_;
                            }
                        }
                    }
                }
                if rightv {
                    {
                        let h__off = 0;
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let vr__off = (1 - 1 + (ksr - 1) * (vr.get_shape()[0] as i32));
                        let mut vr_ = vwin(vr, vr__off, vr.len() as i32 - vr__off);
                        let vr__o = vr_.clone();
                        let vi__off = (1 - 1 + (ksi - 1) * (vr.get_shape()[0] as i32));
                        let mut vi_ = vwin(vr, vi__off, vr.len() as i32 - vi__off);
                        let vi__o = vi_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let wk__off = ((((n * n) + n) + 1) - 1);
                        let mut wk_ = vwin(work, wk__off, work.len() as i32 - wk__off);
                        let wk__o = wk_.clone();
                        iinfo = dlaein(
                            true,
                            noinit,
                            (kr) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wkr,
                            wki,
                            vr_.get_data_mut(),
                            vi_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            wk_.get_data_mut(),
                            eps3,
                            smlnum,
                            bignum,
                        );
                        vput_(vr, vr__off, vr.len() as i32 - vr__off, &vr_, &vr__o);
                        vput_(vr, vi__off, vr.len() as i32 - vi__off, &vi_, &vi__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(work, wk__off, work.len() as i32 - wk__off, &wk_, &wk__o);
                    }
                    if (iinfo > 0) {
                        if pair {
                            info = (info + 2);
                        } else {
                            info = (info + 1);
                        }
                        ifailr[ksr] = k;
                        ifailr[ksi] = k;
                    } else {
                        ifailr[ksr] = 0;
                        ifailr[ksi] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vr[(i, ksr)] = zero;

                            i += st_;
                        }
                    }
                    if pair {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                vr[(i, ksi)] = zero;

                                i += st_;
                            }
                        }
                    }
                }
                if pair {
                    ksr = (ksr + 2);
                } else {
                    ksr = (ksr + 1);
                }
            }

            k += st_;
        }
    }
    {
        return Ok((m, info));
    }

    Ok((m, info))
}

/// Complex Single Precision implementation of `chsein`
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
pub fn chsein(
    side: EigSide,
    eigsrc: bool,
    initv: bool,
    select: &[bool],
    n: i32,
    h: &Fa<Complex<f32>>,
    ldh: i32,
    mut w: &mut Fa<Complex<f32>>,
    mut vl: &mut Fa<Complex<f32>>,
    ldvl: i32,
    mut vr: &mut Fa<Complex<f32>>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
    mut ifaill: &mut Fa<i32>,
    mut ifailr: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut bothv: bool = false;
    let mut fromqr: bool = false;
    let mut leftv: bool = false;
    let mut noinit: bool = false;
    let mut rightv: bool = false;
    let mut i: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut k: i32 = 0;
    let mut kl: i32 = 0;
    let mut kln: i32 = 0;
    let mut kr: i32 = 0;
    let mut ks: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut eps3: f32 = zero;
    let mut hnorm: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut ulp: f32 = zero;
    let mut unfl: f32 = zero;
    let mut cdum: Complex<f32> = czero;
    let mut wk: Complex<f32> = czero;
    let mut cabs1: f32 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    fromqr = eigsrc;
    noinit = !initv;
    m = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                m = (m + 1);
            }

            k += st_;
        }
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if (!(fromqr) && !(!eigsrc)) {
        info = -(2);
    } else if (!(noinit) && !(initv)) {
        info = -(3);
    } else if (n < 0) {
        info = -(5);
    } else if (ldh < imax(1, n)) {
        info = -(7);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(10);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(12);
    } else if (mm < m) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    }
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    unfl = slamch(MachineParam::SafeMin);
    ulp = slamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    ldwork = n;
    kl = 1;
    kln = 0;
    if fromqr {
        kr = 0;
    } else {
        kr = n;
    }
    ks = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                if fromqr {
                    'l30: {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (kl + 1), -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (h[(i, (i - 1))] == T::from_real(zero)) {
                                    break 'l30;
                                }

                                i += st_;
                            }
                        }
                    }

                    kl = i;
                    if (k > kr) {
                        'l50: {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (k, (n - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    if (h[((i + 1), i)] == T::from_real(zero)) {
                                        break 'l50;
                                    }

                                    i += st_;
                                }
                            }
                        }

                        kr = i;
                    }
                }
                if (kl != kln) {
                    kln = kl;
                    hnorm = {
                        let w2_ld = (ldh).max(1);
                        let w2_ = mwin(
                            h,
                            (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((h.len() as i32
                                    - (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((kr - kl) + 1)),
                            ),
                        );
                        let w4_n = (rwork.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(rwork, 0, w4_n);
                        let w4_o = w4_.clone();
                        let r_ = clanhs(Norm::Inf, ((kr - kl) + 1), &w2_, ldh, &mut w4_);
                        vput_(rwork, 0, w4_n, &w4_, &w4_o);
                        r_
                    };
                    if {
                        let r_ = sisnan(hnorm);
                        r_
                    } {
                        info = -(6);
                        {
                            return Ok((m, info));
                        }
                    } else if (hnorm > zero) {
                        eps3 = (hnorm * ulp);
                    } else {
                        eps3 = smlnum;
                    }
                }
                wk = w[k];
                'l60: loop {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), kl, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (select[((i) - 1) as usize] && ((w[i] - wk).abs1() < eps3)) {
                                wk = (wk + T::from_real(eps3));
                                continue 'l60;
                            }

                            i += st_;
                        }
                    }
                    break 'l60;
                }
                w[k] = wk;
                if leftv {
                    {
                        let h__off = (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32));
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let v__off = (kl - 1 + (ks - 1) * (vl.get_shape()[0] as i32));
                        let mut v_ = vwin(vl, v__off, vl.len() as i32 - v__off);
                        let v__o = v_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let rw__off = 0;
                        let mut rw_ = vwin(rwork, rw__off, rwork.len() as i32 - rw__off);
                        let rw__o = rw_.clone();
                        iinfo = claein(
                            false,
                            noinit,
                            ((n - kl) + 1) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wk,
                            v_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            rw_.get_data_mut(),
                            eps3,
                            smlnum,
                        );
                        vput_(vl, v__off, vl.len() as i32 - v__off, &v_, &v__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(rwork, rw__off, rwork.len() as i32 - rw__off, &rw_, &rw__o);
                    }
                    if (iinfo > 0) {
                        info = (info + 1);
                        ifaill[ks] = k;
                    } else {
                        ifaill[ks] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vl[(i, ks)] = T::from_real(zero);

                            i += st_;
                        }
                    }
                }
                if rightv {
                    {
                        let h__off = 0;
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let v__off = (1 - 1 + (ks - 1) * (vr.get_shape()[0] as i32));
                        let mut v_ = vwin(vr, v__off, vr.len() as i32 - v__off);
                        let v__o = v_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let rw__off = 0;
                        let mut rw_ = vwin(rwork, rw__off, rwork.len() as i32 - rw__off);
                        let rw__o = rw_.clone();
                        iinfo = claein(
                            true,
                            noinit,
                            (kr) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wk,
                            v_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            rw_.get_data_mut(),
                            eps3,
                            smlnum,
                        );
                        vput_(vr, v__off, vr.len() as i32 - v__off, &v_, &v__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(rwork, rw__off, rwork.len() as i32 - rw__off, &rw_, &rw__o);
                    }
                    if (iinfo > 0) {
                        info = (info + 1);
                        ifailr[ks] = k;
                    } else {
                        ifailr[ks] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vr[(i, ks)] = T::from_real(zero);

                            i += st_;
                        }
                    }
                }
                ks = (ks + 1);
            }

            k += st_;
        }
    }
    {
        return Ok((m, info));
    }

    Ok((m, info))
}

/// Complex Double Precision implementation of `zhsein`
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
pub fn zhsein(
    side: EigSide,
    eigsrc: bool,
    initv: bool,
    select: &[bool],
    n: i32,
    h: &Fa<Complex<f64>>,
    ldh: i32,
    mut w: &mut Fa<Complex<f64>>,
    mut vl: &mut Fa<Complex<f64>>,
    ldvl: i32,
    mut vr: &mut Fa<Complex<f64>>,
    ldvr: i32,
    mm: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
    mut ifaill: &mut Fa<i32>,
    mut ifailr: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut m: i32 = 0;
    let mut bothv: bool = false;
    let mut fromqr: bool = false;
    let mut leftv: bool = false;
    let mut noinit: bool = false;
    let mut rightv: bool = false;
    let mut i: i32 = 0;
    let mut iinfo: i32 = 0;
    let mut k: i32 = 0;
    let mut kl: i32 = 0;
    let mut kln: i32 = 0;
    let mut kr: i32 = 0;
    let mut ks: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut eps3: f64 = zero;
    let mut hnorm: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut ulp: f64 = zero;
    let mut unfl: f64 = zero;
    let mut cdum: Complex<f64> = czero;
    let mut wk: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    bothv = (side == EigSide::Both);
    rightv = ((side == EigSide::Right) || bothv);
    leftv = ((side == EigSide::Left) || bothv);
    fromqr = eigsrc;
    noinit = !initv;
    m = 0;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                m = (m + 1);
            }

            k += st_;
        }
    }
    info = 0;
    if (!(rightv) && !(leftv)) {
        info = -(1);
    } else if (!(fromqr) && !(!eigsrc)) {
        info = -(2);
    } else if (!(noinit) && !(initv)) {
        info = -(3);
    } else if (n < 0) {
        info = -(5);
    } else if (ldh < imax(1, n)) {
        info = -(7);
    } else if ((ldvl < 1) || (leftv && (ldvl < n))) {
        info = -(10);
    } else if ((ldvr < 1) || (rightv && (ldvr < n))) {
        info = -(12);
    } else if (mm < m) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((m, info));
        }
    }
    if (n == 0) {
        {
            return Ok((m, info));
        }
    }
    unfl = dlamch(MachineParam::SafeMin);
    ulp = dlamch(MachineParam::Precision);
    smlnum = (unfl * (fr(n) / ulp));
    ldwork = n;
    kl = 1;
    kln = 0;
    if fromqr {
        kr = 0;
    } else {
        kr = n;
    }
    ks = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        k = lo_;
        while (st_ > 0 && k <= hi_) || (st_ < 0 && k >= hi_) {
            if select[((k) - 1) as usize] {
                if fromqr {
                    'l30: {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (k, (kl + 1), -(1));
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                if (h[(i, (i - 1))] == T::from_real(zero)) {
                                    break 'l30;
                                }

                                i += st_;
                            }
                        }
                    }

                    kl = i;
                    if (k > kr) {
                        'l50: {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (k, (n - 1), 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    if (h[((i + 1), i)] == T::from_real(zero)) {
                                        break 'l50;
                                    }

                                    i += st_;
                                }
                            }
                        }

                        kr = i;
                    }
                }
                if (kl != kln) {
                    kln = kl;
                    hnorm = {
                        let w2_ld = (ldh).max(1);
                        let w2_ = mwin(
                            h,
                            (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((h.len() as i32
                                    - (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((kr - kl) + 1)),
                            ),
                        );
                        let w4_n = (rwork.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(rwork, 0, w4_n);
                        let w4_o = w4_.clone();
                        let r_ = zlanhs(Norm::Inf, ((kr - kl) + 1), &w2_, ldh, &mut w4_);
                        vput_(rwork, 0, w4_n, &w4_, &w4_o);
                        r_
                    };
                    if {
                        let r_ = disnan(hnorm);
                        r_
                    } {
                        info = -(6);
                        {
                            return Ok((m, info));
                        }
                    } else if (hnorm > zero) {
                        eps3 = (hnorm * ulp);
                    } else {
                        eps3 = smlnum;
                    }
                }
                wk = w[k];
                'l60: loop {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((k - 1), kl, -(1));
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            if (select[((i) - 1) as usize] && ((w[i] - wk).abs1() < eps3)) {
                                wk = (wk + T::from_real(eps3));
                                continue 'l60;
                            }

                            i += st_;
                        }
                    }
                    break 'l60;
                }
                w[k] = wk;
                if leftv {
                    {
                        let h__off = (kl - 1 + (kl - 1) * (h.get_shape()[0] as i32));
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let v__off = (kl - 1 + (ks - 1) * (vl.get_shape()[0] as i32));
                        let mut v_ = vwin(vl, v__off, vl.len() as i32 - v__off);
                        let v__o = v_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let rw__off = 0;
                        let mut rw_ = vwin(rwork, rw__off, rwork.len() as i32 - rw__off);
                        let rw__o = rw_.clone();
                        iinfo = zlaein(
                            false,
                            noinit,
                            ((n - kl) + 1) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wk,
                            v_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            rw_.get_data_mut(),
                            eps3,
                            smlnum,
                        );
                        vput_(vl, v__off, vl.len() as i32 - v__off, &v_, &v__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(rwork, rw__off, rwork.len() as i32 - rw__off, &rw_, &rw__o);
                    }
                    if (iinfo > 0) {
                        info = (info + 1);
                        ifaill[ks] = k;
                    } else {
                        ifaill[ks] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, (kl - 1), 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vl[(i, ks)] = T::from_real(zero);

                            i += st_;
                        }
                    }
                }
                if rightv {
                    {
                        let h__off = 0;
                        let mut h_ = vwin(h, h__off, h.len() as i32 - h__off);
                        let v__off = (1 - 1 + (ks - 1) * (vr.get_shape()[0] as i32));
                        let mut v_ = vwin(vr, v__off, vr.len() as i32 - v__off);
                        let v__o = v_.clone();
                        let b__off = 0;
                        let mut b_ = vwin(work, b__off, work.len() as i32 - b__off);
                        let b__o = b_.clone();
                        let rw__off = 0;
                        let mut rw_ = vwin(rwork, rw__off, rwork.len() as i32 - rw__off);
                        let rw__o = rw_.clone();
                        iinfo = zlaein(
                            true,
                            noinit,
                            (kr) as usize,
                            h_.get_data(),
                            (ldh) as usize,
                            wk,
                            v_.get_data_mut(),
                            b_.get_data_mut(),
                            (ldwork) as usize,
                            rw_.get_data_mut(),
                            eps3,
                            smlnum,
                        );
                        vput_(vr, v__off, vr.len() as i32 - v__off, &v_, &v__o);
                        vput_(work, b__off, work.len() as i32 - b__off, &b_, &b__o);
                        vput_(rwork, rw__off, rwork.len() as i32 - rw__off, &rw_, &rw__o);
                    }
                    if (iinfo > 0) {
                        info = (info + 1);
                        ifailr[ks] = k;
                    } else {
                        ifailr[ks] = 0;
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((kr + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            vr[(i, ks)] = T::from_real(zero);

                            i += st_;
                        }
                    }
                }
                ks = (ks + 1);
            }

            k += st_;
        }
    }
    {
        return Ok((m, info));
    }

    Ok((m, info))
}
