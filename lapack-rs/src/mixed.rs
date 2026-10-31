//! Mixed-precision iterative refinement solvers: `dsgesv`, `dsposv`, `zcgesv`, `zcposv`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `dsgesv`/`zcgesv` solve `A*X = B` for a general matrix by LU factorization in single precision followed by iterative refinement in double precision; `dsposv`/`zcposv` do the same for a symmetric (Hermitian) positive definite matrix with Cholesky. When the single precision step does not converge they fall back to a full double precision solve (`iter < 0`).
//!
//! # Arguments
//! The matrices, `ipiv` (general), `work` (`n`-by-`nrhs`, double) and `swork` (single).
//!
//! # Errors
//! The dimension arguments.
//!
//! # Returns
//! `Ok((iter, info))`: the refinement iteration count (negative on fallback) and the factorization `info`.

#![allow(
    redundant_semicolons,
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

use crate::blas::axpy::{daxpy, zaxpy};
use crate::blas::gemm::{dgemm, zgemm};
use crate::blas::iamax::{idamax, izamax};
use crate::blas::symm::{dsymm, zhemm};
use crate::error::{LapackError, Result};
use crate::getrf::{cgetrf, dgetrf, sgetrf, zgetrf};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{dlacpy, zlacpy};
use crate::lag2s::{clag2z, dlag2s, dlat2s, slag2d, zlag2c, zlat2c};
use crate::lamch::MachineParam;
use crate::lamch::dlamch;
use crate::lange::{dlange, zlange};
use crate::lanhe::zlanhe;
use crate::lansy::dlansy;
use crate::options::*;
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};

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

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Double Precision implementation of `dsgesv`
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
pub fn dsgesv(
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut ipiv: &mut Fa<i32>,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut work: &mut Fa<f64>,
    mut swork: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iter: i32 = 0;
    let mut i: i32 = 0;
    let mut iiter: i32 = 0;
    let mut ptsa: i32 = 0;
    let mut ptsx: i32 = 0;
    let mut anrm: f64 = zero;
    let mut cte: f64 = zero;
    let mut eps: f64 = zero;
    let mut rnrm: f64 = zero;
    let mut xnrm: f64 = zero;
    info = 0;
    iter = 0;
    if (n < 0) {
        info = -(1);
    } else if (nrhs < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldb < imax(1, n)) {
        info = -(7);
    } else if (ldx < imax(1, n)) {
        info = -(9);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iter, info));
        }
    }
    if (n == 0) {
        {
            return Ok((iter, info));
        }
    }
    'l40: {
        if !(true) {
            iter = -(1);
            break 'l40;
        }
        anrm = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = dlange(Norm::Inf, n, n, a, lda, &mut w2_);
            vput_(
                work,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        eps = dlamch(MachineParam::Eps);
        cte = (((anrm * eps) * (fr(n)).sqrt()) * one);
        ptsa = 1;
        ptsx = (ptsa + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
            );
            let w2_o = w2_.clone();
            dlag2s(n, nrhs, b, ldb, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            dlag2s(n, n, a, lda, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = sgetrf(n, n, &mut w2_, n, ipiv)?;
            info = r_;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(3);
            break 'l40;
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (n)),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            sgetrs(Trans::NoTranspose, n, nrhs, &w2_, n, ipiv, &mut w4_, n)?;
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            slag2d(n, nrhs, &w2_, n, x, ldx);
            info = 0;
        }
        {
            dlacpy(None, n, nrhs, b, ldb, work, n);
        }
        {
            dgemm(
                Trans::NoTranspose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                lit(-1.0),
                a,
                lda,
                x,
                ldx,
                one,
                work,
                n,
            )?;
        }
        'l10: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    xnrm = (x[(
                        {
                            let w2_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(
                                    x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = idamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs();
                    rnrm = (work[(
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = idamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs();
                    if (rnrm > (xnrm * cte)) {
                        break 'l10;
                    }
                    i += st_;
                }
            }
            iter = 0;
            {
                return Ok((iter, info));
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, 30, 1);
            iiter = lo_;
            while (st_ > 0 && iiter <= hi_) || (st_ < 0 && iiter >= hi_) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                    );
                    let w2_o = w2_.clone();
                    dlag2s(n, nrhs, work, n, &mut w2_, n);
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (info != 0) {
                    iter = -(2);
                    break 'l40;
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsa - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w4_ = mwin(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    sgetrs(Trans::NoTranspose, n, nrhs, &w2_, n, ipiv, &mut w4_, n)?;
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    slag2d(n, nrhs, &w2_, n, work, n);
                    info = 0;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            daxpy(n, one, &w2_, 1, &mut w4_, 1);
                            vput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        i += st_;
                    }
                }
                {
                    dlacpy(None, n, nrhs, b, ldb, work, n);
                }
                {
                    dgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        lit(-1.0),
                        a,
                        lda,
                        x,
                        ldx,
                        one,
                        work,
                        n,
                    )?;
                }
                'l20: {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            xnrm = (x[(
                                {
                                    let w2_ = vwin(
                                        x,
                                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(
                                            x.len() as i32
                                                - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = idamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs();
                            rnrm = (work[(
                                {
                                    let w2_ = vwin(
                                        work,
                                        (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                        i32::min(
                                            work.len() as i32
                                                - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = idamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs();
                            if (rnrm > (xnrm * cte)) {
                                break 'l20;
                            }
                            i += st_;
                        }
                    }
                    iter = iiter;
                    {
                        return Ok((iter, info));
                    }
                }

                iiter += st_;
            }
        }
        iter = (-(30) - 1);
    }

    {
        let r_ = dgetrf(n, n, a, lda, ipiv)?;
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((iter, info));
        }
    }
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dgetrs(Trans::NoTranspose, n, nrhs, a, lda, ipiv, x, ldx)?;
        info = 0;
    }
    {
        return Ok((iter, info));
    }

    Ok((iter, info))
}

/// Real Double Precision implementation of `dsposv`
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
pub fn dsposv(
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut work: &mut Fa<f64>,
    mut swork: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iter: i32 = 0;
    let mut i: i32 = 0;
    let mut iiter: i32 = 0;
    let mut ptsa: i32 = 0;
    let mut ptsx: i32 = 0;
    let mut anrm: f64 = zero;
    let mut cte: f64 = zero;
    let mut eps: f64 = zero;
    let mut rnrm: f64 = zero;
    let mut xnrm: f64 = zero;
    info = 0;
    iter = 0;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, n)) {
        info = -(5);
    } else if (ldb < imax(1, n)) {
        info = -(7);
    } else if (ldx < imax(1, n)) {
        info = -(9);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iter, info));
        }
    }
    if (n == 0) {
        {
            return Ok((iter, info));
        }
    }
    'l40: {
        if !(true) {
            iter = -(1);
            break 'l40;
        }
        anrm = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = dlansy(Norm::Inf, uplo, n, a, lda, &mut w2_);
            vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
        eps = dlamch(MachineParam::Eps);
        cte = (((anrm * eps) * (fr(n)).sqrt()) * one);
        ptsa = 1;
        ptsx = (ptsa + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
            );
            let w2_o = w2_.clone();
            dlag2s(n, nrhs, b, ldb, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            dlat2s(uplo, n, a, lda, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = spotrf(uplo, n, &mut w2_, n)?;
            info = r_;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(3);
            break 'l40;
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (n)),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            spotrs(uplo, n, nrhs, &w2_, n, &mut w4_, n)?;
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            slag2d(n, nrhs, &w2_, n, x, ldx);
            info = 0;
        }
        {
            dlacpy(None, n, nrhs, b, ldb, work, n);
        }
        {
            dsymm(
                Side::Left,
                uplo,
                n,
                nrhs,
                lit(-1.0),
                a,
                lda,
                x,
                ldx,
                one,
                work,
                n,
            )?;
        }
        'l10: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    xnrm = (x[(
                        {
                            let w2_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(
                                    x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = idamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs();
                    rnrm = (work[(
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = idamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs();
                    if (rnrm > (xnrm * cte)) {
                        break 'l10;
                    }
                    i += st_;
                }
            }
            iter = 0;
            {
                return Ok((iter, info));
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, 30, 1);
            iiter = lo_;
            while (st_ > 0 && iiter <= hi_) || (st_ < 0 && iiter >= hi_) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                    );
                    let w2_o = w2_.clone();
                    dlag2s(n, nrhs, work, n, &mut w2_, n);
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (info != 0) {
                    iter = -(2);
                    break 'l40;
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsa - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w4_ = mwin(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    spotrs(uplo, n, nrhs, &w2_, n, &mut w4_, n)?;
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    slag2d(n, nrhs, &w2_, n, work, n);
                    info = 0;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            daxpy(n, one, &w2_, 1, &mut w4_, 1);
                            vput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        i += st_;
                    }
                }
                {
                    dlacpy(None, n, nrhs, b, ldb, work, n);
                }
                {
                    dsymm(
                        Side::Left,
                        uplo,
                        n,
                        nrhs,
                        lit(-1.0),
                        a,
                        lda,
                        x,
                        ldx,
                        one,
                        work,
                        n,
                    )?;
                }
                'l20: {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            xnrm = (x[(
                                {
                                    let w2_ = vwin(
                                        x,
                                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(
                                            x.len() as i32
                                                - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = idamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs();
                            rnrm = (work[(
                                {
                                    let w2_ = vwin(
                                        work,
                                        (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                        i32::min(
                                            work.len() as i32
                                                - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = idamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs();
                            if (rnrm > (xnrm * cte)) {
                                break 'l20;
                            }
                            i += st_;
                        }
                    }
                    iter = iiter;
                    {
                        return Ok((iter, info));
                    }
                }

                iiter += st_;
            }
        }
        iter = (-(30) - 1);
    }

    {
        let r_ = dpotrf(uplo, n, a, lda)?;
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((iter, info));
        }
    }
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dpotrs(uplo, n, nrhs, a, lda, x, ldx)?;
        info = 0;
    }
    {
        return Ok((iter, info));
    }

    Ok((iter, info))
}

/// Complex Double Precision implementation of `zcgesv`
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
pub fn zcgesv(
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut ipiv: &mut Fa<i32>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut swork: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iter: i32 = 0;
    let mut i: i32 = 0;
    let mut iiter: i32 = 0;
    let mut ptsa: i32 = 0;
    let mut ptsx: i32 = 0;
    let mut anrm: f64 = zero;
    let mut cte: f64 = zero;
    let mut eps: f64 = zero;
    let mut rnrm: f64 = zero;
    let mut xnrm: f64 = zero;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    info = 0;
    iter = 0;
    if (n < 0) {
        info = -(1);
    } else if (nrhs < 0) {
        info = -(2);
    } else if (lda < imax(1, n)) {
        info = -(4);
    } else if (ldb < imax(1, n)) {
        info = -(7);
    } else if (ldx < imax(1, n)) {
        info = -(9);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iter, info));
        }
    }
    if (n == 0) {
        {
            return Ok((iter, info));
        }
    }
    'l40: {
        if !(true) {
            iter = -(1);
            break 'l40;
        }
        anrm = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
            let w2_o = w2_.clone();
            let r_ = zlange(Norm::Inf, n, n, a, lda, &mut w2_);
            vput_(
                rwork,
                0,
                i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        eps = dlamch(MachineParam::Eps);
        cte = (((anrm * eps) * (fr(n)).sqrt()) * one);
        ptsa = 1;
        ptsx = (ptsa + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
            );
            let w2_o = w2_.clone();
            zlag2c(n, nrhs, b, ldb, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            zlag2c(n, n, a, lda, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = cgetrf(n, n, &mut w2_, n, ipiv)?;
            info = r_;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(3);
            break 'l40;
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (n)),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            cgetrs(Trans::NoTranspose, n, nrhs, &w2_, n, ipiv, &mut w4_, n)?;
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            clag2z(n, nrhs, &w2_, n, x, ldx);
            info = 0;
        }
        {
            zlacpy(None, n, nrhs, b, ldb, work, n);
        }
        {
            zgemm(
                Trans::NoTranspose,
                Trans::NoTranspose,
                n,
                nrhs,
                n,
                T::new(lit(-1.0), lit(0.0)),
                a,
                lda,
                x,
                ldx,
                T::from_real(one),
                work,
                n,
            )?;
        }
        'l10: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    xnrm = (x[(
                        {
                            let w2_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(
                                    x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs1();
                    rnrm = (work[(
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs1();
                    if (rnrm > (xnrm * cte)) {
                        break 'l10;
                    }
                    i += st_;
                }
            }
            iter = 0;
            {
                return Ok((iter, info));
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, 30, 1);
            iiter = lo_;
            while (st_ > 0 && iiter <= hi_) || (st_ < 0 && iiter >= hi_) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                    );
                    let w2_o = w2_.clone();
                    zlag2c(n, nrhs, work, n, &mut w2_, n);
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (info != 0) {
                    iter = -(2);
                    break 'l40;
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsa - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w4_ = mwin(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    cgetrs(Trans::NoTranspose, n, nrhs, &w2_, n, ipiv, &mut w4_, n)?;
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    clag2z(n, nrhs, &w2_, n, work, n);
                    info = 0;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            zaxpy(n, T::from_real(one), &w2_, 1, &mut w4_, 1);
                            vput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        i += st_;
                    }
                }
                {
                    zlacpy(None, n, nrhs, b, ldb, work, n);
                }
                {
                    zgemm(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        T::new(lit(-1.0), lit(0.0)),
                        a,
                        lda,
                        x,
                        ldx,
                        T::from_real(one),
                        work,
                        n,
                    )?;
                }
                'l20: {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            xnrm = (x[(
                                {
                                    let w2_ = vwin(
                                        x,
                                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(
                                            x.len() as i32
                                                - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = izamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs1();
                            rnrm = (work[(
                                {
                                    let w2_ = vwin(
                                        work,
                                        (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                        i32::min(
                                            work.len() as i32
                                                - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = izamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs1();
                            if (rnrm > (xnrm * cte)) {
                                break 'l20;
                            }
                            i += st_;
                        }
                    }
                    iter = iiter;
                    {
                        return Ok((iter, info));
                    }
                }

                iiter += st_;
            }
        }
        iter = (-(30) - 1);
    }

    {
        let r_ = zgetrf(n, n, a, lda, ipiv)?;
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((iter, info));
        }
    }
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zgetrs(Trans::NoTranspose, n, nrhs, a, lda, ipiv, x, ldx)?;
        info = 0;
    }
    {
        return Ok((iter, info));
    }

    Ok((iter, info))
}

/// Complex Double Precision implementation of `zcposv`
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
pub fn zcposv(
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut swork: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut iter: i32 = 0;
    let mut i: i32 = 0;
    let mut iiter: i32 = 0;
    let mut ptsa: i32 = 0;
    let mut ptsx: i32 = 0;
    let mut anrm: f64 = zero;
    let mut cte: f64 = zero;
    let mut eps: f64 = zero;
    let mut rnrm: f64 = zero;
    let mut xnrm: f64 = zero;
    let mut zdum: Complex<f64> = czero;
    let mut cabs1: f64 = zero;
    info = 0;
    iter = 0;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, n)) {
        info = -(5);
    } else if (ldb < imax(1, n)) {
        info = -(7);
    } else if (ldx < imax(1, n)) {
        info = -(9);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iter, info));
        }
    }
    if (n == 0) {
        {
            return Ok((iter, info));
        }
    }
    'l40: {
        if !(true) {
            iter = -(1);
            break 'l40;
        }
        anrm = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = zlanhe(Norm::Inf, uplo, n, a, lda, &mut w2_);
            vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
            r_
        };
        eps = dlamch(MachineParam::Eps);
        cte = (((anrm * eps) * (fr(n)).sqrt()) * one);
        ptsa = 1;
        ptsx = (ptsa + (n * n));
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
            );
            let w2_o = w2_.clone();
            zlag2c(n, nrhs, b, ldb, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (nrhs))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            zlat2c(uplo, n, a, lda, &mut w2_, n);
            info = 0;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(2);
            break 'l40;
        }
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsa - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w2_ = mwin(swork, (ptsa - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let r_ = cpotrf(uplo, n, &mut w2_, n)?;
            info = r_;
            mput_(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
        if (info != 0) {
            iter = -(3);
            break 'l40;
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsa - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (n)),
                ),
            );
            let (w4_ld, w4_c) = (
                (n).max(1),
                (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );
            let mut w4_ = mwin(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
            );
            let w4_o = w4_.clone();
            cpotrs(uplo, n, nrhs, &w2_, n, &mut w4_, n)?;
            info = 0;
            mput_(
                swork,
                (ptsx - 1),
                w4_ld,
                i32::min(w4_c, i32::max(1, (nrhs))),
                &w4_,
                &w4_o,
            );
        }
        {
            let w2_ld = (n).max(1);
            let w2_ = mwin(
                swork,
                (ptsx - 1),
                w2_ld,
                i32::min(
                    ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                    i32::max(1, (nrhs)),
                ),
            );
            clag2z(n, nrhs, &w2_, n, x, ldx);
            info = 0;
        }
        {
            zlacpy(None, n, nrhs, b, ldb, work, n);
        }
        {
            zhemm(
                Side::Left,
                uplo,
                n,
                nrhs,
                T::new(lit(-1.0), lit(0.0)),
                a,
                lda,
                x,
                ldx,
                T::from_real(one),
                work,
                n,
            )?;
        }
        'l10: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    xnrm = (x[(
                        {
                            let w2_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(
                                    x.len() as i32 - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs1();
                    rnrm = (work[(
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let r_ = izamax(n, &w2_, 1);
                            r_
                        },
                        i,
                    )])
                        .abs1();
                    if (rnrm > (xnrm * cte)) {
                        break 'l10;
                    }
                    i += st_;
                }
            }
            iter = 0;
            {
                return Ok((iter, info));
            }
        }

        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, 30, 1);
            iiter = lo_;
            while (st_ > 0 && iiter <= hi_) || (st_ < 0 && iiter >= hi_) {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                    );
                    let w2_o = w2_.clone();
                    zlag2c(n, nrhs, work, n, &mut w2_, n);
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                if (info != 0) {
                    iter = -(2);
                    break 'l40;
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsa - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsa - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (n)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (n).max(1),
                        (((swork.len() as i32 - (ptsx - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                            .max(1),
                    );
                    let mut w4_ = mwin(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    cpotrs(uplo, n, nrhs, &w2_, n, &mut w4_, n)?;
                    info = 0;
                    mput_(
                        swork,
                        (ptsx - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        swork,
                        (ptsx - 1),
                        w2_ld,
                        i32::min(
                            ((swork.len() as i32 - (ptsx - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    clag2z(n, nrhs, &w2_, n, work, n);
                    info = 0;
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                i32::min(
                                    work.len() as i32
                                        - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            zaxpy(n, T::from_real(one), &w2_, 1, &mut w4_, 1);
                            vput_(
                                x,
                                (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        i += st_;
                    }
                }
                {
                    zlacpy(None, n, nrhs, b, ldb, work, n);
                }
                {
                    zhemm(
                        Side::Left,
                        uplo,
                        n,
                        nrhs,
                        T::new(lit(-1.0), lit(0.0)),
                        a,
                        lda,
                        x,
                        ldx,
                        T::from_real(one),
                        work,
                        n,
                    )?;
                }
                'l20: {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            xnrm = (x[(
                                {
                                    let w2_ = vwin(
                                        x,
                                        (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                        i32::min(
                                            x.len() as i32
                                                - (1 - 1 + (i - 1) * (x.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = izamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs1();
                            rnrm = (work[(
                                {
                                    let w2_ = vwin(
                                        work,
                                        (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                        i32::min(
                                            work.len() as i32
                                                - (1 - 1 + (i - 1) * (work.get_shape()[0] as i32)),
                                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                        ),
                                    );
                                    let r_ = izamax(n, &w2_, 1);
                                    r_
                                },
                                i,
                            )])
                                .abs1();
                            if (rnrm > (xnrm * cte)) {
                                break 'l20;
                            }
                            i += st_;
                        }
                    }
                    iter = iiter;
                    {
                        return Ok((iter, info));
                    }
                }

                iiter += st_;
            }
        }
        iter = (-(30) - 1);
    }

    {
        let r_ = zpotrf(uplo, n, a, lda)?;
        info = r_;
    }
    if (info != 0) {
        {
            return Ok((iter, info));
        }
    }
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zpotrs(uplo, n, nrhs, a, lda, x, ldx)?;
        info = 0;
    }
    {
        return Ok((iter, info));
    }

    Ok((iter, info))
}
