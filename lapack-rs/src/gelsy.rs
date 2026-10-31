//! Minimum-norm least squares by complete orthogonal factorization: `gelsy`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the minimum-norm solution to `min ||A*X - B||` using a complete orthogonal factorization of `A` (QR with column pivoting followed by an RZ factorization).
//!
//! # Arguments
//! The matrices, `jpvt`, `rcond` and `work` (whose length is `lwork`).
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `Ok(rank)`, the effective rank of `A`.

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

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::lsame::lsame;
use crate::blas::trsm::{ctrsm, dtrsm, strsm, ztrsm};
use crate::error::{LapackError, Result};
use crate::geqp3::{cgeqp3, dgeqp3, sgeqp3, zgeqp3};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::laic1::{claic1, zlaic1};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::lasmall::{dlaic1, slaic1};
use crate::options::*;
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::ormrz::{cunmrz, dormrz, sormrz, zunmrz};
use crate::roundup_lwork::sroundup_lwork;
use crate::tzrzf::{ctzrzf, dtzrzf, stzrzf, ztzrzf};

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

/// Real Single Precision implementation of `sgelsy`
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
pub fn sgelsy(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut jpvt: &mut Fa<i32>,
    rcond: f32,
    mut work: &mut Fa<f32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut rank: i32 = 0;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ismax: i32 = 0;
    let mut ismin: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkmin: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut nb: i32 = 0;
    let mut nb1: i32 = 0;
    let mut nb2: i32 = 0;
    let mut nb3: i32 = 0;
    let mut nb4: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut c1: f32 = zero;
    let mut c2: f32 = zero;
    let mut s1: f32 = zero;
    let mut s2: f32 = zero;
    let mut smax: f32 = zero;
    let mut smaxpr: f32 = zero;
    let mut smin: f32 = zero;
    let mut sminpr: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut wsize: f32 = zero;
    lwork = work.len() as i32;
    mn = imin(m, n);
    ismin = (mn + 1);
    ismax = ((2 * mn) + 1);
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(7);
    }
    if (info == 0) {
        if ((mn == 0) || (nrhs == 0)) {
            lwkmin = 1;
            lwkopt = 1;
        } else {
            nb1 = ilaenv(1, "SGEQRF", " ", m, n, -(1), -(1));
            nb2 = ilaenv(1, "STZRZF", " ", m, n, -(1), -(1));
            nb3 = ilaenv(1, "SORMQR", " ", m, n, nrhs, -(1));
            nb4 = ilaenv(1, "SORMRZ", " ", m, n, nrhs, -(1));
            nb = imax(imax(imax(nb1, nb2), nb3), nb4);
            lwkmin = (mn + imax(imax((2 * mn), (n + 1)), (mn + nrhs)));
            lwkopt = imax(
                imax(lwkmin, ((mn + (2 * n)) + (nb * (n + 1)))),
                ((2 * mn) + (nb * nrhs)),
            );
        }
        work[1_i32] = {
            let r_ = sroundup_lwork(lwkopt);
            r_
        };
        if ((lwork < lwkmin) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(rank);
        }
    } else if lquery {
        {
            return Ok(rank);
        }
    }
    if ((mn == 0) || (nrhs == 0)) {
        rank = 0;
        {
            return Ok(rank);
        }
    }
    smlnum = (slamch(MachineParam::SafeMin) / slamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iascl = 0;
    'l70: {
        if ((anrm > zero) && (anrm < smlnum)) {
            {
                slascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 1;
        } else if (anrm > bignum) {
            {
                slascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 2;
        } else if (anrm == zero) {
            {
                slaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
            }
            rank = 0;
            break 'l70;
        }
        bnrm = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))));
            let w2_o = w2_.clone();
            let r_ = slange(Norm::Max, m, nrhs, b, ldb, &mut w2_);
            vput_(
                work,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        ibscl = 0;
        if ((bnrm > zero) && (bnrm < smlnum)) {
            {
                slascl(MatrixType::General, 0, 0, bnrm, smlnum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 1;
        } else if (bnrm > bignum) {
            {
                slascl(MatrixType::General, 0, 0, bnrm, bignum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 2;
        }
        {
            let w2_n = (imin((m), (n))).max(1);
            let mut w2_ = vwin(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (lwork - mn).max(1);
            let mut w4_ = vwin(work, ((mn + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            sgeqp3(m, n, a, lda, jpvt, &mut w2_, &mut w4_)?;
            info = 0;
            vput_(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(work, ((mn + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = (fr(mn) + work[(mn + 1)]);
        work[ismin] = one;
        work[ismax] = one;
        smax = (a[(1_i32, 1_i32)]).abs();
        smin = smax;
        if ((a[(1_i32, 1_i32)]).abs() == zero) {
            rank = 0;
            {
                slaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
            }
            break 'l70;
        } else {
            rank = 1;
        }
        'l10: loop {
            if (rank < mn) {
                i = (rank + 1);
                {
                    let w2_ = vwin(
                        work,
                        (ismin - 1),
                        i32::min(work.len() as i32 - (ismin - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = slaic1(2, rank, &w2_, smin, &w4_, a[(i, i)]);
                    sminpr = t_.0;
                    s1 = t_.1;
                    c1 = t_.2;
                }
                {
                    let w2_ = vwin(
                        work,
                        (ismax - 1),
                        i32::min(work.len() as i32 - (ismax - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = slaic1(1, rank, &w2_, smax, &w4_, a[(i, i)]);
                    smaxpr = t_.0;
                    s2 = t_.1;
                    c2 = t_.2;
                }
                if ((smaxpr * rcond) <= sminpr) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, rank, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[((ismin + i) - 1)] = (s1 * work[((ismin + i) - 1)]);
                            work[((ismax + i) - 1)] = (s2 * work[((ismax + i) - 1)]);

                            i += st_;
                        }
                    }
                    work[(ismin + rank)] = c1;
                    work[(ismax + rank)] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank = (rank + 1);
                    continue 'l10;
                }
            }
            break 'l10;
        }
        if (rank < n) {
            {
                let w2_n = (rank).max(1);
                let mut w2_ = vwin(work, ((mn + 1) - 1), i32::min(w2_n, i32::max(1, (rank))));
                let w2_o = w2_.clone();
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                stzrzf(rank, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    ((mn + 1) - 1),
                    i32::min(w2_n, i32::max(1, (rank))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let w2_ = vwin(
                work,
                (1 - 1),
                i32::min(work.len() as i32 - (1 - 1), i32::max(1, (mn))),
            );
            let w4_n = (lwork - (2 * mn)).max(1);
            let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            sormqr(
                Side::Left,
                Trans::Transpose,
                m,
                nrhs,
                mn,
                a,
                lda,
                &w2_,
                b,
                ldb,
                &mut w4_,
            )?;
            info = 0;
            vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = fmax(wsize, (fr((2 * mn)) + work[((2 * mn) + 1)]));
        {
            strsm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                rank,
                nrhs,
                one,
                a,
                lda,
                b,
                ldb,
            )?;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        if (rank < n) {
            {
                let w2_ = vwin(
                    work,
                    ((mn + 1) - 1),
                    i32::min(work.len() as i32 - ((mn + 1) - 1), i32::max(1, (rank))),
                );
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                sormrz(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    rank,
                    (n - rank),
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[jpvt[i]] = b[(i, j)];

                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        (1 - 1),
                        i32::min(
                            work.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    scopy(n, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }

                j += st_;
            }
        }
        if ((iascl == ibscl) && (iascl != 0)) {
            {
                slascl(MatrixType::General, 0, 0, anrm, bnrm, n, nrhs, b, ldb)?;
                info = 0;
            }
        } else {
            if (iascl == 1) {
                {
                    slascl(MatrixType::General, 0, 0, anrm, smlnum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (iascl == 2) {
                {
                    slascl(MatrixType::General, 0, 0, anrm, bignum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
            if (ibscl == 1) {
                {
                    slascl(MatrixType::General, 0, 0, smlnum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (ibscl == 2) {
                {
                    slascl(MatrixType::General, 0, 0, bignum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
        }
        if (iascl == 1) {
            {
                slascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    smlnum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                slascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    bignum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        }
    }

    work[1_i32] = {
        let r_ = sroundup_lwork(lwkopt);
        r_
    };
    {
        return Ok(rank);
    }

    Ok(rank)
}

/// Real Double Precision implementation of `dgelsy`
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
pub fn dgelsy(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut jpvt: &mut Fa<i32>,
    rcond: f64,
    mut work: &mut Fa<f64>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut rank: i32 = 0;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ismax: i32 = 0;
    let mut ismin: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkmin: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut nb: i32 = 0;
    let mut nb1: i32 = 0;
    let mut nb2: i32 = 0;
    let mut nb3: i32 = 0;
    let mut nb4: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut c1: f64 = zero;
    let mut c2: f64 = zero;
    let mut s1: f64 = zero;
    let mut s2: f64 = zero;
    let mut smax: f64 = zero;
    let mut smaxpr: f64 = zero;
    let mut smin: f64 = zero;
    let mut sminpr: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut wsize: f64 = zero;
    lwork = work.len() as i32;
    mn = imin(m, n);
    ismin = (mn + 1);
    ismax = ((2 * mn) + 1);
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(7);
    }
    if (info == 0) {
        if ((mn == 0) || (nrhs == 0)) {
            lwkmin = 1;
            lwkopt = 1;
        } else {
            nb1 = ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1));
            nb2 = ilaenv(1, "DTZRZF", " ", m, n, -(1), -(1));
            nb3 = ilaenv(1, "DORMQR", " ", m, n, nrhs, -(1));
            nb4 = ilaenv(1, "DORMRZ", " ", m, n, nrhs, -(1));
            nb = imax(imax(imax(nb1, nb2), nb3), nb4);
            lwkmin = (mn + imax(imax((2 * mn), (n + 1)), (mn + nrhs)));
            lwkopt = imax(
                imax(lwkmin, ((mn + (2 * n)) + (nb * (n + 1)))),
                ((2 * mn) + (nb * nrhs)),
            );
        }
        work[1_i32] = fr(lwkopt);
        if ((lwork < lwkmin) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(rank);
        }
    } else if lquery {
        {
            return Ok(rank);
        }
    }
    if ((mn == 0) || (nrhs == 0)) {
        rank = 0;
        {
            return Ok(rank);
        }
    }
    smlnum = (dlamch(MachineParam::SafeMin) / dlamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iascl = 0;
    'l70: {
        if ((anrm > zero) && (anrm < smlnum)) {
            {
                dlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 1;
        } else if (anrm > bignum) {
            {
                dlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 2;
        } else if (anrm == zero) {
            {
                dlaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
            }
            rank = 0;
            break 'l70;
        }
        bnrm = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))));
            let w2_o = w2_.clone();
            let r_ = dlange(Norm::Max, m, nrhs, b, ldb, &mut w2_);
            vput_(
                work,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        ibscl = 0;
        if ((bnrm > zero) && (bnrm < smlnum)) {
            {
                dlascl(MatrixType::General, 0, 0, bnrm, smlnum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 1;
        } else if (bnrm > bignum) {
            {
                dlascl(MatrixType::General, 0, 0, bnrm, bignum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 2;
        }
        {
            let w2_n = (imin((m), (n))).max(1);
            let mut w2_ = vwin(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (lwork - mn).max(1);
            let mut w4_ = vwin(work, ((mn + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            dgeqp3(m, n, a, lda, jpvt, &mut w2_, &mut w4_)?;
            info = 0;
            vput_(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(work, ((mn + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = (fr(mn) + work[(mn + 1)]);
        work[ismin] = one;
        work[ismax] = one;
        smax = (a[(1_i32, 1_i32)]).abs();
        smin = smax;
        if ((a[(1_i32, 1_i32)]).abs() == zero) {
            rank = 0;
            {
                dlaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
            }
            break 'l70;
        } else {
            rank = 1;
        }
        'l10: loop {
            if (rank < mn) {
                i = (rank + 1);
                {
                    let w2_ = vwin(
                        work,
                        (ismin - 1),
                        i32::min(work.len() as i32 - (ismin - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = dlaic1(2, rank, &w2_, smin, &w4_, a[(i, i)]);
                    sminpr = t_.0;
                    s1 = t_.1;
                    c1 = t_.2;
                }
                {
                    let w2_ = vwin(
                        work,
                        (ismax - 1),
                        i32::min(work.len() as i32 - (ismax - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = dlaic1(1, rank, &w2_, smax, &w4_, a[(i, i)]);
                    smaxpr = t_.0;
                    s2 = t_.1;
                    c2 = t_.2;
                }
                if ((smaxpr * rcond) <= sminpr) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, rank, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[((ismin + i) - 1)] = (s1 * work[((ismin + i) - 1)]);
                            work[((ismax + i) - 1)] = (s2 * work[((ismax + i) - 1)]);

                            i += st_;
                        }
                    }
                    work[(ismin + rank)] = c1;
                    work[(ismax + rank)] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank = (rank + 1);
                    continue 'l10;
                }
            }
            break 'l10;
        }
        if (rank < n) {
            {
                let w2_n = (rank).max(1);
                let mut w2_ = vwin(work, ((mn + 1) - 1), i32::min(w2_n, i32::max(1, (rank))));
                let w2_o = w2_.clone();
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dtzrzf(rank, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    ((mn + 1) - 1),
                    i32::min(w2_n, i32::max(1, (rank))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let w2_ = vwin(
                work,
                (1 - 1),
                i32::min(work.len() as i32 - (1 - 1), i32::max(1, (mn))),
            );
            let w4_n = (lwork - (2 * mn)).max(1);
            let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            dormqr(
                Side::Left,
                Trans::Transpose,
                m,
                nrhs,
                mn,
                a,
                lda,
                &w2_,
                b,
                ldb,
                &mut w4_,
            )?;
            info = 0;
            vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = fmax(wsize, (fr((2 * mn)) + work[((2 * mn) + 1)]));
        {
            dtrsm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                rank,
                nrhs,
                one,
                a,
                lda,
                b,
                ldb,
            )?;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = zero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        if (rank < n) {
            {
                let w2_ = vwin(
                    work,
                    ((mn + 1) - 1),
                    i32::min(work.len() as i32 - ((mn + 1) - 1), i32::max(1, (rank))),
                );
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dormrz(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    rank,
                    (n - rank),
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[jpvt[i]] = b[(i, j)];

                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        (1 - 1),
                        i32::min(
                            work.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dcopy(n, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }

                j += st_;
            }
        }
        if ((iascl == ibscl) && (iascl != 0)) {
            {
                dlascl(MatrixType::General, 0, 0, anrm, bnrm, n, nrhs, b, ldb)?;
                info = 0;
            }
        } else {
            if (iascl == 1) {
                {
                    dlascl(MatrixType::General, 0, 0, anrm, smlnum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (iascl == 2) {
                {
                    dlascl(MatrixType::General, 0, 0, anrm, bignum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
            if (ibscl == 1) {
                {
                    dlascl(MatrixType::General, 0, 0, smlnum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (ibscl == 2) {
                {
                    dlascl(MatrixType::General, 0, 0, bignum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
        }
        if (iascl == 1) {
            {
                dlascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    smlnum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                dlascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    bignum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        }
    }

    work[1_i32] = fr(lwkopt);
    {
        return Ok(rank);
    }

    Ok(rank)
}

/// Complex Single Precision implementation of `cgelsy`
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
pub fn cgelsy(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut jpvt: &mut Fa<i32>,
    rcond: f32,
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
    let mut lwork: i32 = 0;
    let mut rank: i32 = 0;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ismax: i32 = 0;
    let mut ismin: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut nb: i32 = 0;
    let mut nb1: i32 = 0;
    let mut nb2: i32 = 0;
    let mut nb3: i32 = 0;
    let mut nb4: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut smax: f32 = zero;
    let mut smaxpr: f32 = zero;
    let mut smin: f32 = zero;
    let mut sminpr: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut wsize: f32 = zero;
    let mut c1: Complex<f32> = czero;
    let mut c2: Complex<f32> = czero;
    let mut s1: Complex<f32> = czero;
    let mut s2: Complex<f32> = czero;
    lwork = work.len() as i32;
    mn = imin(m, n);
    ismin = (mn + 1);
    ismax = ((2 * mn) + 1);
    info = 0;
    nb1 = ilaenv(1, "CGEQRF", " ", m, n, -(1), -(1));
    nb2 = ilaenv(1, "CTZRZF", " ", m, n, -(1), -(1));
    nb3 = ilaenv(1, "CUNMQR", " ", m, n, nrhs, -(1));
    nb4 = ilaenv(1, "CUNMRZ", " ", m, n, nrhs, -(1));
    nb = imax(imax(imax(nb1, nb2), nb3), nb4);
    lwkopt = imax(
        imax(1, ((mn + (2 * n)) + (nb * (n + 1)))),
        ((2 * mn) + (nb * nrhs)),
    );
    work[1_i32] = T::new(fr(lwkopt), zero);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(7);
    } else if ((lwork < (mn + imax(imax((2 * mn), (n + 1)), (mn + nrhs)))) && !(lquery)) {
        info = -(12);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(rank);
        }
    } else if lquery {
        {
            return Ok(rank);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        rank = 0;
        {
            return Ok(rank);
        }
    }
    smlnum = (slamch(MachineParam::SafeMin) / slamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iascl = 0;
    'l70: {
        if ((anrm > zero) && (anrm < smlnum)) {
            {
                clascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 1;
        } else if (anrm > bignum) {
            {
                clascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 2;
        } else if (anrm == zero) {
            {
                claset(None, imax(m, n), nrhs, czero, czero, b, ldb);
            }
            rank = 0;
            break 'l70;
        }
        bnrm = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))));
            let w2_o = w2_.clone();
            let r_ = clange(Norm::Max, m, nrhs, b, ldb, &mut w2_);
            vput_(
                rwork,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        ibscl = 0;
        if ((bnrm > zero) && (bnrm < smlnum)) {
            {
                clascl(MatrixType::General, 0, 0, bnrm, smlnum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 1;
        } else if (bnrm > bignum) {
            {
                clascl(MatrixType::General, 0, 0, bnrm, bignum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 2;
        }
        {
            let w2_n = (imin((m), (n))).max(1);
            let mut w2_ = vwin(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (lwork - mn).max(1);
            let mut w4_ = vwin(work, ((mn + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
            let w6_o = w6_.clone();
            cgeqp3(m, n, a, lda, jpvt, &mut w2_, &mut w4_, &mut w6_)?;
            info = 0;
            vput_(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(work, ((mn + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
        }
        wsize = (fr(mn) + (work[(mn + 1)]).real_part());
        work[ismin] = cone;
        work[ismax] = cone;
        smax = a[(1_i32, 1_i32)].modulus();
        smin = smax;
        if (a[(1_i32, 1_i32)].modulus() == zero) {
            rank = 0;
            {
                claset(None, imax(m, n), nrhs, czero, czero, b, ldb);
            }
            break 'l70;
        } else {
            rank = 1;
        }
        'l10: loop {
            if (rank < mn) {
                i = (rank + 1);
                {
                    let w2_ = vwin(
                        work,
                        (ismin - 1),
                        i32::min(work.len() as i32 - (ismin - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = claic1(2, rank, &w2_, smin, &w4_, a[(i, i)]);
                    sminpr = t_.0;
                    s1 = t_.1;
                    c1 = t_.2;
                }
                {
                    let w2_ = vwin(
                        work,
                        (ismax - 1),
                        i32::min(work.len() as i32 - (ismax - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = claic1(1, rank, &w2_, smax, &w4_, a[(i, i)]);
                    smaxpr = t_.0;
                    s2 = t_.1;
                    c2 = t_.2;
                }
                if ((smaxpr * rcond) <= sminpr) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, rank, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[((ismin + i) - 1)] = (s1 * work[((ismin + i) - 1)]);
                            work[((ismax + i) - 1)] = (s2 * work[((ismax + i) - 1)]);

                            i += st_;
                        }
                    }
                    work[(ismin + rank)] = c1;
                    work[(ismax + rank)] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank = (rank + 1);
                    continue 'l10;
                }
            }
            break 'l10;
        }
        if (rank < n) {
            {
                let w2_n = (rank).max(1);
                let mut w2_ = vwin(work, ((mn + 1) - 1), i32::min(w2_n, i32::max(1, (rank))));
                let w2_o = w2_.clone();
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                ctzrzf(rank, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    ((mn + 1) - 1),
                    i32::min(w2_n, i32::max(1, (rank))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let w2_ = vwin(
                work,
                (1 - 1),
                i32::min(work.len() as i32 - (1 - 1), i32::max(1, (mn))),
            );
            let w4_n = (lwork - (2 * mn)).max(1);
            let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            cunmqr(
                Side::Left,
                Trans::ConjugateTranspose,
                m,
                nrhs,
                mn,
                a,
                lda,
                &w2_,
                b,
                ldb,
                &mut w4_,
            )?;
            info = 0;
            vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = fmax(wsize, (fr((2 * mn)) + (work[((2 * mn) + 1)]).real_part()));
        {
            ctrsm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                rank,
                nrhs,
                cone,
                a,
                lda,
                b,
                ldb,
            )?;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        if (rank < n) {
            {
                let w2_ = vwin(
                    work,
                    ((mn + 1) - 1),
                    i32::min(work.len() as i32 - ((mn + 1) - 1), i32::max(1, (rank))),
                );
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                cunmrz(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    rank,
                    (n - rank),
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[jpvt[i]] = b[(i, j)];

                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        (1 - 1),
                        i32::min(
                            work.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    ccopy(n, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }

                j += st_;
            }
        }
        if ((iascl == ibscl) && (iascl != 0)) {
            {
                clascl(MatrixType::General, 0, 0, anrm, bnrm, n, nrhs, b, ldb)?;
                info = 0;
            }
        } else {
            if (iascl == 1) {
                {
                    clascl(MatrixType::General, 0, 0, anrm, smlnum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (iascl == 2) {
                {
                    clascl(MatrixType::General, 0, 0, anrm, bignum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
            if (ibscl == 1) {
                {
                    clascl(MatrixType::General, 0, 0, smlnum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (ibscl == 2) {
                {
                    clascl(MatrixType::General, 0, 0, bignum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
        }
        if (iascl == 1) {
            {
                clascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    smlnum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                clascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    bignum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        }
    }

    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(rank);
    }

    Ok(rank)
}

/// Complex Double Precision implementation of `zgelsy`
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
pub fn zgelsy(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut jpvt: &mut Fa<i32>,
    rcond: f64,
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
    let mut lwork: i32 = 0;
    let mut rank: i32 = 0;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ismax: i32 = 0;
    let mut ismin: i32 = 0;
    let mut j: i32 = 0;
    let mut lwkopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut nb: i32 = 0;
    let mut nb1: i32 = 0;
    let mut nb2: i32 = 0;
    let mut nb3: i32 = 0;
    let mut nb4: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut smax: f64 = zero;
    let mut smaxpr: f64 = zero;
    let mut smin: f64 = zero;
    let mut sminpr: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut wsize: f64 = zero;
    let mut c1: Complex<f64> = czero;
    let mut c2: Complex<f64> = czero;
    let mut s1: Complex<f64> = czero;
    let mut s2: Complex<f64> = czero;
    lwork = work.len() as i32;
    mn = imin(m, n);
    ismin = (mn + 1);
    ismax = ((2 * mn) + 1);
    info = 0;
    nb1 = ilaenv(1, "ZGEQRF", " ", m, n, -(1), -(1));
    nb2 = ilaenv(1, "ZTZRZF", " ", m, n, -(1), -(1));
    nb3 = ilaenv(1, "ZUNMQR", " ", m, n, nrhs, -(1));
    nb4 = ilaenv(1, "ZUNMRZ", " ", m, n, nrhs, -(1));
    nb = imax(imax(imax(nb1, nb2), nb3), nb4);
    lwkopt = imax(
        imax(1, ((mn + (2 * n)) + (nb * (n + 1)))),
        ((2 * mn) + (nb * nrhs)),
    );
    work[1_i32] = T::new(fr(lwkopt), zero);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(7);
    } else if ((lwork < (mn + imax(imax((2 * mn), (n + 1)), (mn + nrhs)))) && !(lquery)) {
        info = -(12);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(rank);
        }
    } else if lquery {
        {
            return Ok(rank);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        rank = 0;
        {
            return Ok(rank);
        }
    }
    smlnum = (dlamch(MachineParam::SafeMin) / dlamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iascl = 0;
    'l70: {
        if ((anrm > zero) && (anrm < smlnum)) {
            {
                zlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 1;
        } else if (anrm > bignum) {
            {
                zlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
                info = 0;
            }
            iascl = 2;
        } else if (anrm == zero) {
            {
                zlaset(None, imax(m, n), nrhs, czero, czero, b, ldb);
            }
            rank = 0;
            break 'l70;
        }
        bnrm = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))));
            let w2_o = w2_.clone();
            let r_ = zlange(Norm::Max, m, nrhs, b, ldb, &mut w2_);
            vput_(
                rwork,
                0,
                i32::min(w2_n, i32::max(1, i32::max((m), (nrhs)))),
                &w2_,
                &w2_o,
            );
            r_
        };
        ibscl = 0;
        if ((bnrm > zero) && (bnrm < smlnum)) {
            {
                zlascl(MatrixType::General, 0, 0, bnrm, smlnum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 1;
        } else if (bnrm > bignum) {
            {
                zlascl(MatrixType::General, 0, 0, bnrm, bignum, m, nrhs, b, ldb)?;
                info = 0;
            }
            ibscl = 2;
        }
        {
            let w2_n = (imin((m), (n))).max(1);
            let mut w2_ = vwin(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (lwork - mn).max(1);
            let mut w4_ = vwin(work, ((mn + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = (rwork.len() as i32 - 0).max(1);
            let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
            let w6_o = w6_.clone();
            zgeqp3(m, n, a, lda, jpvt, &mut w2_, &mut w4_, &mut w6_)?;
            info = 0;
            vput_(
                work,
                (1 - 1),
                i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(work, ((mn + 1) - 1), w4_n, &w4_, &w4_o);
            vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
        }
        wsize = (fr(mn) + (work[(mn + 1)]).real_part());
        work[ismin] = cone;
        work[ismax] = cone;
        smax = a[(1_i32, 1_i32)].modulus();
        smin = smax;
        if (a[(1_i32, 1_i32)].modulus() == zero) {
            rank = 0;
            {
                zlaset(None, imax(m, n), nrhs, czero, czero, b, ldb);
            }
            break 'l70;
        } else {
            rank = 1;
        }
        'l10: loop {
            if (rank < mn) {
                i = (rank + 1);
                {
                    let w2_ = vwin(
                        work,
                        (ismin - 1),
                        i32::min(work.len() as i32 - (ismin - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = zlaic1(2, rank, &w2_, smin, &w4_, a[(i, i)]);
                    sminpr = t_.0;
                    s1 = t_.1;
                    c1 = t_.2;
                }
                {
                    let w2_ = vwin(
                        work,
                        (ismax - 1),
                        i32::min(work.len() as i32 - (ismax - 1), i32::max(1, (rank))),
                    );
                    let w4_ = vwin(
                        a,
                        (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                        i32::min(
                            a.len() as i32 - (1 - 1 + (i - 1) * (a.get_shape()[0] as i32)),
                            i32::max(1, (rank)),
                        ),
                    );
                    let t_ = zlaic1(1, rank, &w2_, smax, &w4_, a[(i, i)]);
                    smaxpr = t_.0;
                    s2 = t_.1;
                    c2 = t_.2;
                }
                if ((smaxpr * rcond) <= sminpr) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, rank, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            work[((ismin + i) - 1)] = (s1 * work[((ismin + i) - 1)]);
                            work[((ismax + i) - 1)] = (s2 * work[((ismax + i) - 1)]);

                            i += st_;
                        }
                    }
                    work[(ismin + rank)] = c1;
                    work[(ismax + rank)] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank = (rank + 1);
                    continue 'l10;
                }
            }
            break 'l10;
        }
        if (rank < n) {
            {
                let w2_n = (rank).max(1);
                let mut w2_ = vwin(work, ((mn + 1) - 1), i32::min(w2_n, i32::max(1, (rank))));
                let w2_o = w2_.clone();
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                ztzrzf(rank, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    ((mn + 1) - 1),
                    i32::min(w2_n, i32::max(1, (rank))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let w2_ = vwin(
                work,
                (1 - 1),
                i32::min(work.len() as i32 - (1 - 1), i32::max(1, (mn))),
            );
            let w4_n = (lwork - (2 * mn)).max(1);
            let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
            let w4_o = w4_.clone();
            zunmqr(
                Side::Left,
                Trans::ConjugateTranspose,
                m,
                nrhs,
                mn,
                a,
                lda,
                &w2_,
                b,
                ldb,
                &mut w4_,
            )?;
            info = 0;
            vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
        }
        wsize = fmax(wsize, (fr((2 * mn)) + (work[((2 * mn) + 1)]).real_part()));
        {
            ztrsm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::NonUnit,
                rank,
                nrhs,
                cone,
                a,
                lda,
                b,
                ldb,
            )?;
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((rank + 1), n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        b[(i, j)] = czero;

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        if (rank < n) {
            {
                let w2_ = vwin(
                    work,
                    ((mn + 1) - 1),
                    i32::min(work.len() as i32 - ((mn + 1) - 1), i32::max(1, (rank))),
                );
                let w4_n = (lwork - (2 * mn)).max(1);
                let mut w4_ = vwin(work, (((2 * mn) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                zunmrz(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    rank,
                    (n - rank),
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((2 * mn) + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        work[jpvt[i]] = b[(i, j)];

                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        (1 - 1),
                        i32::min(
                            work.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zcopy(n, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (j - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }

                j += st_;
            }
        }
        if ((iascl == ibscl) && (iascl != 0)) {
            {
                zlascl(MatrixType::General, 0, 0, anrm, bnrm, n, nrhs, b, ldb)?;
                info = 0;
            }
        } else {
            if (iascl == 1) {
                {
                    zlascl(MatrixType::General, 0, 0, anrm, smlnum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (iascl == 2) {
                {
                    zlascl(MatrixType::General, 0, 0, anrm, bignum, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
            if (ibscl == 1) {
                {
                    zlascl(MatrixType::General, 0, 0, smlnum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            } else if (ibscl == 2) {
                {
                    zlascl(MatrixType::General, 0, 0, bignum, bnrm, n, nrhs, b, ldb)?;
                    info = 0;
                }
            }
        }
        if (iascl == 1) {
            {
                zlascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    smlnum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                zlascl(
                    MatrixType::UpperTriangular,
                    0,
                    0,
                    bignum,
                    anrm,
                    rank,
                    rank,
                    a,
                    lda,
                )?;
                info = 0;
            }
        }
    }

    work[1_i32] = T::new(fr(lwkopt), zero);
    {
        return Ok(rank);
    }

    Ok(rank)
}
