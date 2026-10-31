//! Least squares with a full-rank matrix by blocked QR or LQ: `gelst`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Solves overdetermined or underdetermined real/complex linear systems involving an `m`-by-`n` matrix `A` of full rank, using a QR or LQ factorization of `A` (compact WY blocked form).
//!
//! # Arguments
//! `trans`, the matrices and `work` (whose length is `lwork`).
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `Ok(info)`: positive when `A` is rank deficient.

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

use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::gelqt::{cgelqt, dgelqt, sgelqt, zgelqt};
use crate::gemlqt::{cgemlqt, dgemlqt, sgemlqt, zgemlqt};
use crate::gemqrt::{cgemqrt, dgemqrt, sgemqrt, zgemqrt};
use crate::geqrt::{cgeqrt, dgeqrt, sgeqrt, zgeqrt};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;
use crate::roundup_lwork::sroundup_lwork;
use crate::trtrs::{ctrtrs, dtrtrs, strtrs, ztrtrs};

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

/// Real Single Precision implementation of `sgelst`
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
pub fn sgelst(
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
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
    let mut lquery: bool = false;
    let mut tpsd: bool = false;
    let mut brow: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut j: i32 = 0;
    let mut lwopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut mnnrhs: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbmin: i32 = 0;
    let mut scllen: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let rwork = &mut rwork_s;
    lwork = work.len() as i32;
    info = 0;
    mn = imin(m, n);
    lquery = (lwork == -(1));
    if !((trans == Trans::NoTranspose) || (trans == Trans::Transpose)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, m)) {
        info = -(6);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(8);
    } else if ((lwork < imax(1, (mn + imax(mn, nrhs)))) && !(lquery)) {
        info = -(10);
    }
    if ((info == 0) || (info == -(10))) {
        tpsd = true;
        if (trans == Trans::NoTranspose) {
            tpsd = false;
        }
        nb = ilaenv(1, "SGELST", " ", m, n, -(1), -(1));
        mnnrhs = imax(mn, nrhs);
        lwopt = imax(1, ((mn + mnnrhs) * nb));
        work[1_i32] = {
            let r_ = sroundup_lwork(lwopt);
            r_
        };
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        {
            slaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
        }
        work[1_i32] = {
            let r_ = sroundup_lwork(lwopt);
            r_
        };
        {
            return Ok(info);
        }
    }
    if (nb > mn) {
        nb = mn;
    }
    nb = imin(nb, (lwork / (mn + mnnrhs)));
    nbmin = imax(2, ilaenv(2, "SGELST", " ", m, n, -(1), -(1)));
    if (nb < nbmin) {
        nb = 1;
    }
    smlnum = (slamch(MachineParam::SafeMin) / slamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::Max, m, n, a, lda, &mut w2_);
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
        work[1_i32] = {
            let r_ = sroundup_lwork(lwopt);
            r_
        };
        {
            return Ok(info);
        }
    }
    brow = m;
    if tpsd {
        brow = n;
    }
    bnrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
        );
        let w2_o = w2_.clone();
        let r_ = slange(Norm::Max, brow, nrhs, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ibscl = 0;
    if ((bnrm > zero) && (bnrm < smlnum)) {
        {
            slascl(MatrixType::General, 0, 0, bnrm, smlnum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 1;
    } else if (bnrm > bignum) {
        {
            slascl(MatrixType::General, 0, 0, bnrm, bignum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 2;
    }
    if (m >= n) {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
            );
            let w4_o = w4_.clone();
            sgeqrt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                sgemqrt(
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = strtrs(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = n;
        } else {
            {
                let r_ = strtrs(
                    Uplo::Upper,
                    Trans::Transpose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = zero;
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                sgemqrt(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = m;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
            );
            let w4_o = w4_.clone();
            sgelqt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let r_ = strtrs(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = zero;
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                sgemlqt(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = n;
        } else {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                sgemlqt(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = strtrs(
                    Uplo::Lower,
                    Trans::Transpose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = m;
        }
    }
    if ((iascl == ibscl) && (iascl != 0)) {
        {
            slascl(MatrixType::General, 0, 0, anrm, bnrm, scllen, nrhs, b, ldb)?;
            info = 0;
        }
    } else {
        if (iascl == 1) {
            {
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    smlnum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    bignum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
        if (ibscl == 1) {
            {
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (ibscl == 2) {
            {
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(lwopt);
        r_
    };
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dgelst`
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
pub fn dgelst(
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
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
    let mut lquery: bool = false;
    let mut tpsd: bool = false;
    let mut brow: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut j: i32 = 0;
    let mut lwopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut mnnrhs: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbmin: i32 = 0;
    let mut scllen: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let rwork = &mut rwork_s;
    lwork = work.len() as i32;
    info = 0;
    mn = imin(m, n);
    lquery = (lwork == -(1));
    if !((trans == Trans::NoTranspose) || (trans == Trans::Transpose)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, m)) {
        info = -(6);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(8);
    } else if ((lwork < imax(1, (mn + imax(mn, nrhs)))) && !(lquery)) {
        info = -(10);
    }
    if ((info == 0) || (info == -(10))) {
        tpsd = true;
        if (trans == Trans::NoTranspose) {
            tpsd = false;
        }
        nb = ilaenv(1, "DGELST", " ", m, n, -(1), -(1));
        mnnrhs = imax(mn, nrhs);
        lwopt = imax(1, ((mn + mnnrhs) * nb));
        work[1_i32] = fr(lwopt);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        {
            dlaset(None, imax(m, n), nrhs, zero, zero, b, ldb);
        }
        work[1_i32] = fr(lwopt);
        {
            return Ok(info);
        }
    }
    if (nb > mn) {
        nb = mn;
    }
    nb = imin(nb, (lwork / (mn + mnnrhs)));
    nbmin = imax(2, ilaenv(2, "DGELST", " ", m, n, -(1), -(1)));
    if (nb < nbmin) {
        nb = 1;
    }
    smlnum = (dlamch(MachineParam::SafeMin) / dlamch(MachineParam::Precision));
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::Max, m, n, a, lda, &mut w2_);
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
        work[1_i32] = fr(lwopt);
        {
            return Ok(info);
        }
    }
    brow = m;
    if tpsd {
        brow = n;
    }
    bnrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
        );
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::Max, brow, nrhs, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ibscl = 0;
    if ((bnrm > zero) && (bnrm < smlnum)) {
        {
            dlascl(MatrixType::General, 0, 0, bnrm, smlnum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 1;
    } else if (bnrm > bignum) {
        {
            dlascl(MatrixType::General, 0, 0, bnrm, bignum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 2;
    }
    if (m >= n) {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
            );
            let w4_o = w4_.clone();
            dgeqrt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dgemqrt(
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = dtrtrs(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = n;
        } else {
            {
                let r_ = dtrtrs(
                    Uplo::Upper,
                    Trans::Transpose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = zero;
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dgemqrt(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = m;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
            );
            let w4_o = w4_.clone();
            dgelqt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let r_ = dtrtrs(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = zero;
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dgemlqt(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = n;
        } else {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                dgemlqt(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = dtrtrs(
                    Uplo::Lower,
                    Trans::Transpose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = m;
        }
    }
    if ((iascl == ibscl) && (iascl != 0)) {
        {
            dlascl(MatrixType::General, 0, 0, anrm, bnrm, scllen, nrhs, b, ldb)?;
            info = 0;
        }
    } else {
        if (iascl == 1) {
            {
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    smlnum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    bignum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
        if (ibscl == 1) {
            {
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (ibscl == 2) {
            {
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
    }
    work[1_i32] = fr(lwopt);
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `cgelst`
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
pub fn cgelst(
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut tpsd: bool = false;
    let mut brow: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut j: i32 = 0;
    let mut lwopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut mnnrhs: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbmin: i32 = 0;
    let mut scllen: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let rwork = &mut rwork_s;
    lwork = work.len() as i32;
    info = 0;
    mn = imin(m, n);
    lquery = (lwork == -(1));
    if !((trans == Trans::NoTranspose) || (trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, m)) {
        info = -(6);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(8);
    } else if ((lwork < imax(1, (mn + imax(mn, nrhs)))) && !(lquery)) {
        info = -(10);
    }
    if ((info == 0) || (info == -(10))) {
        tpsd = true;
        if (trans == Trans::NoTranspose) {
            tpsd = false;
        }
        nb = ilaenv(1, "CGELST", " ", m, n, -(1), -(1));
        mnnrhs = imax(mn, nrhs);
        lwopt = imax(1, ((mn + mnnrhs) * nb));
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(lwopt);
            r_
        });
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        {
            claset(None, imax(m, n), nrhs, czero, czero, b, ldb);
        }
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(lwopt);
            r_
        });
        {
            return Ok(info);
        }
    }
    if (nb > mn) {
        nb = mn;
    }
    nb = imin(nb, (lwork / (mn + mnnrhs)));
    nbmin = imax(2, ilaenv(2, "CGELST", " ", m, n, -(1), -(1)));
    if (nb < nbmin) {
        nb = 1;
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
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(lwopt);
            r_
        });
        {
            return Ok(info);
        }
    }
    brow = m;
    if tpsd {
        brow = n;
    }
    bnrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
        );
        let w2_o = w2_.clone();
        let r_ = clange(Norm::Max, brow, nrhs, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ibscl = 0;
    if ((bnrm > zero) && (bnrm < smlnum)) {
        {
            clascl(MatrixType::General, 0, 0, bnrm, smlnum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 1;
    } else if (bnrm > bignum) {
        {
            clascl(MatrixType::General, 0, 0, bnrm, bignum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 2;
    }
    if (m >= n) {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
            );
            let w4_o = w4_.clone();
            cgeqrt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                cgemqrt(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = ctrtrs(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = n;
        } else {
            {
                let r_ = ctrtrs(
                    Uplo::Upper,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = T::from_real(zero);
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                cgemqrt(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = m;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
            );
            let w4_o = w4_.clone();
            cgelqt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let r_ = ctrtrs(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = T::from_real(zero);
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                cgemlqt(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = n;
        } else {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                cgemlqt(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = ctrtrs(
                    Uplo::Lower,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = m;
        }
    }
    if ((iascl == ibscl) && (iascl != 0)) {
        {
            clascl(MatrixType::General, 0, 0, anrm, bnrm, scllen, nrhs, b, ldb)?;
            info = 0;
        }
    } else {
        if (iascl == 1) {
            {
                clascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    smlnum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                clascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    bignum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
        if (ibscl == 1) {
            {
                clascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (ibscl == 2) {
            {
                clascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
    }
    work[1_i32] = T::from_real({
        let r_ = sroundup_lwork(lwopt);
        r_
    });
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zgelst`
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
pub fn zgelst(
    trans: Trans,
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lquery: bool = false;
    let mut tpsd: bool = false;
    let mut brow: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut j: i32 = 0;
    let mut lwopt: i32 = 0;
    let mut mn: i32 = 0;
    let mut mnnrhs: i32 = 0;
    let mut nb: i32 = 0;
    let mut nbmin: i32 = 0;
    let mut scllen: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let rwork = &mut rwork_s;
    lwork = work.len() as i32;
    info = 0;
    mn = imin(m, n);
    lquery = (lwork == -(1));
    if !((trans == Trans::NoTranspose) || (trans == Trans::ConjugateTranspose)) {
        info = -(1);
    } else if (m < 0) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, m)) {
        info = -(6);
    } else if (ldb < imax(imax(1, m), n)) {
        info = -(8);
    } else if ((lwork < imax(1, (mn + imax(mn, nrhs)))) && !(lquery)) {
        info = -(10);
    }
    if ((info == 0) || (info == -(10))) {
        tpsd = true;
        if (trans == Trans::NoTranspose) {
            tpsd = false;
        }
        nb = ilaenv(1, "ZGELST", " ", m, n, -(1), -(1));
        mnnrhs = imax(mn, nrhs);
        lwopt = imax(1, ((mn + mnnrhs) * nb));
        work[1_i32] = T::from_real(fr(lwopt));
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if lquery {
        {
            return Ok(info);
        }
    }
    if (imin(imin(m, n), nrhs) == 0) {
        {
            zlaset(None, imax(m, n), nrhs, czero, czero, b, ldb);
        }
        work[1_i32] = T::from_real(fr(lwopt));
        {
            return Ok(info);
        }
    }
    if (nb > mn) {
        nb = mn;
    }
    nb = imin(nb, (lwork / (mn + mnnrhs)));
    nbmin = imax(2, ilaenv(2, "ZGELST", " ", m, n, -(1), -(1)));
    if (nb < nbmin) {
        nb = 1;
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
        work[1_i32] = T::from_real(fr(lwopt));
        {
            return Ok(info);
        }
    }
    brow = m;
    if tpsd {
        brow = n;
    }
    bnrm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
        );
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::Max, brow, nrhs, b, ldb, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((brow), (nrhs)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    ibscl = 0;
    if ((bnrm > zero) && (bnrm < smlnum)) {
        {
            zlascl(MatrixType::General, 0, 0, bnrm, smlnum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 1;
    } else if (bnrm > bignum) {
        {
            zlascl(MatrixType::General, 0, 0, bnrm, bignum, brow, nrhs, b, ldb)?;
            info = 0;
        }
        ibscl = 2;
    }
    if (m >= n) {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
            );
            let w4_o = w4_.clone();
            zgeqrt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (n))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                zgemqrt(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = ztrtrs(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = n;
        } else {
            {
                let r_ = ztrtrs(
                    Uplo::Upper,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    n,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = T::from_real(zero);
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (n)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                zgemqrt(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    nrhs,
                    n,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = m;
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (nb).max(1),
                (((work.len() as i32 - (1 - 1)).max(1) + (nb).max(1) - 1) / (nb).max(1)).max(1),
            );
            let mut w2_ = mwin(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
            );
            let w2_o = w2_.clone();
            let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
            let mut w4_ = vwin(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
            );
            let w4_o = w4_.clone();
            zgelqt(m, n, nb, a, lda, &mut w2_, nb, &mut w4_)?;
            info = 0;
            mput_(
                work,
                (1 - 1),
                w2_ld,
                i32::min(w2_c, i32::max(1, i32::min((m), (n)))),
                &w2_,
                &w2_o,
            );
            vput_(
                work,
                (((mn * nb) + 1) - 1),
                i32::min(w4_n, i32::max(1, (nb) * (m))),
                &w4_,
                &w4_o,
            );
        }
        if !(tpsd) {
            {
                let r_ = ztrtrs(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((m + 1), n, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            b[(i, j)] = T::from_real(zero);
                            i += st_;
                        }
                    }
                    j += st_;
                }
            }
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                zgemlqt(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            scllen = n;
        } else {
            {
                let w2_ld = (nb).max(1);
                let w2_ = mwin(
                    work,
                    (1 - 1),
                    w2_ld,
                    i32::min(
                        ((work.len() as i32 - (1 - 1)).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, (m)),
                    ),
                );
                let w4_n = (work.len() as i32 - (((mn * nb) + 1) - 1)).max(1);
                let mut w4_ = vwin(work, (((mn * nb) + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                zgemlqt(
                    Side::Left,
                    Trans::NoTranspose,
                    n,
                    nrhs,
                    m,
                    nb,
                    a,
                    lda,
                    &w2_,
                    nb,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (((mn * nb) + 1) - 1), w4_n, &w4_, &w4_o);
            }
            {
                let r_ = ztrtrs(
                    Uplo::Lower,
                    Trans::ConjugateTranspose,
                    Diag::NonUnit,
                    m,
                    nrhs,
                    a,
                    lda,
                    b,
                    ldb,
                )?;
                info = r_;
            }
            if (info > 0) {
                {
                    return Ok(info);
                }
            }
            scllen = m;
        }
    }
    if ((iascl == ibscl) && (iascl != 0)) {
        {
            zlascl(MatrixType::General, 0, 0, anrm, bnrm, scllen, nrhs, b, ldb)?;
            info = 0;
        }
    } else {
        if (iascl == 1) {
            {
                zlascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    smlnum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (iascl == 2) {
            {
                zlascl(
                    MatrixType::General,
                    0,
                    0,
                    anrm,
                    bignum,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
        if (ibscl == 1) {
            {
                zlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        } else if (ibscl == 2) {
            {
                zlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    bnrm,
                    scllen,
                    nrhs,
                    b,
                    ldb,
                )?;
                info = 0;
            }
        }
    }
    work[1_i32] = T::from_real(fr(lwopt));
    {
        return Ok(info);
    }

    Ok(info)
}
