//! Minimum-norm least squares by the singular value decomposition: `gelss`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the minimum-norm solution to `min ||A*X - B||` using the SVD of `A`, with singular values below `rcond * s(1)` treated as zero.
//!
//! # Arguments
//! The matrices, `s` (the singular values), `rcond` and `work` (whose length is `lwork`; `rwork` for complex).
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `Ok((rank, info))`: the effective rank, and a positive `info` when the SVD did not converge.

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

use crate::bdsqr::{cbdsqr, dbdsqr, sbdsqr, zbdsqr};
use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::gemm::{cgemm, dgemm, sgemm, zgemm};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::lsame::lsame;
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::gebrd::{
    cgebrd, cgebrd_work_size, dgebrd, dgebrd_work_size, sgebrd, sgebrd_work_size, zgebrd,
    zgebrd_work_size,
};
use crate::gelqf::{
    cgelqf, cgelqf_work_size, dgelqf, dgelqf_work_size, sgelqf, sgelqf_work_size, zgelqf,
    zgelqf_work_size,
};
use crate::geqrf::{
    cgeqrf, cgeqrf_work_size, dgeqrf, dgeqrf_work_size, sgeqrf, sgeqrf_work_size, zgeqrf,
    zgeqrf_work_size,
};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;
use crate::orgbr::{
    cungbr, cungbr_work_size, dorgbr, dorgbr_work_size, sorgbr, sorgbr_work_size, zungbr,
    zungbr_work_size,
};
use crate::ormbr::{
    cunmbr, cunmbr_work_size, dormbr, dormbr_work_size, sormbr, sormbr_work_size, zunmbr,
    zunmbr_work_size,
};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};
use crate::rscl::{drscl, srscl};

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

/// Real Single Precision implementation of `sgelss`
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
pub fn sgelss(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut s: &mut Fa<f32>,
    rcond: f32,
    mut work: &mut Fa<f32>,
) -> Result<(i32, i32)> {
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
    let mut bdspac: i32 = 0;
    let mut bl: i32 = 0;
    let mut chunk: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut iwork: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut lwork_sgeqrf: i32 = 0;
    let mut lwork_sormqr: i32 = 0;
    let mut lwork_sgebrd: i32 = 0;
    let mut lwork_sormbr: i32 = 0;
    let mut lwork_sorgbr: i32 = 0;
    let mut lwork_sormlq: i32 = 0;
    let mut lwork_sgelqf: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut thr: f32 = zero;
    let mut dum_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    info = 0;
    minmn = imin(m, n);
    maxmn = imax(m, n);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(1, maxmn)) {
        info = -(7);
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            mm = m;
            mnthr = ilaenv(6, "SGELSS", " ", m, n, nrhs, -(1));
            if ((m >= n) && (m >= mnthr)) {
                {
                    let q_ = sgeqrf_work_size(m, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_sgeqrf = toi(dum[1_i32]);
                {
                    let q_ = orm_query("SORMQR", Side::Left, Trans::Transpose, m, nrhs, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_sormqr = toi(dum[1_i32]);
                mm = n;
                maxwrk = imax(maxwrk, (n + lwork_sgeqrf));
                maxwrk = imax(maxwrk, (n + lwork_sormqr));
            }
            if (m >= n) {
                bdspac = imax(1, (5 * n));
                {
                    let q_ = sgebrd_work_size(mm, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_sgebrd = toi(dum[1_i32]);
                {
                    let q_ = sormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, mm, nrhs);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_sormbr = toi(dum[1_i32]);
                {
                    let q_ = sorgbr_work_size(Vect::P, n, n, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_sorgbr = toi(dum[1_i32]);
                maxwrk = imax(maxwrk, ((3 * n) + lwork_sgebrd));
                maxwrk = imax(maxwrk, ((3 * n) + lwork_sormbr));
                maxwrk = imax(maxwrk, ((3 * n) + lwork_sorgbr));
                maxwrk = imax(maxwrk, bdspac);
                maxwrk = imax(maxwrk, (n * nrhs));
                minwrk = imax(imax(((3 * n) + mm), ((3 * n) + nrhs)), bdspac);
                maxwrk = imax(minwrk, maxwrk);
            }
            if (n > m) {
                bdspac = imax(1, (5 * m));
                minwrk = imax(imax(((3 * m) + nrhs), ((3 * m) + n)), bdspac);
                if (n >= mnthr) {
                    {
                        let q_ = sgelqf_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sgelqf = toi(dum[1_i32]);
                    {
                        let q_ = sgebrd_work_size(m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sgebrd = toi(dum[1_i32]);
                    {
                        let q_ = sormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, m, nrhs);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sormbr = toi(dum[1_i32]);
                    {
                        let q_ = sorgbr_work_size(Vect::P, m, m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sorgbr = toi(dum[1_i32]);
                    {
                        let q_ = orm_query("SORMLQ", Side::Left, Trans::Transpose, n, nrhs, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sormlq = toi(dum[1_i32]);
                    maxwrk = (m + lwork_sgelqf);
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_sgebrd));
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_sormbr));
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_sorgbr));
                    maxwrk = imax(maxwrk, (((m * m) + m) + bdspac));
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (m + lwork_sormlq));
                } else {
                    {
                        let q_ = sgebrd_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sgebrd = toi(dum[1_i32]);
                    {
                        let q_ = sormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, m, nrhs);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sormbr = toi(dum[1_i32]);
                    {
                        let q_ = sorgbr_work_size(Vect::P, m, n, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_sorgbr = toi(dum[1_i32]);
                    maxwrk = ((3 * m) + lwork_sgebrd);
                    maxwrk = imax(maxwrk, ((3 * m) + lwork_sormbr));
                    maxwrk = imax(maxwrk, ((3 * m) + lwork_sorgbr));
                    maxwrk = imax(maxwrk, bdspac);
                    maxwrk = imax(maxwrk, (n * nrhs));
                }
            }
            maxwrk = imax(minwrk, maxwrk);
        }
        work[1_i32] = {
            let r_ = sroundup_lwork(maxwrk);
            r_
        };
        if ((lwork < minwrk) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    } else if lquery {
        {
            return Ok((rank, info));
        }
    }
    if ((m == 0) || (n == 0)) {
        rank = 0;
        {
            return Ok((rank, info));
        }
    }
    eps = slamch(MachineParam::Precision);
    sfmin = slamch(MachineParam::SafeMin);
    smlnum = (sfmin / eps);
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
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slaset(None, minmn, 1, zero, zero, &mut w2_, minmn);
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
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
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                iwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    sgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormqr(
                        Side::Left,
                        Trans::Transpose,
                        m,
                        nrhs,
                        n,
                        a,
                        lda,
                        &w2_,
                        b,
                        ldb,
                        &mut w4_,
                    )?;
                    info = 0;
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                if (n > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                        );
                        let w2_o = w2_.clone();
                        slaset(
                            Some(Uplo::Lower),
                            (n - 1),
                            (n - 1),
                            zero,
                            zero,
                            &mut w2_,
                            lda,
                        );
                        mput_(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
            }
            ie = 1;
            itauq = (ie + n);
            itaup = (itauq + n);
            iwork = (itaup + n);
            {
                let w2_n = (imin((mm), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((mm), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((mm), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                sgebrd(mm, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    mm,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sorgbr(Vect::P, n, n, n, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            iwork = (ie + n);
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = sbdsqr(
                    Uplo::Upper,
                    n,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))), &w4_, &w4_o);
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            srscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            slaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    sgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        one,
                        a,
                        lda,
                        b,
                        ldb,
                        zero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    slacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (n))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                n,
                                one,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                zero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            slacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    sgemv(Trans::Transpose, n, n, one, a, lda, &w2_, 1, zero, work, 1)?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    scopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else if ((n >= mnthr)
            && (lwork
                >= (((4 * m) + (m * m)) + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m))))))
        {
            ldwork = m;
            if (lwork
                >= imax(
                    (((4 * m) + (m * lda))
                        + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                    (((m * lda) + m) + (m * nrhs)),
                ))
            {
                ldwork = lda;
            }
            itau = 1;
            iwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            il = iwork;
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                slacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, ldwork);
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - ((il + ldwork) - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                slaset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    zero,
                    zero,
                    &mut w2_,
                    ldwork,
                );
                mput_(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            ie = (il + (ldwork * m));
            itauq = (ie + m);
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - iwork) + 1).max(1);
                let mut w10_ = vwin(work, (iwork - 1), w10_n);
                let w10_o = w10_.clone();
                sgebrd(
                    m, m, &mut w2_, ldwork, s, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (iwork - 1), w10_n, &w10_, &w10_o);
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                sormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    m,
                    &w2_,
                    ldwork,
                    &w4_,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                sorgbr(Vect::P, m, m, m, &mut w2_, ldwork, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            iwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(work, (il - 1), w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = sbdsqr(
                    Uplo::Upper,
                    m,
                    m,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    &mut w4_,
                    ldwork,
                    a,
                    lda,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(
                    work,
                    (il - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            srscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            slaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            iwork = ie;
            if ((lwork >= (((ldb * nrhs) + iwork) - 1)) && (nrhs > 1)) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((m), (m))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - (iwork - 1)).max(1) + (ldb).max(1) - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    sgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        m,
                        nrhs,
                        m,
                        one,
                        &w2_,
                        ldwork,
                        b,
                        ldb,
                        zero,
                        &mut w4_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        (iwork - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    slacpy(None, m, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (((lwork - iwork) + 1) / m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldwork).max(1);
                            let w2_ = mwin(
                                work,
                                (il - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, i32::max((m), (m))),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (m).max(1),
                                (((work.len() as i32 - (iwork - 1)).max(1) + (m).max(1) - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w6_ =
                                mwin(work, (iwork - 1), w6_ld, i32::min(w6_c, i32::max(1, (bl))));
                            let w6_o = w6_.clone();
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                m,
                                bl,
                                m,
                                one,
                                &w2_,
                                ldwork,
                                &w4_,
                                ldb,
                                zero,
                                &mut w6_,
                                m,
                            )?;
                            mput_(
                                work,
                                (iwork - 1),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (bl))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        {
                            let w2_ld = (m).max(1);
                            let w2_ = mwin(
                                work,
                                (iwork - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            slacpy(None, m, bl, &w2_, m, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (m)),
                        ),
                    );
                    let w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(
                            b.len() as i32 - (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (m)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    sgemv(
                        Trans::Transpose,
                        m,
                        m,
                        one,
                        &w2_,
                        ldwork,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(
                            work.len() as i32 - (iwork - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    scopy(m, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                );
                let w2_o = w2_.clone();
                slaset(None, (n - m), nrhs, zero, zero, &mut w2_, ldb);
                mput_(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                    &w2_,
                    &w2_o,
                );
            }
            iwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sormlq(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    m,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
        } else {
            ie = 1;
            itauq = (ie + m);
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let w2_n = (imin((m), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                sgebrd(m, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                sorgbr(Vect::P, m, n, m, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            iwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = sbdsqr(
                    Uplo::Lower,
                    m,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))), &w4_, &w4_o);
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            srscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            slaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    sgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        m,
                        one,
                        a,
                        lda,
                        b,
                        ldb,
                        zero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    slacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            sgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                m,
                                one,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                zero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            slacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    sgemv(Trans::Transpose, m, n, one, a, lda, &w2_, 1, zero, work, 1)?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    scopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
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
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }

    work[1_i32] = {
        let r_ = sroundup_lwork(maxwrk);
        r_
    };
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Real Double Precision implementation of `dgelss`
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
pub fn dgelss(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut s: &mut Fa<f64>,
    rcond: f64,
    mut work: &mut Fa<f64>,
) -> Result<(i32, i32)> {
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
    let mut bdspac: i32 = 0;
    let mut bl: i32 = 0;
    let mut chunk: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut iwork: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut lwork_dgeqrf: i32 = 0;
    let mut lwork_dormqr: i32 = 0;
    let mut lwork_dgebrd: i32 = 0;
    let mut lwork_dormbr: i32 = 0;
    let mut lwork_dorgbr: i32 = 0;
    let mut lwork_dormlq: i32 = 0;
    let mut lwork_dgelqf: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut thr: f64 = zero;
    let mut dum_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    info = 0;
    minmn = imin(m, n);
    maxmn = imax(m, n);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(1, maxmn)) {
        info = -(7);
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            mm = m;
            mnthr = ilaenv(6, "DGELSS", " ", m, n, nrhs, -(1));
            if ((m >= n) && (m >= mnthr)) {
                {
                    let q_ = dgeqrf_work_size(m, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_dgeqrf = toi(dum[1_i32]);
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::Transpose, m, nrhs, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_dormqr = toi(dum[1_i32]);
                mm = n;
                maxwrk = imax(maxwrk, (n + lwork_dgeqrf));
                maxwrk = imax(maxwrk, (n + lwork_dormqr));
            }
            if (m >= n) {
                bdspac = imax(1, (5 * n));
                {
                    let q_ = dgebrd_work_size(mm, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_dgebrd = toi(dum[1_i32]);
                {
                    let q_ = dormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, mm, nrhs);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_dormbr = toi(dum[1_i32]);
                {
                    let q_ = dorgbr_work_size(Vect::P, n, n, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_dorgbr = toi(dum[1_i32]);
                maxwrk = imax(maxwrk, ((3 * n) + lwork_dgebrd));
                maxwrk = imax(maxwrk, ((3 * n) + lwork_dormbr));
                maxwrk = imax(maxwrk, ((3 * n) + lwork_dorgbr));
                maxwrk = imax(maxwrk, bdspac);
                maxwrk = imax(maxwrk, (n * nrhs));
                minwrk = imax(imax(((3 * n) + mm), ((3 * n) + nrhs)), bdspac);
                maxwrk = imax(minwrk, maxwrk);
            }
            if (n > m) {
                bdspac = imax(1, (5 * m));
                minwrk = imax(imax(((3 * m) + nrhs), ((3 * m) + n)), bdspac);
                if (n >= mnthr) {
                    {
                        let q_ = dgelqf_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dgelqf = toi(dum[1_i32]);
                    {
                        let q_ = dgebrd_work_size(m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dgebrd = toi(dum[1_i32]);
                    {
                        let q_ = dormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, m, nrhs);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dormbr = toi(dum[1_i32]);
                    {
                        let q_ = dorgbr_work_size(Vect::P, m, m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dorgbr = toi(dum[1_i32]);
                    {
                        let q_ = orm_query("DORMLQ", Side::Left, Trans::Transpose, n, nrhs, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dormlq = toi(dum[1_i32]);
                    maxwrk = (m + lwork_dgelqf);
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_dgebrd));
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_dormbr));
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + lwork_dorgbr));
                    maxwrk = imax(maxwrk, (((m * m) + m) + bdspac));
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (m + lwork_dormlq));
                } else {
                    {
                        let q_ = dgebrd_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dgebrd = toi(dum[1_i32]);
                    {
                        let q_ = dormbr_work_size(Vect::Q, Side::Left, Trans::Transpose, m, nrhs);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dormbr = toi(dum[1_i32]);
                    {
                        let q_ = dorgbr_work_size(Vect::P, m, n, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_dorgbr = toi(dum[1_i32]);
                    maxwrk = ((3 * m) + lwork_dgebrd);
                    maxwrk = imax(maxwrk, ((3 * m) + lwork_dormbr));
                    maxwrk = imax(maxwrk, ((3 * m) + lwork_dorgbr));
                    maxwrk = imax(maxwrk, bdspac);
                    maxwrk = imax(maxwrk, (n * nrhs));
                }
            }
            maxwrk = imax(minwrk, maxwrk);
        }
        work[1_i32] = fr(maxwrk);
        if ((lwork < minwrk) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    } else if lquery {
        {
            return Ok((rank, info));
        }
    }
    if ((m == 0) || (n == 0)) {
        rank = 0;
        {
            return Ok((rank, info));
        }
    }
    eps = dlamch(MachineParam::Precision);
    sfmin = dlamch(MachineParam::SafeMin);
    smlnum = (sfmin / eps);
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
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlaset(None, minmn, 1, zero, zero, &mut w2_, minmn);
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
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
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                iwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    dormqr(
                        Side::Left,
                        Trans::Transpose,
                        m,
                        nrhs,
                        n,
                        a,
                        lda,
                        &w2_,
                        b,
                        ldb,
                        &mut w4_,
                    )?;
                    info = 0;
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                if (n > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                        );
                        let w2_o = w2_.clone();
                        dlaset(
                            Some(Uplo::Lower),
                            (n - 1),
                            (n - 1),
                            zero,
                            zero,
                            &mut w2_,
                            lda,
                        );
                        mput_(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
            }
            ie = 1;
            itauq = (ie + n);
            itaup = (itauq + n);
            iwork = (itaup + n);
            {
                let w2_n = (imin((mm), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((mm), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((mm), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                dgebrd(mm, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    mm,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dorgbr(Vect::P, n, n, n, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            iwork = (ie + n);
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = dbdsqr(
                    Uplo::Upper,
                    n,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))), &w4_, &w4_o);
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            drscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            dlaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    dgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        one,
                        a,
                        lda,
                        b,
                        ldb,
                        zero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    dlacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (n))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                n,
                                one,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                zero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            dlacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    dgemv(Trans::Transpose, n, n, one, a, lda, &w2_, 1, zero, work, 1)?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dcopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else if ((n >= mnthr)
            && (lwork
                >= (((4 * m) + (m * m)) + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m))))))
        {
            ldwork = m;
            if (lwork
                >= imax(
                    (((4 * m) + (m * lda))
                        + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                    (((m * lda) + m) + (m * nrhs)),
                ))
            {
                ldwork = lda;
            }
            itau = 1;
            iwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            il = iwork;
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                dlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, ldwork);
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - ((il + ldwork) - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                dlaset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    zero,
                    zero,
                    &mut w2_,
                    ldwork,
                );
                mput_(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            ie = (il + (ldwork * m));
            itauq = (ie + m);
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - iwork) + 1).max(1);
                let mut w10_ = vwin(work, (iwork - 1), w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, m, &mut w2_, ldwork, s, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (iwork - 1), w10_n, &w10_, &w10_o);
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                dormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    m,
                    &w2_,
                    ldwork,
                    &w4_,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                dorgbr(Vect::P, m, m, m, &mut w2_, ldwork, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            iwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(work, (il - 1), w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = dbdsqr(
                    Uplo::Upper,
                    m,
                    m,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    &mut w4_,
                    ldwork,
                    a,
                    lda,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(
                    work,
                    (il - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m))),
                    &w4_,
                    &w4_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            drscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            dlaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            iwork = ie;
            if ((lwork >= (((ldb * nrhs) + iwork) - 1)) && (nrhs > 1)) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((m), (m))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - (iwork - 1)).max(1) + (ldb).max(1) - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    dgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        m,
                        nrhs,
                        m,
                        one,
                        &w2_,
                        ldwork,
                        b,
                        ldb,
                        zero,
                        &mut w4_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        (iwork - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    dlacpy(None, m, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (((lwork - iwork) + 1) / m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldwork).max(1);
                            let w2_ = mwin(
                                work,
                                (il - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, i32::max((m), (m))),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (m).max(1),
                                (((work.len() as i32 - (iwork - 1)).max(1) + (m).max(1) - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w6_ =
                                mwin(work, (iwork - 1), w6_ld, i32::min(w6_c, i32::max(1, (bl))));
                            let w6_o = w6_.clone();
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                m,
                                bl,
                                m,
                                one,
                                &w2_,
                                ldwork,
                                &w4_,
                                ldb,
                                zero,
                                &mut w6_,
                                m,
                            )?;
                            mput_(
                                work,
                                (iwork - 1),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (bl))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        {
                            let w2_ld = (m).max(1);
                            let w2_ = mwin(
                                work,
                                (iwork - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            dlacpy(None, m, bl, &w2_, m, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (m)),
                        ),
                    );
                    let w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(
                            b.len() as i32 - (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (m)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    dgemv(
                        Trans::Transpose,
                        m,
                        m,
                        one,
                        &w2_,
                        ldwork,
                        &w4_,
                        1,
                        zero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(
                            work.len() as i32 - (iwork - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    dcopy(m, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                );
                let w2_o = w2_.clone();
                dlaset(None, (n - m), nrhs, zero, zero, &mut w2_, ldb);
                mput_(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                    &w2_,
                    &w2_o,
                );
            }
            iwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dormlq(
                    Side::Left,
                    Trans::Transpose,
                    n,
                    nrhs,
                    m,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
        } else {
            ie = 1;
            itauq = (ie + m);
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let w2_n = (imin((m), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                dgebrd(m, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dormbr(
                    Vect::Q,
                    Side::Left,
                    Trans::Transpose,
                    m,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                dorgbr(Vect::P, m, n, m, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            iwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (work.len() as i32 - (iwork - 1)).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = dbdsqr(
                    Uplo::Lower,
                    m,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))), &w4_, &w4_o);
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            drscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            dlaset(None, 1, nrhs, zero, zero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    dgemm(
                        Trans::Transpose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        m,
                        one,
                        a,
                        lda,
                        b,
                        ldb,
                        zero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    dlacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            dgemm(
                                Trans::Transpose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                m,
                                one,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                zero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            dlacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    dgemv(Trans::Transpose, m, n, one, a, lda, &w2_, 1, zero, work, 1)?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    dcopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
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
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }

    work[1_i32] = fr(maxwrk);
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Single Precision implementation of `cgelss`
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
pub fn cgelss(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut s: &mut Fa<f32>,
    rcond: f32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(i32, i32)> {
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
    let mut bl: i32 = 0;
    let mut chunk: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut irwork: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut iwork: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut lwork_cgeqrf: i32 = 0;
    let mut lwork_cunmqr: i32 = 0;
    let mut lwork_cgebrd: i32 = 0;
    let mut lwork_cunmbr: i32 = 0;
    let mut lwork_cungbr: i32 = 0;
    let mut lwork_cunmlq: i32 = 0;
    let mut lwork_cgelqf: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut thr: f32 = zero;
    let mut dum_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    info = 0;
    minmn = imin(m, n);
    maxmn = imax(m, n);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(1, maxmn)) {
        info = -(7);
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            mm = m;
            mnthr = ilaenv(6, "CGELSS", " ", m, n, nrhs, -(1));
            if ((m >= n) && (m >= mnthr)) {
                {
                    let q_ = cgeqrf_work_size(m, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_cgeqrf = toi((dum[1_i32]).real_part());
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::ConjugateTranspose, m, nrhs, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_cunmqr = toi((dum[1_i32]).real_part());
                mm = n;
                maxwrk = imax(
                    maxwrk,
                    (n + (n * ilaenv(1, "CGEQRF", " ", m, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    (n + (nrhs * ilaenv(1, "CUNMQR", "LC", m, nrhs, n, -(1)))),
                );
            }
            if (m >= n) {
                {
                    let q_ = cgebrd_work_size(mm, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_cgebrd = toi((dum[1_i32]).real_part());
                {
                    let q_ =
                        cunmbr_work_size(Vect::Q, Side::Left, Trans::ConjugateTranspose, mm, nrhs);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_cunmbr = toi((dum[1_i32]).real_part());
                {
                    let q_ = cungbr_work_size(Vect::P, n, n, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    info = 0;
                }
                lwork_cungbr = toi((dum[1_i32]).real_part());
                maxwrk = imax(maxwrk, ((2 * n) + lwork_cgebrd));
                maxwrk = imax(maxwrk, ((2 * n) + lwork_cunmbr));
                maxwrk = imax(maxwrk, ((2 * n) + lwork_cungbr));
                maxwrk = imax(maxwrk, (n * nrhs));
                minwrk = ((2 * n) + imax(nrhs, m));
            }
            if (n > m) {
                minwrk = ((2 * m) + imax(nrhs, n));
                if (n >= mnthr) {
                    {
                        let q_ = cgelqf_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cgelqf = toi((dum[1_i32]).real_part());
                    {
                        let q_ = cgebrd_work_size(m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cgebrd = toi((dum[1_i32]).real_part());
                    {
                        let q_ = cunmbr_work_size(
                            Vect::Q,
                            Side::Left,
                            Trans::ConjugateTranspose,
                            m,
                            nrhs,
                        );
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cunmbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ = cungbr_work_size(Vect::P, m, m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cungbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ =
                            orm_query("CUNMLQ", Side::Left, Trans::ConjugateTranspose, n, nrhs, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cunmlq = toi((dum[1_i32]).real_part());
                    maxwrk = (m + lwork_cgelqf);
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_cgebrd));
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_cunmbr));
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_cungbr));
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (m + lwork_cunmlq));
                } else {
                    {
                        let q_ = cgebrd_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cgebrd = toi((dum[1_i32]).real_part());
                    {
                        let q_ = cunmbr_work_size(
                            Vect::Q,
                            Side::Left,
                            Trans::ConjugateTranspose,
                            m,
                            nrhs,
                        );
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cunmbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ = cungbr_work_size(Vect::P, m, n, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                        info = 0;
                    }
                    lwork_cungbr = toi((dum[1_i32]).real_part());
                    maxwrk = ((2 * m) + lwork_cgebrd);
                    maxwrk = imax(maxwrk, ((2 * m) + lwork_cunmbr));
                    maxwrk = imax(maxwrk, ((2 * m) + lwork_cungbr));
                    maxwrk = imax(maxwrk, (n * nrhs));
                }
            }
            maxwrk = imax(minwrk, maxwrk);
        }
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(maxwrk);
            r_
        });
        if ((lwork < minwrk) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    } else if lquery {
        {
            return Ok((rank, info));
        }
    }
    if ((m == 0) || (n == 0)) {
        rank = 0;
        {
            return Ok((rank, info));
        }
    }
    eps = slamch(MachineParam::Precision);
    sfmin = slamch(MachineParam::SafeMin);
    smlnum = (sfmin / eps);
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
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slaset(None, minmn, 1, zero, zero, &mut w2_, minmn);
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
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
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                iwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    cgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmqr(
                        Side::Left,
                        Trans::ConjugateTranspose,
                        m,
                        nrhs,
                        n,
                        a,
                        lda,
                        &w2_,
                        b,
                        ldb,
                        &mut w4_,
                    )?;
                    info = 0;
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                if (n > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                        );
                        let w2_o = w2_.clone();
                        claset(
                            Some(Uplo::Lower),
                            (n - 1),
                            (n - 1),
                            czero,
                            czero,
                            &mut w2_,
                            lda,
                        );
                        mput_(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
            }
            ie = 1;
            itauq = 1;
            itaup = (itauq + n);
            iwork = (itaup + n);
            {
                let w2_n = (imin((mm), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((mm), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((mm), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                cgebrd(mm, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    mm,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cungbr(Vect::P, n, n, n, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            irwork = (ie + n);
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = cbdsqr(
                    Uplo::Upper,
                    n,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))), &w4_, &w4_o);
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            csrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            claset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    cgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        cone,
                        a,
                        lda,
                        b,
                        ldb,
                        czero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    clacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (n))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            cgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                n,
                                cone,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                czero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            clacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    cgemv(
                        Trans::ConjugateTranspose,
                        n,
                        n,
                        cone,
                        a,
                        lda,
                        &w2_,
                        1,
                        czero,
                        work,
                        1,
                    )?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    ccopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else if ((n >= mnthr)
            && (lwork >= (((3 * m) + (m * m)) + imax(imax(m, nrhs), (n - (2 * m))))))
        {
            ldwork = m;
            if (lwork >= (((3 * m) + (m * lda)) + imax(imax(m, nrhs), (n - (2 * m))))) {
                ldwork = lda;
            }
            itau = 1;
            iwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            il = iwork;
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                clacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, ldwork);
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - ((il + ldwork) - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                claset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    ldwork,
                );
                mput_(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            ie = 1;
            itauq = (il + (ldwork * m));
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - iwork) + 1).max(1);
                let mut w10_ = vwin(work, (iwork - 1), w10_n);
                let w10_o = w10_.clone();
                cgebrd(
                    m, m, &mut w2_, ldwork, s, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (iwork - 1), w10_n, &w10_, &w10_o);
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                cunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    m,
                    &w2_,
                    ldwork,
                    &w4_,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                cungbr(Vect::P, m, m, m, &mut w2_, ldwork, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            irwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(work, (il - 1), w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = cbdsqr(
                    Uplo::Upper,
                    m,
                    m,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    &mut w4_,
                    ldwork,
                    a,
                    lda,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(
                    work,
                    (il - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            csrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            claset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            iwork = (il + (m * ldwork));
            if ((lwork >= (((ldb * nrhs) + iwork) - 1)) && (nrhs > 1)) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((m), (m))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - (iwork - 1)).max(1) + (ldb).max(1) - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    cgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        m,
                        nrhs,
                        m,
                        cone,
                        &w2_,
                        ldwork,
                        b,
                        ldb,
                        czero,
                        &mut w4_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        (iwork - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    clacpy(None, m, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (((lwork - iwork) + 1) / m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldwork).max(1);
                            let w2_ = mwin(
                                work,
                                (il - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, i32::max((m), (m))),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (m).max(1),
                                (((work.len() as i32 - (iwork - 1)).max(1) + (m).max(1) - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w6_ =
                                mwin(work, (iwork - 1), w6_ld, i32::min(w6_c, i32::max(1, (bl))));
                            let w6_o = w6_.clone();
                            cgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                m,
                                bl,
                                m,
                                cone,
                                &w2_,
                                ldwork,
                                &w4_,
                                ldb,
                                czero,
                                &mut w6_,
                                m,
                            )?;
                            mput_(
                                work,
                                (iwork - 1),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (bl))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        {
                            let w2_ld = (m).max(1);
                            let w2_ = mwin(
                                work,
                                (iwork - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            clacpy(None, m, bl, &w2_, m, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (m)),
                        ),
                    );
                    let w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(
                            b.len() as i32 - (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (m)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    cgemv(
                        Trans::ConjugateTranspose,
                        m,
                        m,
                        cone,
                        &w2_,
                        ldwork,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(
                            work.len() as i32 - (iwork - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    ccopy(m, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                );
                let w2_o = w2_.clone();
                claset(None, (n - m), nrhs, czero, czero, &mut w2_, ldb);
                mput_(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                    &w2_,
                    &w2_o,
                );
            }
            iwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cunmlq(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    m,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
        } else {
            ie = 1;
            itauq = 1;
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let w2_n = (imin((m), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                cgebrd(m, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                cungbr(Vect::P, m, n, m, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            irwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = cbdsqr(
                    Uplo::Lower,
                    m,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))), &w4_, &w4_o);
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            csrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            claset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    cgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        m,
                        cone,
                        a,
                        lda,
                        b,
                        ldb,
                        czero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    clacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            cgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                m,
                                cone,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                czero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            clacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    cgemv(
                        Trans::ConjugateTranspose,
                        m,
                        n,
                        cone,
                        a,
                        lda,
                        &w2_,
                        1,
                        czero,
                        work,
                        1,
                    )?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    ccopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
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
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }

    work[1_i32] = T::from_real({
        let r_ = sroundup_lwork(maxwrk);
        r_
    });
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Double Precision implementation of `zgelss`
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
pub fn zgelss(
    m: i32,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut s: &mut Fa<f64>,
    rcond: f64,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(i32, i32)> {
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
    let mut bl: i32 = 0;
    let mut chunk: i32 = 0;
    let mut i: i32 = 0;
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut irwork: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut iwork: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut lwork_zgeqrf: i32 = 0;
    let mut lwork_zunmqr: i32 = 0;
    let mut lwork_zgebrd: i32 = 0;
    let mut lwork_zunmbr: i32 = 0;
    let mut lwork_zungbr: i32 = 0;
    let mut lwork_zunmlq: i32 = 0;
    let mut lwork_zgelqf: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut thr: f64 = zero;
    let mut dum_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    info = 0;
    minmn = imin(m, n);
    maxmn = imax(m, n);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if (n < 0) {
        info = -(2);
    } else if (nrhs < 0) {
        info = -(3);
    } else if (lda < imax(1, m)) {
        info = -(5);
    } else if (ldb < imax(1, maxmn)) {
        info = -(7);
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            mm = m;
            mnthr = ilaenv(6, "ZGELSS", " ", m, n, nrhs, -(1));
            if ((m >= n) && (m >= mnthr)) {
                {
                    let q_ = zgeqrf_work_size(m, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_zgeqrf = toi((dum[1_i32]).real_part());
                {
                    let q_ = orm_query("ZUNMQR", Side::Left, Trans::ConjugateTranspose, m, nrhs, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_zunmqr = toi((dum[1_i32]).real_part());
                mm = n;
                maxwrk = imax(
                    maxwrk,
                    (n + (n * ilaenv(1, "ZGEQRF", " ", m, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    (n + (nrhs * ilaenv(1, "ZUNMQR", "LC", m, nrhs, n, -(1)))),
                );
            }
            if (m >= n) {
                {
                    let q_ = zgebrd_work_size(mm, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_zgebrd = toi((dum[1_i32]).real_part());
                {
                    let q_ =
                        zunmbr_work_size(Vect::Q, Side::Left, Trans::ConjugateTranspose, mm, nrhs);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_zunmbr = toi((dum[1_i32]).real_part());
                {
                    let q_ = zungbr_work_size(Vect::P, n, n, n);
                    dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    info = 0;
                }
                lwork_zungbr = toi((dum[1_i32]).real_part());
                maxwrk = imax(maxwrk, ((2 * n) + lwork_zgebrd));
                maxwrk = imax(maxwrk, ((2 * n) + lwork_zunmbr));
                maxwrk = imax(maxwrk, ((2 * n) + lwork_zungbr));
                maxwrk = imax(maxwrk, (n * nrhs));
                minwrk = ((2 * n) + imax(nrhs, m));
            }
            if (n > m) {
                minwrk = ((2 * m) + imax(nrhs, n));
                if (n >= mnthr) {
                    {
                        let q_ = zgelqf_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zgelqf = toi((dum[1_i32]).real_part());
                    {
                        let q_ = zgebrd_work_size(m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zgebrd = toi((dum[1_i32]).real_part());
                    {
                        let q_ = zunmbr_work_size(
                            Vect::Q,
                            Side::Left,
                            Trans::ConjugateTranspose,
                            m,
                            nrhs,
                        );
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zunmbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ = zungbr_work_size(Vect::P, m, m, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zungbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ =
                            orm_query("ZUNMLQ", Side::Left, Trans::ConjugateTranspose, n, nrhs, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zunmlq = toi((dum[1_i32]).real_part());
                    maxwrk = (m + lwork_zgelqf);
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_zgebrd));
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_zunmbr));
                    maxwrk = imax(maxwrk, (((3 * m) + (m * m)) + lwork_zungbr));
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (m + lwork_zunmlq));
                } else {
                    {
                        let q_ = zgebrd_work_size(m, n);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zgebrd = toi((dum[1_i32]).real_part());
                    {
                        let q_ = zunmbr_work_size(
                            Vect::Q,
                            Side::Left,
                            Trans::ConjugateTranspose,
                            m,
                            nrhs,
                        );
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zunmbr = toi((dum[1_i32]).real_part());
                    {
                        let q_ = zungbr_work_size(Vect::P, m, n, m);
                        dum.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                        info = 0;
                    }
                    lwork_zungbr = toi((dum[1_i32]).real_part());
                    maxwrk = ((2 * m) + lwork_zgebrd);
                    maxwrk = imax(maxwrk, ((2 * m) + lwork_zunmbr));
                    maxwrk = imax(maxwrk, ((2 * m) + lwork_zungbr));
                    maxwrk = imax(maxwrk, (n * nrhs));
                }
            }
            maxwrk = imax(minwrk, maxwrk);
        }
        work[1_i32] = T::from_real(fr(maxwrk));
        if ((lwork < minwrk) && !(lquery)) {
            info = -(12);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rank, info));
        }
    } else if lquery {
        {
            return Ok((rank, info));
        }
    }
    if ((m == 0) || (n == 0)) {
        rank = 0;
        {
            return Ok((rank, info));
        }
    }
    eps = dlamch(MachineParam::Precision);
    sfmin = dlamch(MachineParam::SafeMin);
    smlnum = (sfmin / eps);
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
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlaset(None, minmn, 1, zero, zero, &mut w2_, minmn);
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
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
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                iwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    zgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - iwork) + 1).max(1);
                    let mut w4_ = vwin(work, (iwork - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmqr(
                        Side::Left,
                        Trans::ConjugateTranspose,
                        m,
                        nrhs,
                        n,
                        a,
                        lda,
                        &w2_,
                        b,
                        ldb,
                        &mut w4_,
                    )?;
                    info = 0;
                    vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
                }
                if (n > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (lda).max(1),
                            (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                .max(1)
                                + (lda).max(1)
                                - 1)
                                / (lda).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                        );
                        let w2_o = w2_.clone();
                        zlaset(
                            Some(Uplo::Lower),
                            (n - 1),
                            (n - 1),
                            czero,
                            czero,
                            &mut w2_,
                            lda,
                        );
                        mput_(
                            a,
                            (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n - 1))),
                            &w2_,
                            &w2_o,
                        );
                    }
                }
            }
            ie = 1;
            itauq = 1;
            itaup = (itauq + n);
            iwork = (itaup + n);
            {
                let w2_n = (imin((mm), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((mm), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((mm), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                zgebrd(mm, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((mm), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((mm), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((mm), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    mm,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zungbr(Vect::P, n, n, n, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            irwork = (ie + n);
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = zbdsqr(
                    Uplo::Upper,
                    n,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (n))), &w4_, &w4_o);
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            zdrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            zlaset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    zgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        n,
                        cone,
                        a,
                        lda,
                        b,
                        ldb,
                        czero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    zlacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (n))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            zgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                n,
                                cone,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                czero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            zlacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                        ),
                    );
                    zgemv(
                        Trans::ConjugateTranspose,
                        n,
                        n,
                        cone,
                        a,
                        lda,
                        &w2_,
                        1,
                        czero,
                        work,
                        1,
                    )?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zcopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
            }
        } else if ((n >= mnthr)
            && (lwork >= (((3 * m) + (m * m)) + imax(imax(m, nrhs), (n - (2 * m))))))
        {
            ldwork = m;
            if (lwork >= (((3 * m) + (m * lda)) + imax(imax(m, nrhs), (n - (2 * m))))) {
                ldwork = lda;
            }
            itau = 1;
            iwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            il = iwork;
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                zlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, ldwork);
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - ((il + ldwork) - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                zlaset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    ldwork,
                );
                mput_(
                    work,
                    ((il + ldwork) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            ie = 1;
            itauq = (il + (ldwork * m));
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - iwork) + 1).max(1);
                let mut w10_ = vwin(work, (iwork - 1), w10_n);
                let w10_o = w10_.clone();
                zgebrd(
                    m, m, &mut w2_, ldwork, s, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (iwork - 1), w10_n, &w10_, &w10_o);
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                zunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    m,
                    &w2_,
                    ldwork,
                    &w4_,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (w2_ld, w2_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(work, (il - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = ((lwork - iwork) + 1).max(1);
                let mut w6_ = vwin(work, (iwork - 1), w6_n);
                let w6_o = w6_.clone();
                zungbr(Vect::P, m, m, m, &mut w2_, ldwork, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    work,
                    (il - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (iwork - 1), w6_n, &w6_, &w6_o);
            }
            irwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldwork).max(1),
                    (((work.len() as i32 - (il - 1)).max(1) + (ldwork).max(1) - 1)
                        / (ldwork).max(1))
                    .max(1),
                );
                let mut w4_ = mwin(work, (il - 1), w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = zbdsqr(
                    Uplo::Upper,
                    m,
                    m,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    &mut w4_,
                    ldwork,
                    a,
                    lda,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(
                    work,
                    (il - 1),
                    w4_ld,
                    i32::min(w4_c, i32::max(1, (m))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            zdrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            zlaset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            iwork = (il + (m * ldwork));
            if ((lwork >= (((ldb * nrhs) + iwork) - 1)) && (nrhs > 1)) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, i32::max((m), (m))),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - (iwork - 1)).max(1) + (ldb).max(1) - 1)
                            / (ldb).max(1))
                        .max(1),
                    );
                    let mut w4_ = mwin(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                    );
                    let w4_o = w4_.clone();
                    zgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        m,
                        nrhs,
                        m,
                        cone,
                        &w2_,
                        ldwork,
                        b,
                        ldb,
                        czero,
                        &mut w4_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        (iwork - 1),
                        w4_ld,
                        i32::min(w4_c, i32::max(1, (nrhs))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        (iwork - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    zlacpy(None, m, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (((lwork - iwork) + 1) / m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldwork).max(1);
                            let w2_ = mwin(
                                work,
                                (il - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, i32::max((m), (m))),
                                ),
                            );
                            let w4_ld = (ldb).max(1);
                            let w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w4_ld
                                        - 1)
                                        / w4_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w6_ld, w6_c) = (
                                (m).max(1),
                                (((work.len() as i32 - (iwork - 1)).max(1) + (m).max(1) - 1)
                                    / (m).max(1))
                                .max(1),
                            );
                            let mut w6_ =
                                mwin(work, (iwork - 1), w6_ld, i32::min(w6_c, i32::max(1, (bl))));
                            let w6_o = w6_.clone();
                            zgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                m,
                                bl,
                                m,
                                cone,
                                &w2_,
                                ldwork,
                                &w4_,
                                ldb,
                                czero,
                                &mut w6_,
                                m,
                            )?;
                            mput_(
                                work,
                                (iwork - 1),
                                w6_ld,
                                i32::min(w6_c, i32::max(1, (bl))),
                                &w6_,
                                &w6_o,
                            );
                        }
                        {
                            let w2_ld = (m).max(1);
                            let w2_ = mwin(
                                work,
                                (iwork - 1),
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - (iwork - 1)).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            zlacpy(None, m, bl, &w2_, m, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ld = (ldwork).max(1);
                    let w2_ = mwin(
                        work,
                        (il - 1),
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (m)),
                        ),
                    );
                    let w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(
                            b.len() as i32 - (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w6_n = (1 + ((imax((m), (m)) - 1) * i32::abs((1)))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w6_o = w6_.clone();
                    zgemv(
                        Trans::ConjugateTranspose,
                        m,
                        m,
                        cone,
                        &w2_,
                        ldwork,
                        &w4_,
                        1,
                        czero,
                        &mut w6_,
                        1,
                    )?;
                    vput_(
                        work,
                        (iwork - 1),
                        i32::min(w6_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (iwork - 1),
                        i32::min(
                            work.len() as i32 - (iwork - 1),
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                    let mut w4_ = vwin(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                    );
                    let w4_o = w4_.clone();
                    zcopy(m, &w2_, 1, &mut w4_, 1);
                    vput_(
                        b,
                        (1 - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldb).max(1),
                    (((b.len() as i32 - ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                        .max(1)
                        + (ldb).max(1)
                        - 1)
                        / (ldb).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                );
                let w2_o = w2_.clone();
                zlaset(None, (n - m), nrhs, czero, czero, &mut w2_, ldb);
                mput_(
                    b,
                    ((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (nrhs))),
                    &w2_,
                    &w2_o,
                );
            }
            iwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zunmlq(
                    Side::Left,
                    Trans::ConjugateTranspose,
                    n,
                    nrhs,
                    m,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
        } else {
            ie = 1;
            itauq = 1;
            itaup = (itauq + m);
            iwork = (itaup + m);
            {
                let w2_n = (imin((m), (n)) - 1).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = ((lwork - iwork) + 1).max(1);
                let mut w8_ = vwin(work, (iwork - 1), w8_n);
                let w8_o = w8_.clone();
                zgebrd(m, n, a, lda, s, &mut w2_, &mut w4_, &mut w6_, &mut w8_)?;
                info = 0;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (iwork - 1), w8_n, &w8_, &w8_o);
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zunmbr(
                    Vect::Q,
                    Side::Left,
                    Trans::ConjugateTranspose,
                    m,
                    nrhs,
                    n,
                    a,
                    lda,
                    &w2_,
                    b,
                    ldb,
                    &mut w4_,
                )?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = ((lwork - iwork) + 1).max(1);
                let mut w4_ = vwin(work, (iwork - 1), w4_n);
                let w4_o = w4_.clone();
                zungbr(Vect::P, m, n, m, a, lda, &w2_, &mut w4_)?;
                info = 0;
                vput_(work, (iwork - 1), w4_n, &w4_, &w4_o);
            }
            irwork = (ie + m);
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (1).max(1),
                    (((dum.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );
                let mut w4_ = mwin(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (irwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (irwork - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = zbdsqr(
                    Uplo::Lower,
                    m,
                    n,
                    0,
                    nrhs,
                    s,
                    &mut w2_,
                    a,
                    lda,
                    &mut w4_,
                    1,
                    b,
                    ldb,
                    &mut w6_,
                )?;
                info = r_;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                mput_(dum, 0, w4_ld, i32::min(w4_c, i32::max(1, (m))), &w4_, &w4_o);
                vput_(rwork, (irwork - 1), w6_n, &w6_, &w6_o);
            }
            if (info != 0) {
                break 'l70;
            }
            thr = fmax((rcond * s[1_i32]), sfmin);
            if (rcond < zero) {
                thr = fmax((eps * s[1_i32]), sfmin);
            }
            rank = 0;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    if (s[i] > thr) {
                        {
                            let w2_n = (1 + (((nrhs) - 1) * i32::abs((ldb)))).max(1);
                            let mut w2_ = vwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                            );
                            let w2_o = w2_.clone();
                            zdrscl(nrhs, s[i], &mut w2_, ldb);
                            vput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                i32::min(w2_n, i32::max(1, 1 + ((nrhs) - 1) * i32::abs((ldb)))),
                                &w2_,
                                &w2_o,
                            );
                        }
                        rank = (rank + 1);
                    } else {
                        {
                            let (w2_ld, w2_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w2_ = mwin(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                            );
                            let w2_o = w2_.clone();
                            zlaset(None, 1, nrhs, czero, czero, &mut w2_, ldb);
                            mput_(
                                b,
                                (i - 1 + (1 - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(w2_c, i32::max(1, (nrhs))),
                                &w2_,
                                &w2_o,
                            );
                        }
                    }

                    i += st_;
                }
            }
            if ((lwork >= (ldb * nrhs)) && (nrhs > 1)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldb).max(1),
                        (((work.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
                    );
                    let mut w2_ = mwin(work, 0, w2_ld, i32::min(w2_c, i32::max(1, (nrhs))));
                    let w2_o = w2_.clone();
                    zgemm(
                        Trans::ConjugateTranspose,
                        Trans::NoTranspose,
                        n,
                        nrhs,
                        m,
                        cone,
                        a,
                        lda,
                        b,
                        ldb,
                        czero,
                        &mut w2_,
                        ldb,
                    )?;
                    mput_(
                        work,
                        0,
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (nrhs))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (ldb).max(1);
                    let w2_ = mwin(
                        work,
                        0,
                        w2_ld,
                        i32::min(
                            ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                            i32::max(1, (nrhs)),
                        ),
                    );
                    zlacpy(None, n, nrhs, &w2_, ldb, b, ldb);
                }
            } else if (nrhs > 1) {
                chunk = (lwork / n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, chunk);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        bl = imin(((nrhs - i) + 1), chunk);
                        {
                            let w2_ld = (ldb).max(1);
                            let w2_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w2_ld,
                                i32::min(
                                    ((b.len() as i32
                                        - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                        .max(1)
                                        + w2_ld
                                        - 1)
                                        / w2_ld,
                                    i32::max(1, i32::max((bl), (m))),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (n).max(1),
                                (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w4_ = mwin(work, 0, w4_ld, i32::min(w4_c, i32::max(1, (bl))));
                            let w4_o = w4_.clone();
                            zgemm(
                                Trans::ConjugateTranspose,
                                Trans::NoTranspose,
                                n,
                                bl,
                                m,
                                cone,
                                a,
                                lda,
                                &w2_,
                                ldb,
                                czero,
                                &mut w4_,
                                n,
                            )?;
                            mput_(
                                work,
                                0,
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        {
                            let w2_ld = (n).max(1);
                            let w2_ = mwin(
                                work,
                                0,
                                w2_ld,
                                i32::min(
                                    ((work.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                                    i32::max(1, (bl)),
                                ),
                            );
                            let (w4_ld, w4_c) = (
                                (ldb).max(1),
                                (((b.len() as i32
                                    - (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldb).max(1)
                                    - 1)
                                    / (ldb).max(1))
                                .max(1),
                            );
                            let mut w4_ = mwin(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                            );
                            let w4_o = w4_.clone();
                            zlacpy(None, n, bl, &w2_, n, &mut w4_, ldb);
                            mput_(
                                b,
                                (1 - 1 + (i - 1) * (b.get_shape()[0] as i32)),
                                w4_ld,
                                i32::min(w4_c, i32::max(1, (bl))),
                                &w4_,
                                &w4_o,
                            );
                        }

                        i += st_;
                    }
                }
            } else if (nrhs == 1) {
                {
                    let w2_ = vwin(
                        b,
                        0,
                        i32::min(
                            b.len() as i32 - 0,
                            i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                        ),
                    );
                    zgemv(
                        Trans::ConjugateTranspose,
                        m,
                        n,
                        cone,
                        a,
                        lda,
                        &w2_,
                        1,
                        czero,
                        work,
                        1,
                    )?;
                }
                {
                    let w2_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                    let mut w2_ = vwin(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                    );
                    let w2_o = w2_.clone();
                    zcopy(n, work, 1, &mut w2_, 1);
                    vput_(
                        b,
                        0,
                        i32::min(w2_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                        &w2_,
                        &w2_o,
                    );
                }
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
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    minmn,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }

    work[1_i32] = T::from_real(fr(maxwrk));
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}
