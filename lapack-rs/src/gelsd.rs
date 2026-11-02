//! Minimum-norm least squares by the divide-and-conquer SVD: `gelsd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the minimum-norm solution to `min ||A*X - B||` using the singular value decomposition of `A` by divide and conquer, with singular values below `rcond * s(1)` treated as zero.
//!
//! # Arguments
//! The matrices, `s`, `rcond`, `work` (whose length is `lwork`), `rwork` (complex) and `iwork`.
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

use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::gebrd::{cgebrd, dgebrd, sgebrd, zgebrd};
use crate::gelqf::{cgelqf, dgelqf, sgelqf, zgelqf};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin, wview};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lals::{clalsd, dlalsd, slalsd, zlalsd};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;
use crate::ormbr::{cunmbr, dormbr, sormbr, zunmbr};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::roundup_lwork::sroundup_lwork;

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

/// Real Single Precision implementation of `sgelsd`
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
pub fn sgelsd(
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
    mut iwork: &mut Fa<i32>,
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
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nwork: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut wlalsd: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut smlnum: f32 = zero;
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
        liwork = 1;
        if (minmn > 0) {
            smlsiz = ilaenv(9, "SGELSD", " ", 0, 0, 0, 0);
            mnthr = ilaenv(6, "SGELSD", " ", m, n, nrhs, -(1));
            nlvl = imax(
                (toi(((fr(minmn) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1),
                0,
            );
            liwork = (((3 * minmn) * nlvl) + (11 * minmn));
            mm = m;
            if ((m >= n) && (m >= mnthr)) {
                mm = n;
                maxwrk = imax(
                    maxwrk,
                    (n + (n * ilaenv(1, "SGEQRF", " ", m, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    (n + (nrhs * ilaenv(1, "SORMQR", "LT", m, nrhs, n, -(1)))),
                );
            }
            if (m >= n) {
                maxwrk = imax(
                    maxwrk,
                    ((3 * n) + ((mm + n) * ilaenv(1, "SGEBRD", " ", mm, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((3 * n) + (nrhs * ilaenv(1, "SORMBR", "QLT", mm, nrhs, n, -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((3 * n) + ((n - 1) * ilaenv(1, "SORMBR", "PLN", n, nrhs, n, -(1)))),
                );
                wlalsd = (((((9 * n) + ((2 * n) * smlsiz)) + ((8 * n) * nlvl)) + (n * nrhs))
                    + ((smlsiz + 1) * (smlsiz + 1)));
                maxwrk = imax(maxwrk, ((3 * n) + wlalsd));
                minwrk = imax(imax(((3 * n) + mm), ((3 * n) + nrhs)), ((3 * n) + wlalsd));
            }
            if (n > m) {
                wlalsd = (((((9 * m) + ((2 * m) * smlsiz)) + ((8 * m) * nlvl)) + (m * nrhs))
                    + ((smlsiz + 1) * (smlsiz + 1)));
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "SGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((2 * m) * ilaenv(1, "SGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + (nrhs * ilaenv(1, "SORMBR", "QLT", m, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((m - 1) * ilaenv(1, "SORMBR", "PLN", m, nrhs, m, -(1)))),
                    );
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(
                        maxwrk,
                        (m + (nrhs * ilaenv(1, "SORMLQ", "LT", n, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + wlalsd));
                    maxwrk = imax(
                        maxwrk,
                        (((4 * m) + (m * m))
                            + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                    );
                } else {
                    maxwrk = ((3 * m) + ((n + m) * ilaenv(1, "SGEBRD", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((3 * m) + (nrhs * ilaenv(1, "SORMBR", "QLT", m, nrhs, n, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        ((3 * m) + (m * ilaenv(1, "SORMBR", "PLN", n, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(maxwrk, ((3 * m) + wlalsd));
                }
                minwrk = imax(imax(((3 * m) + nrhs), ((3 * m) + m)), ((3 * m) + wlalsd));
            }
        }
        minwrk = imin(minwrk, maxwrk);
        work[1_i32] = {
            let r_ = sroundup_lwork(maxwrk);
            r_
        };
        iwork[1_i32] = liwork;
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
        let ow2_ = 0;

        let r_ = slange(
            Norm::Max,
            m,
            n,
            a,
            lda,
            &mut wview(work.get_data_mut(), ow2_),
        );
        r_
    };
    iascl = 0;
    'l10: {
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
                    (1).max(1),
                    (((s.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slaset(
                        None,
                        minmn,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        1,
                    );
                }
            }
            rank = 0;
            break 'l10;
        }
        bnrm = {
            let ow2_ = 0;

            let r_ = slange(
                Norm::Max,
                m,
                nrhs,
                b,
                ldb,
                &mut wview(work.get_data_mut(), ow2_),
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
        if (m < n) {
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    slaset(
                        None,
                        (n - m),
                        nrhs,
                        zero,
                        zero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
        }
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                nwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    sgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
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

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                                    .min(a.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - 1)))) as usize,
                            );
                            slaset(
                                Some(Uplo::Lower),
                                (n - 1),
                                (n - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                                lda,
                            );
                        }
                    }
                }
            }
            ie = 1;
            itauq = (ie + n);
            itaup = (itauq + n);
            nwork = (itaup + n);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                );
                let w6_o = w6_.clone();
                let t_ = slalsd(
                    Uplo::Upper,
                    smlsiz,
                    n,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                sormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
                    n,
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
            }
        } else if ((n >= mnthr)
            && (lwork
                >= (((4 * m) + (m * m))
                    + imax(
                        imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m))),
                        wlalsd,
                    ))))
        {
            ldwork = m;
            if (lwork
                >= imax(
                    imax(
                        (((4 * m) + (m * lda))
                            + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                        (((m * lda) + m) + (m * nrhs)),
                    ),
                    (((4 * m) + (m * lda)) + wlalsd),
                ))
            {
                ldwork = lda;
            }
            itau = 1;
            nwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                sgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
            }
            il = nwork;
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

                {
                    let (o0_, l0_, c0_) = (
                        (((il + ldwork) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (m - 1)))) as usize,
                    );
                    slaset(
                        Some(Uplo::Upper),
                        (m - 1),
                        (m - 1),
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldwork,
                    );
                }
            }
            ie = (il + (ldwork * m));
            itauq = (ie + m);
            itaup = (itauq + m);
            nwork = (itaup + m);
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
                let w10_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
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
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w6_o = w6_.clone();
                let t_ = slalsd(
                    Uplo::Upper,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
                sormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    slaset(
                        None,
                        (n - m),
                        nrhs,
                        zero,
                        zero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
            nwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
        } else {
            ie = 1;
            itauq = (ie + m);
            itaup = (itauq + m);
            nwork = (itaup + m);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w6_o = w6_.clone();
                let t_ = slalsd(
                    Uplo::Lower,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                sormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        }
    }

    work[1_i32] = {
        let r_ = sroundup_lwork(maxwrk);
        r_
    };
    iwork[1_i32] = liwork;
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Real Double Precision implementation of `dgelsd`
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
pub fn dgelsd(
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
    mut iwork: &mut Fa<i32>,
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
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nwork: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut wlalsd: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut smlnum: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    minmn = imin(m, n);
    maxmn = imax(m, n);
    mnthr = ilaenv(6, "DGELSD", " ", m, n, nrhs, -(1));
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
    smlsiz = ilaenv(9, "DGELSD", " ", 0, 0, 0, 0);
    minwrk = 1;
    liwork = 1;
    minmn = imax(1, minmn);
    nlvl = imax(
        (toi(((fr(minmn) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1),
        0,
    );
    if (info == 0) {
        maxwrk = 1;
        liwork = (((3 * minmn) * nlvl) + (11 * minmn));
        mm = m;
        if ((m >= n) && (m >= mnthr)) {
            mm = n;
            maxwrk = imax(
                maxwrk,
                (n + (n * ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1)))),
            );
            maxwrk = imax(
                maxwrk,
                (n + (nrhs * ilaenv(1, "DORMQR", "LT", m, nrhs, n, -(1)))),
            );
        }
        if (m >= n) {
            maxwrk = imax(
                maxwrk,
                ((3 * n) + ((mm + n) * ilaenv(1, "DGEBRD", " ", mm, n, -(1), -(1)))),
            );
            maxwrk = imax(
                maxwrk,
                ((3 * n) + (nrhs * ilaenv(1, "DORMBR", "QLT", mm, nrhs, n, -(1)))),
            );
            maxwrk = imax(
                maxwrk,
                ((3 * n) + ((n - 1) * ilaenv(1, "DORMBR", "PLN", n, nrhs, n, -(1)))),
            );
            wlalsd = (((((9 * n) + ((2 * n) * smlsiz)) + ((8 * n) * nlvl)) + (n * nrhs))
                + ((smlsiz + 1) * (smlsiz + 1)));
            maxwrk = imax(maxwrk, ((3 * n) + wlalsd));
            minwrk = imax(imax(((3 * n) + mm), ((3 * n) + nrhs)), ((3 * n) + wlalsd));
        }
        if (n > m) {
            wlalsd = (((((9 * m) + ((2 * m) * smlsiz)) + ((8 * m) * nlvl)) + (m * nrhs))
                + ((smlsiz + 1) * (smlsiz + 1)));
            if (n >= mnthr) {
                maxwrk = (m + (m * ilaenv(1, "DGELQF", " ", m, n, -(1), -(1))));
                maxwrk = imax(
                    maxwrk,
                    (((m * m) + (4 * m)) + ((2 * m) * ilaenv(1, "DGEBRD", " ", m, m, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    (((m * m) + (4 * m)) + (nrhs * ilaenv(1, "DORMBR", "QLT", m, nrhs, m, -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    (((m * m) + (4 * m))
                        + ((m - 1) * ilaenv(1, "DORMBR", "PLN", m, nrhs, m, -(1)))),
                );
                if (nrhs > 1) {
                    maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                } else {
                    maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                }
                maxwrk = imax(
                    maxwrk,
                    (m + (nrhs * ilaenv(1, "DORMLQ", "LT", n, nrhs, m, -(1)))),
                );
                maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + wlalsd));
                maxwrk = imax(
                    maxwrk,
                    (((4 * m) + (m * m)) + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                );
            } else {
                maxwrk = ((3 * m) + ((n + m) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1))));
                maxwrk = imax(
                    maxwrk,
                    ((3 * m) + (nrhs * ilaenv(1, "DORMBR", "QLT", m, nrhs, n, -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((3 * m) + (m * ilaenv(1, "DORMBR", "PLN", n, nrhs, m, -(1)))),
                );
                maxwrk = imax(maxwrk, ((3 * m) + wlalsd));
            }
            minwrk = imax(imax(((3 * m) + nrhs), ((3 * m) + m)), ((3 * m) + wlalsd));
        }
        minwrk = imin(minwrk, maxwrk);
        work[1_i32] = fr(maxwrk);
        iwork[1_i32] = liwork;
        if ((lwork < minwrk) && !(lquery)) {
            info = -(12);
        }
    }
    'l10: {
        if (info != 0) {
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((rank, info));
            }
        } else if lquery {
            break 'l10;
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
            let ow2_ = 0;

            let r_ = dlange(
                Norm::Max,
                m,
                n,
                a,
                lda,
                &mut wview(work.get_data_mut(), ow2_),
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
            {
                let (w2_ld, w2_c) = (
                    (1).max(1),
                    (((s.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlaset(
                        None,
                        minmn,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        1,
                    );
                }
            }
            rank = 0;
            break 'l10;
        }
        bnrm = {
            let ow2_ = 0;

            let r_ = dlange(
                Norm::Max,
                m,
                nrhs,
                b,
                ldb,
                &mut wview(work.get_data_mut(), ow2_),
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
        if (m < n) {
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    dlaset(
                        None,
                        (n - m),
                        nrhs,
                        zero,
                        zero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
        }
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                nwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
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

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                                    .min(a.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Lower),
                                (n - 1),
                                (n - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                                lda,
                            );
                        }
                    }
                }
            }
            ie = 1;
            itauq = (ie + n);
            itaup = (itauq + n);
            nwork = (itaup + n);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                );
                let w6_o = w6_.clone();
                let t_ = dlalsd(
                    Uplo::Upper,
                    smlsiz,
                    n,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                dormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
                    n,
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
            }
        } else if ((n >= mnthr)
            && (lwork
                >= (((4 * m) + (m * m))
                    + imax(
                        imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m))),
                        wlalsd,
                    ))))
        {
            ldwork = m;
            if (lwork
                >= imax(
                    imax(
                        (((4 * m) + (m * lda))
                            + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                        (((m * lda) + m) + (m * nrhs)),
                    ),
                    (((4 * m) + (m * lda)) + wlalsd),
                ))
            {
                ldwork = lda;
            }
            itau = 1;
            nwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
            }
            il = nwork;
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

                {
                    let (o0_, l0_, c0_) = (
                        (((il + ldwork) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (m - 1)))) as usize,
                    );
                    dlaset(
                        Some(Uplo::Upper),
                        (m - 1),
                        (m - 1),
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldwork,
                    );
                }
            }
            ie = (il + (ldwork * m));
            itauq = (ie + m);
            itaup = (itauq + m);
            nwork = (itaup + m);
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
                let w10_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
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
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w6_o = w6_.clone();
                let t_ = dlalsd(
                    Uplo::Upper,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
                dormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    dlaset(
                        None,
                        (n - m),
                        nrhs,
                        zero,
                        zero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
            nwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
        } else {
            ie = 1;
            itauq = (ie + m);
            itaup = (itauq + m);
            nwork = (itaup + m);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(work, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (iwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w6_o = w6_.clone();
                let t_ = dlalsd(
                    Uplo::Lower,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (nwork - 1), w4_n, &w4_, &w4_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w6_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w6_,
                    &w6_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                dormbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        }
    }

    work[1_i32] = fr(maxwrk);
    iwork[1_i32] = liwork;
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Single Precision implementation of `cgelsd`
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
pub fn cgelsd(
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
    mut iwork: &mut Fa<i32>,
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
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nrwork: i32 = 0;
    let mut nwork: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut bnrm: f32 = zero;
    let mut eps: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut smlnum: f32 = zero;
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
        liwork = 1;
        lrwork = 1;
        if (minmn > 0) {
            smlsiz = ilaenv(9, "CGELSD", " ", 0, 0, 0, 0);
            mnthr = ilaenv(6, "CGELSD", " ", m, n, nrhs, -(1));
            nlvl = imax(
                (toi(((fr(minmn) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1),
                0,
            );
            liwork = (((3 * minmn) * nlvl) + (11 * minmn));
            mm = m;
            if ((m >= n) && (m >= mnthr)) {
                mm = n;
                maxwrk = imax(maxwrk, (n * ilaenv(1, "CGEQRF", " ", m, n, -(1), -(1))));
                maxwrk = imax(maxwrk, (nrhs * ilaenv(1, "CUNMQR", "LC", m, nrhs, n, -(1))));
            }
            if (m >= n) {
                lrwork = (((((10 * n) + ((2 * n) * smlsiz)) + ((8 * n) * nlvl))
                    + ((3 * smlsiz) * nrhs))
                    + imax(
                        ((smlsiz + 1) * (smlsiz + 1)),
                        ((n * (1 + nrhs)) + (2 * nrhs)),
                    ));
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + ((mm + n) * ilaenv(1, "CGEBRD", " ", mm, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + (nrhs * ilaenv(1, "CUNMBR", "QLC", mm, nrhs, n, -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + ((n - 1) * ilaenv(1, "CUNMBR", "PLN", n, nrhs, n, -(1)))),
                );
                maxwrk = imax(maxwrk, ((2 * n) + (n * nrhs)));
                minwrk = imax(((2 * n) + mm), ((2 * n) + (n * nrhs)));
            }
            if (n > m) {
                lrwork = (((((10 * m) + ((2 * m) * smlsiz)) + ((8 * m) * nlvl))
                    + ((3 * smlsiz) * nrhs))
                    + imax(
                        ((smlsiz + 1) * (smlsiz + 1)),
                        ((n * (1 + nrhs)) + (2 * nrhs)),
                    ));
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "CGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((2 * m) * ilaenv(1, "CGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + (nrhs * ilaenv(1, "CUNMBR", "QLC", m, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((m - 1) * ilaenv(1, "CUNMLQ", "LC", n, nrhs, m, -(1)))),
                    );
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + (m * nrhs)));
                    maxwrk = imax(
                        maxwrk,
                        (((4 * m) + (m * m))
                            + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                    );
                } else {
                    maxwrk = ((2 * m) + ((n + m) * ilaenv(1, "CGEBRD", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((2 * m) + (nrhs * ilaenv(1, "CUNMBR", "QLC", m, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        ((2 * m) + (m * ilaenv(1, "CUNMBR", "PLN", n, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(maxwrk, ((2 * m) + (m * nrhs)));
                }
                minwrk = imax(((2 * m) + n), ((2 * m) + (m * nrhs)));
            }
        }
        minwrk = imin(minwrk, maxwrk);
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(maxwrk);
            r_
        });
        iwork[1_i32] = liwork;
        rwork[1_i32] = fr(lrwork);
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
        let ow2_ = 0;

        let r_ = clange(
            Norm::Max,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        );
        r_
    };
    iascl = 0;
    'l10: {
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
                    (1).max(1),
                    (((s.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slaset(
                        None,
                        minmn,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        1,
                    );
                }
            }
            rank = 0;
            break 'l10;
        }
        bnrm = {
            let ow2_ = 0;

            let r_ = clange(
                Norm::Max,
                m,
                nrhs,
                b,
                ldb,
                &mut wview(rwork.get_data_mut(), ow2_),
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
        if (m < n) {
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    claset(
                        None,
                        (n - m),
                        nrhs,
                        czero,
                        czero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
        }
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                nwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    cgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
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

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                                    .min(a.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - 1)))) as usize,
                            );
                            claset(
                                Some(Uplo::Lower),
                                (n - 1),
                                (n - 1),
                                czero,
                                czero,
                                &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                                lda,
                            );
                        }
                    }
                }
            }
            itauq = 1;
            itaup = (itauq + n);
            nwork = (itaup + n);
            ie = 1;
            nrwork = (ie + n);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (n) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                );
                let w8_o = w8_.clone();
                let t_ = clalsd(
                    Uplo::Upper,
                    smlsiz,
                    n,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (n) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                cunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
                    n,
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
            nwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                cgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
            }
            il = nwork;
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

                {
                    let (o0_, l0_, c0_) = (
                        (((il + ldwork) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (m - 1)))) as usize,
                    );
                    claset(
                        Some(Uplo::Upper),
                        (m - 1),
                        (m - 1),
                        czero,
                        czero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldwork,
                    );
                }
            }
            itauq = (il + (ldwork * m));
            itaup = (itauq + m);
            nwork = (itaup + m);
            ie = 1;
            nrwork = (ie + m);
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
                let w10_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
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
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (m) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w8_o = w8_.clone();
                let t_ = clalsd(
                    Uplo::Upper,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (m) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
                cunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    claset(
                        None,
                        (n - m),
                        nrhs,
                        czero,
                        czero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
            nwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            nwork = (itaup + m);
            ie = 1;
            nrwork = (ie + m);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (m) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w8_o = w8_.clone();
                let t_ = clalsd(
                    Uplo::Lower,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (m) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                cunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    slascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        }
    }

    work[1_i32] = T::from_real({
        let r_ = sroundup_lwork(maxwrk);
        r_
    });
    iwork[1_i32] = liwork;
    rwork[1_i32] = fr(lrwork);
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}

/// Complex Double Precision implementation of `zgelsd`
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
pub fn zgelsd(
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
    mut iwork: &mut Fa<i32>,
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
    let mut iascl: i32 = 0;
    let mut ibscl: i32 = 0;
    let mut ie: i32 = 0;
    let mut il: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut ldwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut maxmn: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mm: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut nlvl: i32 = 0;
    let mut nrwork: i32 = 0;
    let mut nwork: i32 = 0;
    let mut smlsiz: i32 = 0;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut bnrm: f64 = zero;
    let mut eps: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut smlnum: f64 = zero;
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
        liwork = 1;
        lrwork = 1;
        if (minmn > 0) {
            smlsiz = ilaenv(9, "ZGELSD", " ", 0, 0, 0, 0);
            mnthr = ilaenv(6, "ZGELSD", " ", m, n, nrhs, -(1));
            nlvl = imax(
                (toi(((fr(minmn) / fr((smlsiz + 1))).ln() / (lit(2.0)).ln())) + 1),
                0,
            );
            liwork = (((3 * minmn) * nlvl) + (11 * minmn));
            mm = m;
            if ((m >= n) && (m >= mnthr)) {
                mm = n;
                maxwrk = imax(maxwrk, (n * ilaenv(1, "ZGEQRF", " ", m, n, -(1), -(1))));
                maxwrk = imax(maxwrk, (nrhs * ilaenv(1, "ZUNMQR", "LC", m, nrhs, n, -(1))));
            }
            if (m >= n) {
                lrwork = (((((10 * n) + ((2 * n) * smlsiz)) + ((8 * n) * nlvl))
                    + ((3 * smlsiz) * nrhs))
                    + imax(
                        ((smlsiz + 1) * (smlsiz + 1)),
                        ((n * (1 + nrhs)) + (2 * nrhs)),
                    ));
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + ((mm + n) * ilaenv(1, "ZGEBRD", " ", mm, n, -(1), -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + (nrhs * ilaenv(1, "ZUNMBR", "QLC", mm, nrhs, n, -(1)))),
                );
                maxwrk = imax(
                    maxwrk,
                    ((2 * n) + ((n - 1) * ilaenv(1, "ZUNMBR", "PLN", n, nrhs, n, -(1)))),
                );
                maxwrk = imax(maxwrk, ((2 * n) + (n * nrhs)));
                minwrk = imax(((2 * n) + mm), ((2 * n) + (n * nrhs)));
            }
            if (n > m) {
                lrwork = (((((10 * m) + ((2 * m) * smlsiz)) + ((8 * m) * nlvl))
                    + ((3 * smlsiz) * nrhs))
                    + imax(
                        ((smlsiz + 1) * (smlsiz + 1)),
                        ((n * (1 + nrhs)) + (2 * nrhs)),
                    ));
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "ZGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((2 * m) * ilaenv(1, "ZGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + (nrhs * ilaenv(1, "ZUNMBR", "QLC", m, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (4 * m))
                            + ((m - 1) * ilaenv(1, "ZUNMLQ", "LC", n, nrhs, m, -(1)))),
                    );
                    if (nrhs > 1) {
                        maxwrk = imax(maxwrk, (((m * m) + m) + (m * nrhs)));
                    } else {
                        maxwrk = imax(maxwrk, ((m * m) + (2 * m)));
                    }
                    maxwrk = imax(maxwrk, (((m * m) + (4 * m)) + (m * nrhs)));
                    maxwrk = imax(
                        maxwrk,
                        (((4 * m) + (m * m))
                            + imax(imax(imax(m, ((2 * m) - 4)), nrhs), (n - (3 * m)))),
                    );
                } else {
                    maxwrk = ((2 * m) + ((n + m) * ilaenv(1, "ZGEBRD", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((2 * m) + (nrhs * ilaenv(1, "ZUNMBR", "QLC", m, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(
                        maxwrk,
                        ((2 * m) + (m * ilaenv(1, "ZUNMBR", "PLN", n, nrhs, m, -(1)))),
                    );
                    maxwrk = imax(maxwrk, ((2 * m) + (m * nrhs)));
                }
                minwrk = imax(((2 * m) + n), ((2 * m) + (m * nrhs)));
            }
        }
        minwrk = imin(minwrk, maxwrk);
        work[1_i32] = T::from_real(fr(maxwrk));
        iwork[1_i32] = liwork;
        rwork[1_i32] = fr(lrwork);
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
        let ow2_ = 0;

        let r_ = zlange(
            Norm::Max,
            m,
            n,
            a,
            lda,
            &mut wview(rwork.get_data_mut(), ow2_),
        );
        r_
    };
    iascl = 0;
    'l10: {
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
                    (1).max(1),
                    (((s.len() as i32 - 0).max(1) + (1).max(1) - 1) / (1).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlaset(
                        None,
                        minmn,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        1,
                    );
                }
            }
            rank = 0;
            break 'l10;
        }
        bnrm = {
            let ow2_ = 0;

            let r_ = zlange(
                Norm::Max,
                m,
                nrhs,
                b,
                ldb,
                &mut wview(rwork.get_data_mut(), ow2_),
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
        if (m < n) {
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    zlaset(
                        None,
                        (n - m),
                        nrhs,
                        czero,
                        czero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
        }
        if (m >= n) {
            mm = m;
            if (m >= mnthr) {
                mm = n;
                itau = 1;
                nwork = (itau + n);
                {
                    let w2_n = (imin((m), (n))).max(1);
                    let mut w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    zgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (itau - 1),
                        i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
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

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (a.get_shape()[0] as i32)).max(0) as usize)
                                    .min(a.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - 1)))) as usize,
                            );
                            zlaset(
                                Some(Uplo::Lower),
                                (n - 1),
                                (n - 1),
                                czero,
                                czero,
                                &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                                lda,
                            );
                        }
                    }
                }
            }
            itauq = 1;
            itaup = (itauq + n);
            nwork = (itaup + n);
            ie = 1;
            nrwork = (ie + n);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((n) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (n) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (n) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                );
                let w8_o = w8_.clone();
                let t_ = zlalsd(
                    Uplo::Upper,
                    smlsiz,
                    n,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (n) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (n) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (n) * (nlvl) + 11 * (n))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                zunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
                    n,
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
            nwork = (m + 1);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                zgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
            }
            il = nwork;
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

                {
                    let (o0_, l0_, c0_) = (
                        (((il + ldwork) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (m - 1)))) as usize,
                    );
                    zlaset(
                        Some(Uplo::Upper),
                        (m - 1),
                        (m - 1),
                        czero,
                        czero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldwork,
                    );
                }
            }
            itauq = (il + (ldwork * m));
            itaup = (itauq + m);
            nwork = (itaup + m);
            ie = 1;
            nrwork = (ie + m);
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
                let w10_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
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
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (m) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w8_o = w8_.clone();
                let t_ = zlalsd(
                    Uplo::Upper,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (m) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ld = (ldwork).max(1);
                let w2_ = mwin(
                    work,
                    (il - 1),
                    w2_ld,
                    ((work.len() as i32 - (il - 1)).max(1) + w2_ld - 1) / w2_ld,
                );
                let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w6_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w6_ =
                    FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
                zunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        (((m + 1) - 1 + (1 - 1) * (b.get_shape()[0] as i32)).max(0) as usize)
                            .min(b.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nrhs)))) as usize,
                    );
                    zlaset(
                        None,
                        (n - m),
                        nrhs,
                        czero,
                        czero,
                        &mut MatMut::new(&mut b.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldb,
                    );
                }
            }
            nwork = (itau + m);
            {
                let w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                );
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            nwork = (itaup + m);
            ie = 1;
            nrwork = (ie + m);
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
                let w8_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w8_ =
                    FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            }
            {
                let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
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
            }
            {
                let w2_n = ((m) - 1).max(1);
                let mut w2_ = vwin(rwork, (ie - 1), i32::min(w2_n, i32::max(1, (m) - 1)));
                let w2_o = w2_.clone();
                let w4_n = (work.len() as i32 - (nwork - 1)).max(1);
                let mut w4_ = vwin(work, (nwork - 1), i32::min(w4_n, i32::max(1, (m) * (nrhs))));
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - (nrwork - 1)).max(1);
                let mut w6_ = vwin(rwork, (nrwork - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (iwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                );
                let w8_o = w8_.clone();
                let t_ = zlalsd(
                    Uplo::Lower,
                    smlsiz,
                    m,
                    nrhs,
                    s,
                    &mut w2_,
                    b,
                    ldb,
                    rcond,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                )?;
                rank = t_.0;
                info = t_.1;
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w2_n, i32::max(1, (m) - 1)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (nwork - 1),
                    i32::min(w4_n, i32::max(1, (m) * (nrhs))),
                    &w4_,
                    &w4_o,
                );
                vput_(rwork, (nrwork - 1), w6_n, &w6_, &w6_o);
                vput_(
                    iwork,
                    0,
                    i32::min(w8_n, i32::max(1, 3 * (m) * (nlvl) + 11 * (m))),
                    &w8_,
                    &w8_o,
                );
            }
            if (info != 0) {
                break 'l10;
            }
            {
                let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                let w4_n = (((lwork - nwork) + 1).max(1)).min((70 * (m + n + nrhs + 1) + 4160));
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                zunmbr(
                    Vect::P,
                    Side::Left,
                    Trans::NoTranspose,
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

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        } else if (iascl == 2) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((0).max(0) as usize).min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        minmn,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        }
    }

    work[1_i32] = T::from_real(fr(maxwrk));
    iwork[1_i32] = liwork;
    rwork[1_i32] = fr(lrwork);
    {
        return Ok((rank, info));
    }

    Ok((rank, info))
}
