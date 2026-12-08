//! `dgesvdq` and its workspace query.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_min_or_max,
    unreachable_code
)]

use fortran_array::prelude::*;
use num_core::{One, Zero};

use crate::blas::iamax::idamax;
use crate::blas::lsame::lsame;
use crate::blas::nrm2::dnrm2;
use crate::blas::scal::dscal;
use crate::error::{LapackError, Result};
use crate::gelqf::{dgelqf, dgelqf_work_size};
use crate::geqp3::{dgeqp3, dgeqp3_work_size};
use crate::geqrf::{dgeqrf, dgeqrf_work_size};
use crate::gesvd::{dgesvd, dgesvd_work_size};
use crate::helpers::win::{mput_, mview, mwin, mwview, orm_query, rview, vput_, vwin, wview};
use crate::lacpy::dlacpy;
use crate::lamch::MachineParam;
use crate::lamch::dlamch;
use crate::lange::dlange;
use crate::lapmt::dlapmt;
use crate::lascl::dlascl;
use crate::laset::dlaset;
use crate::laswp::dlaswp;
use crate::options::{MatrixType, Norm, Side, SvdJob, Trans, Uplo};
use crate::ormlq::dormlq;
use crate::ormqr::dormqr;
use crate::pocon::dpocon;
use crate::roundup_lwork::droundup_lwork;

type Fa<T> = FortranArray<T>;

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

/// Real Double Precision implementation of `dgesvdq`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dgesvdq_work_size(
    joba: char,
    jobp: char,
    jobr: char,
    jobu: char,
    jobv: char,
    m: i32,
    n: i32,
    lda: i32,
    ldu: i32,
    ldv: i32,
) -> Result<(i32, f64, f64, f64)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f64> = FortranArray::new(&[zero; 2], &[2]);
    let s = &mut s_s;
    let mut u_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 2], &[2]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 2], &[2]);
    let rwork = &mut rwork_s;
    let mut numrank: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut info: i32 = 0;
    let mut ierr: i32 = 0;
    let mut iwoff: i32 = 0;
    let mut nr: i32 = 0;
    let mut n1: i32 = 0;
    let mut optratio: i32 = 0;
    let mut p: i32 = 0;
    let mut q: i32 = 0;
    let mut lwcon: i32 = 0;
    let mut lwqp3: i32 = 0;
    let mut lwrk_dgelqf: i32 = 0;
    let mut lwrk_dgesvd: i32 = 0;
    let mut lwrk_dgesvd2: i32 = 0;
    let mut lwrk_dgeqp3: i32 = 0;
    let mut lwrk_dgeqrf: i32 = 0;
    let mut lwrk_dormlq: i32 = 0;
    let mut lwrk_dormqr: i32 = 0;
    let mut lwrk_dormqr2: i32 = 0;
    let mut lwlqf: i32 = 0;
    let mut lwqrf: i32 = 0;
    let mut lwsvd: i32 = 0;
    let mut lwsvd2: i32 = 0;
    let mut lworq: i32 = 0;
    let mut lworq2: i32 = 0;
    let mut lworlq: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut minwrk2: i32 = 0;
    let mut optwrk: i32 = 0;
    let mut optwrk2: i32 = 0;
    let mut iminwrk: i32 = 0;
    let mut rminwrk: i32 = 0;
    let mut accla: bool = false;
    let mut acclm: bool = false;
    let mut acclh: bool = false;
    let mut ascaled: bool = false;
    let mut conda: bool = false;
    let mut dntwu: bool = false;
    let mut dntwv: bool = false;
    let mut lquery: bool = false;
    let mut lsvc0: bool = false;
    let mut lsvec: bool = false;
    let mut rowprm: bool = false;
    let mut rsvec: bool = false;
    let mut rtrans: bool = false;
    let mut wntua: bool = false;
    let mut wntuf: bool = false;
    let mut wntur: bool = false;
    let mut wntus: bool = false;
    let mut wntva: bool = false;
    let mut wntvr: bool = false;
    let mut big: f64 = zero;
    let mut epsln: f64 = zero;
    let mut rtmp: f64 = zero;
    let mut sconda: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let rdummy = &mut rdummy_s;
    lwork = -1;
    liwork = -1;
    lrwork = -1;
    wntus = (lsame(jobu, 'S') || lsame(jobu, 'U'));
    wntur = lsame(jobu, 'R');
    wntua = lsame(jobu, 'A');
    wntuf = lsame(jobu, 'F');
    lsvc0 = ((wntus || wntur) || wntua);
    lsvec = (lsvc0 || wntuf);
    dntwu = lsame(jobu, 'N');
    wntvr = lsame(jobv, 'R');
    wntva = (lsame(jobv, 'A') || lsame(jobv, 'V'));
    rsvec = (wntvr || wntva);
    dntwv = lsame(jobv, 'N');
    accla = lsame(joba, 'A');
    acclm = lsame(joba, 'M');
    conda = lsame(joba, 'E');
    acclh = (lsame(joba, 'H') || conda);
    rowprm = lsame(jobp, 'P');
    rtrans = lsame(jobr, 'T');
    if rowprm {
        if conda {
            iminwrk = imax(1, (((n + m) - 1) + n));
        } else {
            iminwrk = imax(1, ((n + m) - 1));
        }
        rminwrk = imax(2, m);
    } else {
        if conda {
            iminwrk = imax(1, (n + n));
        } else {
            iminwrk = imax(1, n);
        }
        rminwrk = 2;
    }
    lquery = (((liwork == -(1)) || (lwork == -(1))) || (lrwork == -(1)));
    info = 0;
    if !((accla || acclm) || acclh) {
        info = -(1);
    } else if !(rowprm || lsame(jobp, 'N')) {
        info = -(2);
    } else if !(rtrans || lsame(jobr, 'N')) {
        info = -(3);
    } else if !(lsvec || dntwu) {
        info = -(4);
    } else if (wntur && wntva) {
        info = -(5);
    } else if !(rsvec || dntwv) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (lda < imax(1, m)) {
        info = -(9);
    } else if (((ldu < 1) || (lsvc0 && (ldu < m))) || (wntuf && (ldu < n))) {
        info = -(12);
    } else if (((ldv < 1) || (rsvec && (ldv < n))) || (conda && (ldv < n))) {
        info = -(14);
    } else if ((liwork < iminwrk) && !(lquery)) {
        info = -(17);
    }
    if (info == 0) {
        lwqp3 = ((3 * n) + 1);
        if (wntus || wntur) {
            lworq = imax(n, 1);
        } else if wntua {
            lworq = imax(m, 1);
        }
        lwcon = (3 * n);
        lwsvd = imax((5 * n), 1);
        if lquery {
            {
                let q_ = dgeqp3_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                ierr = 0;
            }
            lwrk_dgeqp3 = toi(rdummy[1_i32]);
            if (wntus || wntur) {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, n, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dormqr = toi(rdummy[1_i32]);
            } else if wntua {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dormqr = toi(rdummy[1_i32]);
            } else {
                lwrk_dormqr = 0;
            }
        }
        minwrk = 2;
        optwrk = 2;
        if !(lsvec || rsvec) {
            if conda {
                minwrk = imax(imax((n + lwqp3), lwcon), lwsvd);
            } else {
                minwrk = imax((n + lwqp3), lwsvd);
            }
            if lquery {
                {
                    let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::NoVectors, n, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = imax(imax((n + lwrk_dgeqp3), (n + lwcon)), lwrk_dgesvd);
                } else {
                    optwrk = imax((n + lwrk_dgeqp3), lwrk_dgesvd);
                }
            }
        } else if (lsvec && (!(rsvec))) {
            if conda {
                minwrk = (n + imax(imax(imax(lwqp3, lwcon), lwsvd), lworq));
            } else {
                minwrk = (n + imax(imax(lwqp3, lwsvd), lworq));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = (n + imax(imax(imax(lwrk_dgeqp3, lwcon), lwrk_dgesvd), lwrk_dormqr));
                } else {
                    optwrk = (n + imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr));
                }
            }
        } else if (rsvec && (!(lsvec))) {
            if conda {
                minwrk = (n + imax(imax(lwqp3, lwcon), lwsvd));
            } else {
                minwrk = (n + imax(lwqp3, lwsvd));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = (n + imax(imax(lwrk_dgeqp3, lwcon), lwrk_dgesvd));
                } else {
                    optwrk = (n + imax(lwrk_dgeqp3, lwrk_dgesvd));
                }
            }
        } else {
            if rtrans {
                minwrk = imax(imax(lwqp3, lwsvd), lworq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwqrf = imax((n / 2), 1);
                    lwsvd2 = imax((5 * (n / 2)), 1);
                    lworq2 = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwqrf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lworq2),
                        ),
                        lworq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            } else {
                minwrk = imax(imax(lwqp3, lwsvd), lworq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwlqf = imax((n / 2), 1);
                    lwsvd2 = imax((5 * (n / 2)), 1);
                    lworlq = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwlqf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lworlq),
                        ),
                        lworq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::All, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_dgesvd = toi(rdummy[1_i32]);
                    optwrk = imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = dgeqrf_work_size(n, (n / 2));
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgeqrf = toi(rdummy[1_i32]);
                        {
                            let q_ = dgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgesvd2 = toi(rdummy[1_i32]);
                        {
                            let q_ = orm_query(
                                "DORMQR",
                                Side::Right,
                                Trans::ConjugateTranspose,
                                n,
                                n,
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dormqr2 = toi(rdummy[1_i32]);
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_dgeqp3, ((n / 2) + lwrk_dgeqrf)),
                                ((n / 2) + lwrk_dgesvd2),
                            ),
                            ((n / 2) + lwrk_dormqr2),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Leading, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_dgesvd = toi(rdummy[1_i32]);
                    optwrk = imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = dgelqf_work_size((n / 2), n);
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgelqf = toi(rdummy[1_i32]);
                        {
                            let q_ = dgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgesvd2 = toi(rdummy[1_i32]);
                        {
                            let q_ =
                                orm_query("DORMLQ", Side::Right, Trans::NoTranspose, n, n, (n / 2));
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dormlq = toi(rdummy[1_i32]);
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_dgeqp3, ((n / 2) + lwrk_dgelqf)),
                                ((n / 2) + lwrk_dgesvd2),
                            ),
                            ((n / 2) + lwrk_dormlq),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                }
            }
        }
        minwrk = imax(2, minwrk);
        optwrk = imax(2, optwrk);
        if ((lwork < minwrk) && (!(lquery))) {
            info = -(19);
        }
    }
    if (((info == 0) && (lrwork < rminwrk)) && !(lquery)) {
        info = -(21);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwrk;
        work[1_i32] = fr(optwrk);
        work[2_i32] = fr(minwrk);
        rwork[1_i32] = fr(rminwrk);
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
        }
    }
    big = dlamch(MachineParam::OverflowThreshold);
    ascaled = false;
    iwoff = 1;
    if rowprm {
        iwoff = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                rwork[p] = {
                    let w2_ld = (lda).max(1);
                    let ow2_ = (p - 1 + (1 - 1) * (a.get_shape()[0] as i32));
                    let ow4_ = 0;

                    dlange(
                        Norm::Max,
                        1,
                        n,
                        &mview(
                            a.get_data(),
                            ow2_,
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (p - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (n)),
                            ),
                        ),
                        lda,
                        &mut wview(rdummy.get_data_mut(), ow4_),
                    )
                };
                if ((rwork[p] != rwork[p]) || ((rwork[p] * zero) != zero)) {
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                    {
                        return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
                    }
                }

                p += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                q = (({
                    let ow2_ = (p - 1);

                    idamax(((m - p) + 1), &rview(rwork.get_data(), ow2_), 1)
                } + p)
                    - 1);
                iwork[(n + p)] = q;
                if (p != q) {
                    rtmp = rwork[p];
                    rwork[p] = rwork[q];
                    rwork[q] = rtmp;
                }

                p += st_;
            }
        }
        if (rwork[1_i32] == zero) {
            numrank = 0;
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((s.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlaset(
                        None,
                        n,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        n,
                    );
                }
            }
            if wntus {
                {
                    dlaset(None, m, n, zero, one, u, ldu);
                }
            }
            if wntua {
                {
                    dlaset(None, m, m, zero, one, u, ldu);
                }
            }
            if wntva {
                {
                    dlaset(None, n, n, zero, one, v, ldv);
                }
            }
            if wntuf {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            0_usize.min(work.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (1)))) as usize,
                        );
                        dlaset(
                            None,
                            n,
                            1,
                            zero,
                            zero,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        );
                    }
                }
                {
                    dlaset(None, m, n, zero, one, u, ldu);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    iwork[p] = p;

                    p += st_;
                }
            }
            if rowprm {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), ((n + m) - 1), 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        iwork[p] = (p - n);

                        p += st_;
                    }
                }
            }
            if conda {
                rwork[1_i32] = fr(-(1));
            }
            rwork[2_i32] = fr(-(1));
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
            }
        }
        if (rwork[1_i32] > (big / (fr(m)).sqrt())) {
            {
                dlascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
                ierr = 0;
            }
            ascaled = true;
        }
        {
            let w2_ = vwin(
                iwork,
                ((n + 1) - 1),
                i32::min(
                    iwork.len() as i32 - ((n + 1) - 1),
                    i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(1)),
                ),
            );
            dlaswp(n, a, lda, 1, (m - 1), &w2_, 1);
        }
    }
    if !(rowprm) {
        rtmp = {
            let ow2_ = 0;

            dlange(
                Norm::Max,
                m,
                n,
                a,
                lda,
                &mut wview(rdummy.get_data_mut(), ow2_),
            )
        };
        if ((rtmp != rtmp) || ((rtmp * zero) != zero)) {
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
            }
        }
        if (rtmp > (big / (fr(m)).sqrt())) {
            {
                dlascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
                ierr = 0;
            }
            ascaled = true;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        p = lo_;
        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
            iwork[p] = 0;

            p += st_;
        }
    }
    {
        let w2_n = (lwork - n).max(1);
        let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        dgeqp3(m, n, a, lda, iwork, work, &mut w2_)?;
        ierr = 0;
        vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
    }
    epsln = dlamch(MachineParam::Eps);
    sfmin = dlamch(MachineParam::SafeMin);
    nr = n;
    if accla {
        nr = 1;
        rtmp = ((fr(n)).sqrt() * epsln);
        'l3002: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if ((a[(p, p)]).abs() < (rtmp * (a[(1_i32, 1_i32)]).abs())) {
                        break 'l3002;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }
    } else if acclm {
        nr = 1;
        'l3402: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if (((a[(p, p)]).abs() < (epsln * (a[((p - 1), (p - 1))]).abs()))
                        || ((a[(p, p)]).abs() < sfmin))
                    {
                        break 'l3402;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }
    } else {
        nr = 1;
        'l3502: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if ((a[(p, p)]).abs() == zero) {
                        break 'l3502;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }

        if conda {
            {
                dlacpy(Some(Uplo::Upper), n, n, a, lda, v, ldv);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    rtmp = {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        dnrm2(p, &rview(v.get_data(), ow2_), 1)
                    };
                    {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        dscal(p, (one / rtmp), &mut wview(v.get_data_mut(), ow2_), 1);
                    }

                    p += st_;
                }
            }
            if !(lsvec || rsvec) {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (iwork.len() as i32 - ((n + iwoff) - 1)).max(1);
                    let mut w4_ = vwin(iwork, ((n + iwoff) - 1), i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = dpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (nr))), &w2_, &w2_o);
                    vput_(
                        iwork,
                        ((n + iwoff) - 1),
                        i32::min(w4_n, i32::max(1, (nr))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                    let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, 3 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (iwork.len() as i32 - ((n + iwoff) - 1)).max(1);
                    let mut w4_ = vwin(iwork, ((n + iwoff) - 1), i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = dpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(
                        work,
                        ((n + 1) - 1),
                        i32::min(w2_n, i32::max(1, 3 * (nr))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        iwork,
                        ((n + iwoff) - 1),
                        i32::min(w4_n, i32::max(1, (nr))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            sconda = (one / (rtmp).sqrt());
        }
    }
    if wntur {
        n1 = nr;
    } else if (wntus || wntuf) {
        n1 = n;
    } else if wntua {
        n1 = m;
    }
    if !(rsvec || lsvec) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(n, nr), 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            a[(q, p)] = a[(p, q)];
                            if (q <= nr) {
                                a[(p, q)] = zero;
                            }

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            {
                let w2_n = (lwork).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::NoVectors,
                    n,
                    nr,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    v,
                    ldv,
                    &mut w2_,
                )?;
                info = r_;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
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
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                            lda,
                        );
                    }
                }
            }
            {
                let w2_n = (lwork).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::NoVectors,
                    nr,
                    n,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    v,
                    ldv,
                    &mut w2_,
                )?;
                info = r_;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
    } else if (lsvec && (!(rsvec))) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            u[(q, p)] = a[(p, q)];

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (1 - 1 + (2 - 1) * (u.get_shape()[0] as i32))).max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (2 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w4_ = mwin(u, 0, w4_ld, w4_c);
                let w4_o = w4_.clone();
                let w6_n = (lwork - n).max(1);
                let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::Overwrite,
                    n,
                    nr,
                    u,
                    ldu,
                    s,
                    &mut w2_,
                    ldu,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                mput_(u, 0, w4_ld, w4_c, &w4_, &w4_o);
                vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            rtmp = u[(q, p)];
                            u[(q, p)] = u[(p, q)];
                            u[(p, q)] = rtmp;

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
        } else {
            {
                dlacpy(Some(Uplo::Upper), nr, n, a, lda, u, ldu);
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                let w2_o = w2_.clone();
                let w4_n = (lwork - n).max(1);
                let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                let r_ = dgesvd(
                    SvdJob::Overwrite,
                    SvdJob::NoVectors,
                    nr,
                    n,
                    u,
                    ldu,
                    s,
                    &mut w2_,
                    ldu,
                    v,
                    ldv,
                    &mut w4_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        if ((nr < m) && (!(wntuf))) {
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - nr),
                        nr,
                        zero,
                        zero,
                        &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldu,
                    );
                }
            }
            if (nr < n1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            nr,
                            (n1 - nr),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32
                            - ((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            (m - nr),
                            (n1 - nr),
                            zero,
                            one,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lwork - n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                dormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    work,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            }
        }
        if (rowprm && !(wntuf)) {
            {
                let w2_ = vwin(
                    iwork,
                    ((n + 1) - 1),
                    i32::min(
                        iwork.len() as i32 - ((n + 1) - 1),
                        i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(-(1))),
                    ),
                );
                dlaswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
            }
        }
    } else if (rsvec && (!(lsvec))) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            v[(q, p)] = (a[(p, q)]);

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32))).max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
            }
            if (wntvr || (nr == n)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                    );
                    let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::NoVectors,
                        n,
                        nr,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr < n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((nr + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(p, q)] = v[(q, p)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            n,
                            (n - nr),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                    );
                    let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::NoVectors,
                        n,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                {
                    dlapmt(false, n, n, v, ldv, iwork);
                }
            }
        } else {
            {
                dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
            }
            if (wntvr || (nr == n)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::NoVectors,
                        SvdJob::Overwrite,
                        nr,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n)))) as usize,
                        );
                        dlaset(
                            None,
                            (n - nr),
                            n,
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::NoVectors,
                        SvdJob::Overwrite,
                        n,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, n, n, v, ldv, iwork);
                }
            }
        }
    } else {
        if rtrans {
            if (wntvr || (nr == n)) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                v[(q, p)] = a[(p, q)];

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::All,
                        n,
                        nr,
                        v,
                        ldv,
                        s,
                        &mut w2_,
                        ldv,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr < n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((nr + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(p, q)] = v[(q, p)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = u[(q, p)];
                                u[(q, p)] = u[(p, q)];
                                u[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if ((nr < m) && !(wntuf)) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(u.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (m - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldu,
                            );
                        }
                    }
                    if (nr < n1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1
                                        + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                        .max(0) as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    zero,
                                    one,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                }
            } else {
                optratio = 2;
                if ((optratio * nr) > n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = a[(p, q)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                n,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = (lwork - n).max(1);
                        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Overwrite,
                            SvdJob::All,
                            n,
                            n,
                            v,
                            ldv,
                            s,
                            &mut w2_,
                            ldv,
                            u,
                            ldu,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    rtmp = v[(q, p)];
                                    v[(q, p)] = v[(p, q)];
                                    v[(p, q)] = rtmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    rtmp = u[(q, p)];
                                    u[(q, p)] = u[(p, q)];
                                    u[(p, q)] = rtmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if ((n < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - n),
                                    n,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (n < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        ((1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        n,
                                        (n1 - n),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((n + 1) - 1
                                            + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        (((n + 1) - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32))
                                            .max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    u[(q, (nr + p))] = a[(p, q)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 2) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 2) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nr))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (imin((n), (nr))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dgeqrf(n, nr, &mut w2_, ldu, &mut w4_, &mut w6_)?;
                        ierr = 0;
                        mput_(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nr))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = u[(p, (nr + q))];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = ((lwork - n) - nr).max(1);
                        let mut w4_ = vwin(work, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            nr,
                            nr,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                nr,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                (n - nr),
                                zero,
                                one,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let w2_ = mwin(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nr)),
                            ),
                        );
                        let w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(work.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dormqr(
                            Side::Right,
                            Trans::ConjugateTranspose,
                            n,
                            n,
                            nr,
                            &w2_,
                            ldu,
                            &w4_,
                            v,
                            ldv,
                            &mut w6_,
                        )?;
                        ierr = 0;
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((nr < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    nr,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (nr < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((nr + 1) - 1
                                            + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            (((nr + 1) - 1
                                                + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (wntvr || (nr == n)) {
                {
                    dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
                }
                if (nr > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Lower),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Leading,
                        SvdJob::Overwrite,
                        nr,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
                if ((nr < m) && !(wntuf)) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(u.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (m - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldu,
                            );
                        }
                    }
                    if (nr < n1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1
                                        + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                        .max(0) as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    zero,
                                    one,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                }
            } else {
                optratio = 2;
                if ((optratio * nr) > n) {
                    {
                        dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                n,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = (lwork - n).max(1);
                        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            n,
                            n,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((n < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - n),
                                    n,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (n < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        ((1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        n,
                                        (n1 - n),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((n + 1) - 1
                                            + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        (((n + 1) - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32))
                                            .max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let ow2_ = ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32));
                        let lw2_ = w2_ld;
                        let cw2_ = i32::min(w2_c, i32::max(1, (n)));

                        dlacpy(
                            Some(Uplo::Upper),
                            nr,
                            n,
                            a,
                            lda,
                            &mut mwview(u.get_data_mut(), ow2_, lw2_, cw2_),
                            ldu,
                        );
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 2) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 2) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (imin((nr), (n))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dgelqf(nr, n, &mut w2_, ldu, &mut w4_, &mut w6_)?;
                        ierr = 0;
                        mput_(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let ow2_ = ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32));
                        let lw2_ = w2_ld;
                        let cw2_ = i32::min(
                            ((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (nr)),
                        );

                        dlacpy(
                            Some(Uplo::Lower),
                            nr,
                            nr,
                            &mview(u.get_data(), ow2_, lw2_, cw2_),
                            ldu,
                            v,
                            ldv,
                        );
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = ((lwork - n) - nr).max(1);
                        let mut w4_ = vwin(work, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            nr,
                            nr,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                nr,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                (n - nr),
                                zero,
                                one,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let w2_ = mwin(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            ((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                        );
                        let w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(work.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dormlq(
                            Side::Right,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr,
                            &w2_,
                            ldu,
                            &w4_,
                            v,
                            ldv,
                            &mut w6_,
                        )?;
                        ierr = 0;
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((nr < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    nr,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (nr < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((nr + 1) - 1
                                            + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            (((nr + 1) - 1
                                                + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lwork - n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                dormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    work,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            }
        }
        if (rowprm && !(wntuf)) {
            {
                let w2_ = vwin(
                    iwork,
                    ((n + 1) - 1),
                    i32::min(
                        iwork.len() as i32 - ((n + 1) - 1),
                        i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(-(1))),
                    ),
                );
                dlaswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
            }
        }
    }
    p = nr;
    'l4002: {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (p, 1, -(1));
            q = lo_;
            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                if (s[q] > zero) {
                    break 'l4002;
                }
                nr -= 1;

                q += st_;
            }
        }
    }

    if (nr < n) {
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((s.len() as i32 - ((nr + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((nr + 1) - 1).max(0) as usize).min(s.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlaset(
                    None,
                    (n - nr),
                    1,
                    zero,
                    zero,
                    &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                );
            }
        }
    }
    if ascaled {
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((s.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    0_usize.min(s.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    (fr(m)).sqrt(),
                    nr,
                    1,
                    &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            ierr = 0;
        }
    }
    if conda {
        rwork[1_i32] = sconda;
    }
    rwork[2_i32] = fr(p - nr);
    numrank = nr;
    {
        return Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], work[2_i32], rwork[1_i32]))
}

/// Real Double Precision implementation of `dgesvdq`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dgesvdq(
    joba: char,
    jobp: char,
    jobr: char,
    jobu: char,
    jobv: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut s: &mut Fa<f64>,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut v: &mut Fa<f64>,
    ldv: i32,
    mut iwork: &mut Fa<i32>,
    mut work: &mut Fa<f64>,
    mut rwork: &mut Fa<f64>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut numrank: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut info: i32 = 0;
    let mut ierr: i32 = 0;
    let mut iwoff: i32 = 0;
    let mut nr: i32 = 0;
    let mut n1: i32 = 0;
    let mut optratio: i32 = 0;
    let mut p: i32 = 0;
    let mut q: i32 = 0;
    let mut lwcon: i32 = 0;
    let mut lwqp3: i32 = 0;
    let mut lwrk_dgelqf: i32 = 0;
    let mut lwrk_dgesvd: i32 = 0;
    let mut lwrk_dgesvd2: i32 = 0;
    let mut lwrk_dgeqp3: i32 = 0;
    let mut lwrk_dgeqrf: i32 = 0;
    let mut lwrk_dormlq: i32 = 0;
    let mut lwrk_dormqr: i32 = 0;
    let mut lwrk_dormqr2: i32 = 0;
    let mut lwlqf: i32 = 0;
    let mut lwqrf: i32 = 0;
    let mut lwsvd: i32 = 0;
    let mut lwsvd2: i32 = 0;
    let mut lworq: i32 = 0;
    let mut lworq2: i32 = 0;
    let mut lworlq: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut minwrk2: i32 = 0;
    let mut optwrk: i32 = 0;
    let mut optwrk2: i32 = 0;
    let mut iminwrk: i32 = 0;
    let mut rminwrk: i32 = 0;
    let mut accla: bool = false;
    let mut acclm: bool = false;
    let mut acclh: bool = false;
    let mut ascaled: bool = false;
    let mut conda: bool = false;
    let mut dntwu: bool = false;
    let mut dntwv: bool = false;
    let mut lquery: bool = false;
    let mut lsvc0: bool = false;
    let mut lsvec: bool = false;
    let mut rowprm: bool = false;
    let mut rsvec: bool = false;
    let mut rtrans: bool = false;
    let mut wntua: bool = false;
    let mut wntuf: bool = false;
    let mut wntur: bool = false;
    let mut wntus: bool = false;
    let mut wntva: bool = false;
    let mut wntvr: bool = false;
    let mut big: f64 = zero;
    let mut epsln: f64 = zero;
    let mut rtmp: f64 = zero;
    let mut sconda: f64 = zero;
    let mut sfmin: f64 = zero;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let rdummy = &mut rdummy_s;
    liwork = iwork.len() as i32;
    lwork = work.len() as i32;
    lrwork = rwork.len() as i32;
    wntus = (lsame(jobu, 'S') || lsame(jobu, 'U'));
    wntur = lsame(jobu, 'R');
    wntua = lsame(jobu, 'A');
    wntuf = lsame(jobu, 'F');
    lsvc0 = ((wntus || wntur) || wntua);
    lsvec = (lsvc0 || wntuf);
    dntwu = lsame(jobu, 'N');
    wntvr = lsame(jobv, 'R');
    wntva = (lsame(jobv, 'A') || lsame(jobv, 'V'));
    rsvec = (wntvr || wntva);
    dntwv = lsame(jobv, 'N');
    accla = lsame(joba, 'A');
    acclm = lsame(joba, 'M');
    conda = lsame(joba, 'E');
    acclh = (lsame(joba, 'H') || conda);
    rowprm = lsame(jobp, 'P');
    rtrans = lsame(jobr, 'T');
    if rowprm {
        if conda {
            iminwrk = imax(1, (((n + m) - 1) + n));
        } else {
            iminwrk = imax(1, ((n + m) - 1));
        }
        rminwrk = imax(2, m);
    } else {
        if conda {
            iminwrk = imax(1, (n + n));
        } else {
            iminwrk = imax(1, n);
        }
        rminwrk = 2;
    }
    lquery = (((liwork == -(1)) || (lwork == -(1))) || (lrwork == -(1)));
    info = 0;
    if !((accla || acclm) || acclh) {
        info = -(1);
    } else if !(rowprm || lsame(jobp, 'N')) {
        info = -(2);
    } else if !(rtrans || lsame(jobr, 'N')) {
        info = -(3);
    } else if !(lsvec || dntwu) {
        info = -(4);
    } else if (wntur && wntva) {
        info = -(5);
    } else if !(rsvec || dntwv) {
        info = -(5);
    } else if (m < 0) {
        info = -(6);
    } else if ((n < 0) || (n > m)) {
        info = -(7);
    } else if (lda < imax(1, m)) {
        info = -(9);
    } else if (((ldu < 1) || (lsvc0 && (ldu < m))) || (wntuf && (ldu < n))) {
        info = -(12);
    } else if (((ldv < 1) || (rsvec && (ldv < n))) || (conda && (ldv < n))) {
        info = -(14);
    } else if ((liwork < iminwrk) && !(lquery)) {
        info = -(17);
    }
    if (info == 0) {
        lwqp3 = ((3 * n) + 1);
        if (wntus || wntur) {
            lworq = imax(n, 1);
        } else if wntua {
            lworq = imax(m, 1);
        }
        lwcon = (3 * n);
        lwsvd = imax((5 * n), 1);
        if lquery {
            {
                let q_ = dgeqp3_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                ierr = 0;
            }
            lwrk_dgeqp3 = toi(rdummy[1_i32]);
            if (wntus || wntur) {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, n, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dormqr = toi(rdummy[1_i32]);
            } else if wntua {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, m, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dormqr = toi(rdummy[1_i32]);
            } else {
                lwrk_dormqr = 0;
            }
        }
        minwrk = 2;
        optwrk = 2;
        if !(lsvec || rsvec) {
            if conda {
                minwrk = imax(imax((n + lwqp3), lwcon), lwsvd);
            } else {
                minwrk = imax((n + lwqp3), lwsvd);
            }
            if lquery {
                {
                    let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::NoVectors, n, n);
                    rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = imax(imax((n + lwrk_dgeqp3), (n + lwcon)), lwrk_dgesvd);
                } else {
                    optwrk = imax((n + lwrk_dgeqp3), lwrk_dgesvd);
                }
            }
        } else if (lsvec && (!(rsvec))) {
            if conda {
                minwrk = (n + imax(imax(imax(lwqp3, lwcon), lwsvd), lworq));
            } else {
                minwrk = (n + imax(imax(lwqp3, lwsvd), lworq));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = (n + imax(imax(imax(lwrk_dgeqp3, lwcon), lwrk_dgesvd), lwrk_dormqr));
                } else {
                    optwrk = (n + imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr));
                }
            }
        } else if (rsvec && (!(lsvec))) {
            if conda {
                minwrk = (n + imax(imax(lwqp3, lwcon), lwsvd));
            } else {
                minwrk = (n + imax(lwqp3, lwsvd));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_dgesvd = toi(rdummy[1_i32]);
                if conda {
                    optwrk = (n + imax(imax(lwrk_dgeqp3, lwcon), lwrk_dgesvd));
                } else {
                    optwrk = (n + imax(lwrk_dgeqp3, lwrk_dgesvd));
                }
            }
        } else {
            if rtrans {
                minwrk = imax(imax(lwqp3, lwsvd), lworq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwqrf = imax((n / 2), 1);
                    lwsvd2 = imax((5 * (n / 2)), 1);
                    lworq2 = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwqrf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lworq2),
                        ),
                        lworq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            } else {
                minwrk = imax(imax(lwqp3, lwsvd), lworq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwlqf = imax((n / 2), 1);
                    lwsvd2 = imax((5 * (n / 2)), 1);
                    lworlq = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwlqf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lworlq),
                        ),
                        lworq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Overwrite, SvdJob::All, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_dgesvd = toi(rdummy[1_i32]);
                    optwrk = imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = dgeqrf_work_size(n, (n / 2));
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgeqrf = toi(rdummy[1_i32]);
                        {
                            let q_ = dgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgesvd2 = toi(rdummy[1_i32]);
                        {
                            let q_ = orm_query(
                                "DORMQR",
                                Side::Right,
                                Trans::ConjugateTranspose,
                                n,
                                n,
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dormqr2 = toi(rdummy[1_i32]);
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_dgeqp3, ((n / 2) + lwrk_dgeqrf)),
                                ((n / 2) + lwrk_dgesvd2),
                            ),
                            ((n / 2) + lwrk_dormqr2),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                } else {
                    {
                        let q_ = dgesvd_work_size(SvdJob::Leading, SvdJob::Overwrite, n, n);
                        rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_dgesvd = toi(rdummy[1_i32]);
                    optwrk = imax(imax(lwrk_dgeqp3, lwrk_dgesvd), lwrk_dormqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = dgelqf_work_size((n / 2), n);
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgelqf = toi(rdummy[1_i32]);
                        {
                            let q_ = dgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dgesvd2 = toi(rdummy[1_i32]);
                        {
                            let q_ =
                                orm_query("DORMLQ", Side::Right, Trans::NoTranspose, n, n, (n / 2));
                            rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_dormlq = toi(rdummy[1_i32]);
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_dgeqp3, ((n / 2) + lwrk_dgelqf)),
                                ((n / 2) + lwrk_dgesvd2),
                            ),
                            ((n / 2) + lwrk_dormlq),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                }
            }
        }
        minwrk = imax(2, minwrk);
        optwrk = imax(2, optwrk);
        if ((lwork < minwrk) && (!(lquery))) {
            info = -(19);
        }
    }
    if (((info == 0) && (lrwork < rminwrk)) && !(lquery)) {
        info = -(21);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((numrank, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwrk;
        work[1_i32] = fr(optwrk);
        work[2_i32] = fr(minwrk);
        rwork[1_i32] = fr(rminwrk);
        {
            return Ok((numrank, info));
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok((numrank, info));
        }
    }
    big = dlamch(MachineParam::OverflowThreshold);
    ascaled = false;
    iwoff = 1;
    if rowprm {
        iwoff = m;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                rwork[p] = {
                    let w2_ld = (lda).max(1);
                    let ow2_ = (p - 1 + (1 - 1) * (a.get_shape()[0] as i32));
                    let ow4_ = 0;

                    dlange(
                        Norm::Max,
                        1,
                        n,
                        &mview(
                            a.get_data(),
                            ow2_,
                            w2_ld,
                            i32::min(
                                ((a.len() as i32 - (p - 1 + (1 - 1) * (a.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (n)),
                            ),
                        ),
                        lda,
                        &mut wview(rdummy.get_data_mut(), ow4_),
                    )
                };
                if ((rwork[p] != rwork[p]) || ((rwork[p] * zero) != zero)) {
                    info = -(8);
                    return Err(LapackError::invalid_argument(-(info), "invalid argument"));
                    {
                        return Ok((numrank, info));
                    }
                }

                p += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - 1), 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                q = (({
                    let ow2_ = (p - 1);

                    idamax(((m - p) + 1), &rview(rwork.get_data(), ow2_), 1)
                } + p)
                    - 1);
                iwork[(n + p)] = q;
                if (p != q) {
                    rtmp = rwork[p];
                    rwork[p] = rwork[q];
                    rwork[q] = rtmp;
                }

                p += st_;
            }
        }
        if (rwork[1_i32] == zero) {
            numrank = 0;
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((s.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (1)))) as usize,
                    );
                    dlaset(
                        None,
                        n,
                        1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        n,
                    );
                }
            }
            if wntus {
                {
                    dlaset(None, m, n, zero, one, u, ldu);
                }
            }
            if wntua {
                {
                    dlaset(None, m, m, zero, one, u, ldu);
                }
            }
            if wntva {
                {
                    dlaset(None, n, n, zero, one, v, ldv);
                }
            }
            if wntuf {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((work.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            0_usize.min(work.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (1)))) as usize,
                        );
                        dlaset(
                            None,
                            n,
                            1,
                            zero,
                            zero,
                            &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        );
                    }
                }
                {
                    dlaset(None, m, n, zero, one, u, ldu);
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    iwork[p] = p;

                    p += st_;
                }
            }
            if rowprm {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((n + 1), ((n + m) - 1), 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        iwork[p] = (p - n);

                        p += st_;
                    }
                }
            }
            if conda {
                rwork[1_i32] = fr(-(1));
            }
            rwork[2_i32] = fr(-(1));
            {
                return Ok((numrank, info));
            }
        }
        if (rwork[1_i32] > (big / (fr(m)).sqrt())) {
            {
                dlascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
                ierr = 0;
            }
            ascaled = true;
        }
        {
            let w2_ = vwin(
                iwork,
                ((n + 1) - 1),
                i32::min(
                    iwork.len() as i32 - ((n + 1) - 1),
                    i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(1)),
                ),
            );
            dlaswp(n, a, lda, 1, (m - 1), &w2_, 1);
        }
    }
    if !(rowprm) {
        rtmp = {
            let ow2_ = 0;

            dlange(
                Norm::Max,
                m,
                n,
                a,
                lda,
                &mut wview(rdummy.get_data_mut(), ow2_),
            )
        };
        if ((rtmp != rtmp) || ((rtmp * zero) != zero)) {
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((numrank, info));
            }
        }
        if (rtmp > (big / (fr(m)).sqrt())) {
            {
                dlascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
                ierr = 0;
            }
            ascaled = true;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        p = lo_;
        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
            iwork[p] = 0;

            p += st_;
        }
    }
    {
        let w2_n = (lwork - n).max(1);
        let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        dgeqp3(m, n, a, lda, iwork, work, &mut w2_)?;
        ierr = 0;
        vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
    }
    epsln = dlamch(MachineParam::Eps);
    sfmin = dlamch(MachineParam::SafeMin);
    nr = n;
    if accla {
        nr = 1;
        rtmp = ((fr(n)).sqrt() * epsln);
        'l3002: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if ((a[(p, p)]).abs() < (rtmp * (a[(1_i32, 1_i32)]).abs())) {
                        break 'l3002;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }
    } else if acclm {
        nr = 1;
        'l3402: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if (((a[(p, p)]).abs() < (epsln * (a[((p - 1), (p - 1))]).abs()))
                        || ((a[(p, p)]).abs() < sfmin))
                    {
                        break 'l3402;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }
    } else {
        nr = 1;
        'l3502: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if ((a[(p, p)]).abs() == zero) {
                        break 'l3502;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }

        if conda {
            {
                dlacpy(Some(Uplo::Upper), n, n, a, lda, v, ldv);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    rtmp = {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        dnrm2(p, &rview(v.get_data(), ow2_), 1)
                    };
                    {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        dscal(p, (one / rtmp), &mut wview(v.get_data_mut(), ow2_), 1);
                    }

                    p += st_;
                }
            }
            if !(lsvec || rsvec) {
                {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (iwork.len() as i32 - ((n + iwoff) - 1)).max(1);
                    let mut w4_ = vwin(iwork, ((n + iwoff) - 1), i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = dpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (nr))), &w2_, &w2_o);
                    vput_(
                        iwork,
                        ((n + iwoff) - 1),
                        i32::min(w4_n, i32::max(1, (nr))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = (work.len() as i32 - ((n + 1) - 1)).max(1);
                    let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, 3 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (iwork.len() as i32 - ((n + iwoff) - 1)).max(1);
                    let mut w4_ = vwin(iwork, ((n + iwoff) - 1), i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = dpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(
                        work,
                        ((n + 1) - 1),
                        i32::min(w2_n, i32::max(1, 3 * (nr))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        iwork,
                        ((n + iwoff) - 1),
                        i32::min(w4_n, i32::max(1, (nr))),
                        &w4_,
                        &w4_o,
                    );
                }
            }
            sconda = (one / (rtmp).sqrt());
        }
    }
    if wntur {
        n1 = nr;
    } else if (wntus || wntuf) {
        n1 = n;
    } else if wntua {
        n1 = m;
    }
    if !(rsvec || lsvec) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, imin(n, nr), 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            a[(q, p)] = a[(p, q)];
                            if (q <= nr) {
                                a[(p, q)] = zero;
                            }

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            {
                let w2_n = (lwork).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::NoVectors,
                    n,
                    nr,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    v,
                    ldv,
                    &mut w2_,
                )?;
                info = r_;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        } else {
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (lda).max(1),
                        (((a.len() as i32 - (2 - 1 + (1 - 1) * (a.get_shape()[0] as i32))).max(1)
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
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                            lda,
                        );
                    }
                }
            }
            {
                let w2_n = (lwork).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::NoVectors,
                    nr,
                    n,
                    a,
                    lda,
                    s,
                    u,
                    ldu,
                    v,
                    ldv,
                    &mut w2_,
                )?;
                info = r_;
                vput_(work, 0, w2_n, &w2_, &w2_o);
            }
        }
    } else if (lsvec && (!(rsvec))) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            u[(q, p)] = a[(p, q)];

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (1 - 1 + (2 - 1) * (u.get_shape()[0] as i32))).max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (2 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                let w2_o = w2_.clone();
                let (w4_ld, w4_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w4_ = mwin(u, 0, w4_ld, w4_c);
                let w4_o = w4_.clone();
                let w6_n = (lwork - n).max(1);
                let mut w6_ = vwin(work, ((n + 1) - 1), w6_n);
                let w6_o = w6_.clone();
                let r_ = dgesvd(
                    SvdJob::NoVectors,
                    SvdJob::Overwrite,
                    n,
                    nr,
                    u,
                    ldu,
                    s,
                    &mut w2_,
                    ldu,
                    &mut w4_,
                    ldu,
                    &mut w6_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                mput_(u, 0, w4_ld, w4_c, &w4_, &w4_o);
                vput_(work, ((n + 1) - 1), w6_n, &w6_, &w6_o);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            rtmp = u[(q, p)];
                            u[(q, p)] = u[(p, q)];
                            u[(p, q)] = rtmp;

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
        } else {
            {
                dlacpy(Some(Uplo::Upper), nr, n, a, lda, u, ldu);
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (2 - 1 + (1 - 1) * (u.get_shape()[0] as i32))).max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((2 - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                );
                let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                let w2_o = w2_.clone();
                let w4_n = (lwork - n).max(1);
                let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                let r_ = dgesvd(
                    SvdJob::Overwrite,
                    SvdJob::NoVectors,
                    nr,
                    n,
                    u,
                    ldu,
                    s,
                    &mut w2_,
                    ldu,
                    v,
                    ldv,
                    &mut w4_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
            }
        }
        if ((nr < m) && (!(wntuf))) {
            {
                let (w2_ld, w2_c) = (
                    (ldu).max(1),
                    (((u.len() as i32 - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                        .max(1)
                        + (ldu).max(1)
                        - 1)
                        / (ldu).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                            .min(u.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - nr),
                        nr,
                        zero,
                        zero,
                        &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldu,
                    );
                }
            }
            if (nr < n1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            nr,
                            (n1 - nr),
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32
                            - ((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            (m - nr),
                            (n1 - nr),
                            zero,
                            one,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lwork - n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                dormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    work,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            }
        }
        if (rowprm && !(wntuf)) {
            {
                let w2_ = vwin(
                    iwork,
                    ((n + 1) - 1),
                    i32::min(
                        iwork.len() as i32 - ((n + 1) - 1),
                        i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(-(1))),
                    ),
                );
                dlaswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
            }
        }
    } else if (rsvec && (!(lsvec))) {
        if rtrans {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            v[(q, p)] = (a[(p, q)]);

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32))).max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
            }
            if (wntvr || (nr == n)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                    );
                    let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::NoVectors,
                        n,
                        nr,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr < n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((nr + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(p, q)] = v[(q, p)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                        );
                        dlaset(
                            None,
                            n,
                            (n - nr),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - 0).max(1) + (ldu).max(1) - 1) / (ldu).max(1)).max(1),
                    );
                    let mut w2_ = mwin(u, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::NoVectors,
                        n,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                {
                    dlapmt(false, n, n, v, ldv, iwork);
                }
            }
        } else {
            {
                dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
            }
            if (nr > 1) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32))).max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                        );
                        dlaset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
            }
            if (wntvr || (nr == n)) {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::NoVectors,
                        SvdJob::Overwrite,
                        nr,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
            } else {
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv).max(1)
                            - 1)
                            / (ldv).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                .min(v.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (n)))) as usize,
                        );
                        dlaset(
                            None,
                            (n - nr),
                            n,
                            zero,
                            zero,
                            &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldv,
                        );
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::NoVectors,
                        SvdJob::Overwrite,
                        n,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, n, n, v, ldv, iwork);
                }
            }
        }
    } else {
        if rtrans {
            if (wntvr || (nr == n)) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                v[(q, p)] = a[(p, q)];

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Overwrite,
                        SvdJob::All,
                        n,
                        nr,
                        v,
                        ldv,
                        s,
                        &mut w2_,
                        ldv,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = v[(q, p)];
                                v[(q, p)] = v[(p, q)];
                                v[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if (nr < n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((nr + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(p, q)] = v[(q, p)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                rtmp = u[(q, p)];
                                u[(q, p)] = u[(p, q)];
                                u[(p, q)] = rtmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                if ((nr < m) && !(wntuf)) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(u.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (m - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldu,
                            );
                        }
                    }
                    if (nr < n1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1
                                        + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                        .max(0) as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    zero,
                                    one,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                }
            } else {
                optratio = 2;
                if ((optratio * nr) > n) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = a[(p, q)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                n,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = (lwork - n).max(1);
                        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Overwrite,
                            SvdJob::All,
                            n,
                            n,
                            v,
                            ldv,
                            s,
                            &mut w2_,
                            ldv,
                            u,
                            ldu,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    rtmp = v[(q, p)];
                                    v[(q, p)] = v[(p, q)];
                                    v[(p, q)] = rtmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    rtmp = u[(q, p)];
                                    u[(q, p)] = u[(p, q)];
                                    u[(p, q)] = rtmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if ((n < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - n),
                                    n,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (n < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        ((1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        n,
                                        (n1 - n),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((n + 1) - 1
                                            + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        (((n + 1) - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32))
                                            .max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (p, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    u[(q, (nr + p))] = a[(p, q)];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 2) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 2) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nr))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (imin((n), (nr))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dgeqrf(n, nr, &mut w2_, ldu, &mut w4_, &mut w6_)?;
                        ierr = 0;
                        mput_(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (nr))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = u[(p, (nr + q))];

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = ((lwork - n) - nr).max(1);
                        let mut w4_ = vwin(work, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            nr,
                            nr,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                nr,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                (n - nr),
                                zero,
                                one,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let w2_ = mwin(
                            u,
                            (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(
                                ((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, (nr)),
                            ),
                        );
                        let w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(work.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dormqr(
                            Side::Right,
                            Trans::ConjugateTranspose,
                            n,
                            n,
                            nr,
                            &w2_,
                            ldu,
                            &w4_,
                            v,
                            ldv,
                            &mut w6_,
                        )?;
                        ierr = 0;
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((nr < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    nr,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (nr < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((nr + 1) - 1
                                            + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            (((nr + 1) - 1
                                                + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (wntvr || (nr == n)) {
                {
                    dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
                }
                if (nr > 1) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                            );
                            dlaset(
                                Some(Uplo::Lower),
                                (nr - 1),
                                (nr - 1),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldv).max(1),
                        (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
                    );
                    let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                    let w2_o = w2_.clone();
                    let w4_n = (lwork - n).max(1);
                    let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let r_ = dgesvd(
                        SvdJob::Leading,
                        SvdJob::Overwrite,
                        nr,
                        n,
                        v,
                        ldv,
                        s,
                        u,
                        ldu,
                        &mut w2_,
                        ldv,
                        &mut w4_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                }
                {
                    dlapmt(false, nr, n, v, ldv, iwork);
                }
                if ((nr < m) && !(wntuf)) {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(u.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (m - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldu,
                            );
                        }
                    }
                    if (nr < n1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1
                                        + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                        .max(0) as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    zero,
                                    one,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                }
            } else {
                optratio = 2;
                if ((optratio * nr) > n) {
                    {
                        dlacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((2 - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                n,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = (lwork - n).max(1);
                        let mut w4_ = vwin(work, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            n,
                            n,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((n < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (n)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - n),
                                    n,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (n < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        ((1 - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32)).max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        n,
                                        (n1 - n),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((n + 1) - 1
                                            + ((n + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) = (
                                        (((n + 1) - 1 + ((n + 1) - 1) * (u.get_shape()[0] as i32))
                                            .max(0)
                                            as usize)
                                            .min(u.get_data().len()),
                                        (w2_ld) as usize,
                                        (i32::min(w2_c, i32::max(1, (n1 - n)))) as usize,
                                    );
                                    dlaset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let ow2_ = ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32));
                        let lw2_ = w2_ld;
                        let cw2_ = i32::min(w2_c, i32::max(1, (n)));

                        dlacpy(
                            Some(Uplo::Upper),
                            nr,
                            n,
                            a,
                            lda,
                            &mut mwview(u.get_data_mut(), ow2_, lw2_, cw2_),
                            ldu,
                        );
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 2) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 2) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldu).max(1),
                            (((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + (ldu).max(1)
                                - 1)
                                / (ldu).max(1))
                            .max(1),
                        );
                        let mut w2_ = mwin(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n))),
                        );
                        let w2_o = w2_.clone();
                        let w4_n = (imin((nr), (n))).max(1);
                        let mut w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dgelqf(nr, n, &mut w2_, ldu, &mut w4_, &mut w6_)?;
                        ierr = 0;
                        mput_(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            i32::min(w2_c, i32::max(1, (n))),
                            &w2_,
                            &w2_o,
                        );
                        vput_(
                            work,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let ow2_ = ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32));
                        let lw2_ = w2_ld;
                        let cw2_ = i32::min(
                            ((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (nr)),
                        );

                        dlacpy(
                            Some(Uplo::Lower),
                            nr,
                            nr,
                            &mview(u.get_data(), ow2_, lw2_, cw2_),
                            ldu,
                            v,
                            ldv,
                        );
                    }
                    if (nr > 1) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldv).max(1),
                                (((v.len() as i32
                                    - (1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldv).max(1)
                                    - 1)
                                    / (ldv).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    ((1 - 1 + (2 - 1) * (v.get_shape()[0] as i32)).max(0) as usize)
                                        .min(v.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr - 1)))) as usize,
                                );
                                dlaset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldv,
                                );
                            }
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1))
                                .max(1),
                        );
                        let mut w2_ = mwin(v, 0, w2_ld, w2_c);
                        let w2_o = w2_.clone();
                        let w4_n = ((lwork - n) - nr).max(1);
                        let mut w4_ = vwin(work, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let r_ = dgesvd(
                            SvdJob::Leading,
                            SvdJob::Overwrite,
                            nr,
                            nr,
                            v,
                            ldv,
                            s,
                            u,
                            ldu,
                            &mut w2_,
                            ldv,
                            &mut w4_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(work, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + (1 - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                nr,
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - (1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                ((1 - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                nr,
                                (n - nr),
                                zero,
                                zero,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let (w2_ld, w2_c) = (
                            (ldv).max(1),
                            (((v.len() as i32
                                - ((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)))
                                .max(1)
                                + (ldv).max(1)
                                - 1)
                                / (ldv).max(1))
                            .max(1),
                        );

                        {
                            let (o0_, l0_, c0_) = (
                                (((nr + 1) - 1 + ((nr + 1) - 1) * (v.get_shape()[0] as i32)).max(0)
                                    as usize)
                                    .min(v.get_data().len()),
                                (w2_ld) as usize,
                                (i32::min(w2_c, i32::max(1, (n - nr)))) as usize,
                            );
                            dlaset(
                                None,
                                (n - nr),
                                (n - nr),
                                zero,
                                one,
                                &mut MatMut::new(&mut v.get_data_mut()[o0_..], l0_, l0_, c0_),
                                ldv,
                            );
                        }
                    }
                    {
                        let w2_ld = (ldu).max(1);
                        let w2_ = mwin(
                            u,
                            ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                            w2_ld,
                            ((u.len() as i32
                                - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                        );
                        let w4_ = vwin(
                            work,
                            ((n + 1) - 1),
                            i32::min(work.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lwork - n) - nr).max(1);
                        let mut w6_ = vwin(work, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        dormlq(
                            Side::Right,
                            Trans::NoTranspose,
                            n,
                            n,
                            nr,
                            &w2_,
                            ldu,
                            &w4_,
                            v,
                            ldv,
                            &mut w6_,
                        )?;
                        ierr = 0;
                        vput_(work, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        dlapmt(false, n, n, v, ldv, iwork);
                    }
                    if ((nr < m) && !(wntuf)) {
                        {
                            let (w2_ld, w2_c) = (
                                (ldu).max(1),
                                (((u.len() as i32
                                    - ((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                                    .max(1)
                                    + (ldu).max(1)
                                    - 1)
                                    / (ldu).max(1))
                                .max(1),
                            );

                            {
                                let (o0_, l0_, c0_) = (
                                    (((nr + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0)
                                        as usize)
                                        .min(u.get_data().len()),
                                    (w2_ld) as usize,
                                    (i32::min(w2_c, i32::max(1, (nr)))) as usize,
                                );
                                dlaset(
                                    None,
                                    (m - nr),
                                    nr,
                                    zero,
                                    zero,
                                    &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                                    ldu,
                                );
                            }
                        }
                        if (nr < n1) {
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - (1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            ((1 - 1 + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        zero,
                                        zero,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                            {
                                let (w2_ld, w2_c) = (
                                    (ldu).max(1),
                                    (((u.len() as i32
                                        - ((nr + 1) - 1
                                            + ((nr + 1) - 1) * (u.get_shape()[0] as i32)))
                                        .max(1)
                                        + (ldu).max(1)
                                        - 1)
                                        / (ldu).max(1))
                                    .max(1),
                                );

                                {
                                    let (o0_, l0_, c0_) =
                                        (
                                            (((nr + 1) - 1
                                                + ((nr + 1) - 1) * (u.get_shape()[0] as i32))
                                                .max(0)
                                                as usize)
                                                .min(u.get_data().len()),
                                            (w2_ld) as usize,
                                            (i32::min(w2_c, i32::max(1, (n1 - nr)))) as usize,
                                        );
                                    dlaset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        zero,
                                        one,
                                        &mut MatMut::new(
                                            &mut u.get_data_mut()[o0_..],
                                            l0_,
                                            l0_,
                                            c0_,
                                        ),
                                        ldu,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lwork - n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                dormqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    work,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(work, ((n + 1) - 1), w2_n, &w2_, &w2_o);
            }
        }
        if (rowprm && !(wntuf)) {
            {
                let w2_ = vwin(
                    iwork,
                    ((n + 1) - 1),
                    i32::min(
                        iwork.len() as i32 - ((n + 1) - 1),
                        i32::max(1, (1) + ((m - 1) - (1)) * i32::abs(-(1))),
                    ),
                );
                dlaswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
            }
        }
    }
    p = nr;
    'l4002: {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (p, 1, -(1));
            q = lo_;
            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                if (s[q] > zero) {
                    break 'l4002;
                }
                nr -= 1;

                q += st_;
            }
        }
    }

    if (nr < n) {
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((s.len() as i32 - ((nr + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    (((nr + 1) - 1).max(0) as usize).min(s.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlaset(
                    None,
                    (n - nr),
                    1,
                    zero,
                    zero,
                    &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                );
            }
        }
    }
    if ascaled {
        {
            let (w2_ld, w2_c) = (
                (n).max(1),
                (((s.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    0_usize.min(s.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (1)))) as usize,
                );
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    one,
                    (fr(m)).sqrt(),
                    nr,
                    1,
                    &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                    n,
                )?;
            }
            ierr = 0;
        }
    }
    if conda {
        rwork[1_i32] = sconda;
    }
    rwork[2_i32] = fr(p - nr);
    numrank = nr;
    {
        return Ok((numrank, info));
    }

    Ok((numrank, info))
}
