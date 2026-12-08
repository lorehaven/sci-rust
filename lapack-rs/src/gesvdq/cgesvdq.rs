//! `cgesvdq` and its workspace query.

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
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::iamax::isamax;
use crate::blas::lsame::lsame;
use crate::blas::nrm2::scnrm2;
use crate::blas::scal::csscal;
use crate::error::{LapackError, Result};
use crate::gelqf::{cgelqf, cgelqf_work_size};
use crate::geqp3::{cgeqp3, cgeqp3_work_size};
use crate::geqrf::{cgeqrf, cgeqrf_work_size};
use crate::gesvd::{cgesvd, cgesvd_work_size};
use crate::helpers::win::{mput_, mview, mwin, mwview, orm_query, rview, vput_, vwin, wview};
use crate::lacpy::clacpy;
use crate::lamch::MachineParam;
use crate::lamch::slamch;
use crate::lange::clange;
use crate::lapmt::clapmt;
use crate::lascl::{clascl, slascl};
use crate::laset::{claset, slaset};
use crate::laswp::claswp;
use crate::options::{MatrixType, Norm, Side, SvdJob, Trans, Uplo};
use crate::ormlq::cunmlq;
use crate::ormqr::cunmqr;
use crate::pocon::cpocon;
use crate::roundup_lwork::sroundup_lwork;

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

/// Complex Single Precision implementation of `cgesvdq`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cgesvdq_work_size(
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
) -> Result<(i32, Complex<f32>, Complex<f32>, f32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f32> = FortranArray::new(&[zero; 2], &[2]);
    let s = &mut s_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut cwork_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 2], &[2]);
    let cwork = &mut cwork_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 2], &[2]);
    let rwork = &mut rwork_s;
    let mut numrank: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lcwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut info: i32 = 0;
    let mut ierr: i32 = 0;
    let mut nr: i32 = 0;
    let mut n1: i32 = 0;
    let mut optratio: i32 = 0;
    let mut p: i32 = 0;
    let mut q: i32 = 0;
    let mut lwcon: i32 = 0;
    let mut lwqp3: i32 = 0;
    let mut lwrk_cgelqf: i32 = 0;
    let mut lwrk_cgesvd: i32 = 0;
    let mut lwrk_cgesvd2: i32 = 0;
    let mut lwrk_cgeqp3: i32 = 0;
    let mut lwrk_cgeqrf: i32 = 0;
    let mut lwrk_cunmlq: i32 = 0;
    let mut lwrk_cunmqr: i32 = 0;
    let mut lwrk_cunmqr2: i32 = 0;
    let mut lwlqf: i32 = 0;
    let mut lwqrf: i32 = 0;
    let mut lwsvd: i32 = 0;
    let mut lwsvd2: i32 = 0;
    let mut lwunq: i32 = 0;
    let mut lwunq2: i32 = 0;
    let mut lwunlq: i32 = 0;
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
    let mut big: f32 = zero;
    let mut epsln: f32 = zero;
    let mut rtmp: f32 = zero;
    let mut sconda: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut ctmp: Complex<f32> = czero;
    let mut cdummy_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1_usize], &[1_usize]);
    let cdummy = &mut cdummy_s;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let rdummy = &mut rdummy_s;
    lcwork = -1;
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
        iminwrk = imax(1, ((n + m) - 1));
        rminwrk = imax(imax(2, m), (5 * n));
    } else {
        iminwrk = imax(1, n);
        rminwrk = imax(2, (5 * n));
    }
    lquery = (((liwork == -(1)) || (lcwork == -(1))) || (lrwork == -(1)));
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
        lwqp3 = (n + 1);
        if (wntus || wntur) {
            lwunq = imax(n, 1);
        } else if wntua {
            lwunq = imax(m, 1);
        }
        lwcon = (2 * n);
        lwsvd = imax((3 * n), 1);
        if lquery {
            {
                let q_ = cgeqp3_work_size(m, n);
                cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                ierr = 0;
            }
            lwrk_cgeqp3 = toi((cdummy[1_i32]).real_part());
            if (wntus || wntur) {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, n, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cunmqr = toi((cdummy[1_i32]).real_part());
            } else if wntua {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, m, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cunmqr = toi((cdummy[1_i32]).real_part());
            } else {
                lwrk_cunmqr = 0;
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
                    let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::NoVectors, n, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = imax(imax((n + lwrk_cgeqp3), (n + lwcon)), lwrk_cgesvd);
                } else {
                    optwrk = imax((n + lwrk_cgeqp3), lwrk_cgesvd);
                }
            }
        } else if (lsvec && (!(rsvec))) {
            if conda {
                minwrk = (n + imax(imax(imax(lwqp3, lwcon), lwsvd), lwunq));
            } else {
                minwrk = (n + imax(imax(lwqp3, lwsvd), lwunq));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = (n + imax(imax(imax(lwrk_cgeqp3, lwcon), lwrk_cgesvd), lwrk_cunmqr));
                } else {
                    optwrk = (n + imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr));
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
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = (n + imax(imax(lwrk_cgeqp3, lwcon), lwrk_cgesvd));
                } else {
                    optwrk = (n + imax(lwrk_cgeqp3, lwrk_cgesvd));
                }
            }
        } else {
            if rtrans {
                minwrk = imax(imax(lwqp3, lwsvd), lwunq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwqrf = imax((n / 2), 1);
                    lwsvd2 = imax((3 * (n / 2)), 1);
                    lwunq2 = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwqrf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lwunq2),
                        ),
                        lwunq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            } else {
                minwrk = imax(imax(lwqp3, lwsvd), lwunq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwlqf = imax((n / 2), 1);
                    lwsvd2 = imax((3 * (n / 2)), 1);
                    lwunlq = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwlqf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lwunlq),
                        ),
                        lwunq,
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
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::All, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                    optwrk = imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = cgeqrf_work_size(n, (n / 2));
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgeqrf = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = cgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgesvd2 = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = orm_query(
                                "CUNMQR",
                                Side::Right,
                                Trans::ConjugateTranspose,
                                n,
                                n,
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cunmqr2 = toi((cdummy[1_i32]).real_part());
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_cgeqp3, ((n / 2) + lwrk_cgeqrf)),
                                ((n / 2) + lwrk_cgesvd2),
                            ),
                            ((n / 2) + lwrk_cunmqr2),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::Leading, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                    optwrk = imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = cgelqf_work_size((n / 2), n);
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgelqf = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = cgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgesvd2 = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ =
                                orm_query("CUNMLQ", Side::Right, Trans::NoTranspose, n, n, (n / 2));
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cunmlq = toi((cdummy[1_i32]).real_part());
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_cgeqp3, ((n / 2) + lwrk_cgelqf)),
                                ((n / 2) + lwrk_cgesvd2),
                            ),
                            ((n / 2) + lwrk_cunmlq),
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
        if ((lcwork < minwrk) && (!(lquery))) {
            info = -(19);
        }
    }
    if (((info == 0) && (lrwork < rminwrk)) && !(lquery)) {
        info = -(21);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwrk;
        cwork[1_i32] = T::new(fr(optwrk), zero);
        cwork[2_i32] = T::new(fr(minwrk), zero);
        rwork[1_i32] = fr(rminwrk);
        {
            return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
        }
    }
    big = slamch(MachineParam::OverflowThreshold);
    ascaled = false;
    if rowprm {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                rwork[p] = {
                    let w2_ld = (lda).max(1);
                    let ow2_ = (p - 1 + (1 - 1) * (a.get_shape()[0] as i32));
                    let ow4_ = 0;

                    clange(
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
                        return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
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

                    isamax(((m - p) + 1), &rview(rwork.get_data(), ow2_), 1)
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
                    slaset(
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
                    claset(None, m, n, czero, cone, u, ldu);
                }
            }
            if wntua {
                {
                    claset(None, m, m, czero, cone, u, ldu);
                }
            }
            if wntva {
                {
                    claset(None, n, n, czero, cone, v, ldv);
                }
            }
            if wntuf {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((cwork.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            0_usize.min(cwork.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (1)))) as usize,
                        );
                        claset(
                            None,
                            n,
                            1,
                            czero,
                            czero,
                            &mut MatMut::new(&mut cwork.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        );
                    }
                }
                {
                    claset(None, m, n, czero, cone, u, ldu);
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
                return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
            }
        }
        if (rwork[1_i32] > (big / (fr(m)).sqrt())) {
            {
                clascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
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
            claswp(n, a, lda, 1, (m - 1), &w2_, 1);
        }
    }
    if !(rowprm) {
        rtmp = {
            let ow2_ = 0;

            clange(
                Norm::Max,
                m,
                n,
                a,
                lda,
                &mut wview(rwork.get_data_mut(), ow2_),
            )
        };
        if ((rtmp != rtmp) || ((rtmp * zero) != zero)) {
            info = -(8);
            return Err(LapackError::invalid_argument(-(info), "invalid argument"));
            {
                return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
            }
        }
        if (rtmp > (big / (fr(m)).sqrt())) {
            {
                clascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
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
        let w2_n = (lcwork - n).max(1);
        let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        cgeqp3(m, n, a, lda, iwork, cwork, &mut w2_, &mut w4_)?;
        ierr = 0;
        vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    epsln = slamch(MachineParam::Eps);
    sfmin = slamch(MachineParam::SafeMin);
    nr = n;
    if accla {
        nr = 1;
        rtmp = ((fr(n)).sqrt() * epsln);
        'l3002: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if (a[(p, p)].modulus() < (rtmp * a[(1_i32, 1_i32)].modulus())) {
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
                    if ((a[(p, p)].modulus() < (epsln * a[((p - 1), (p - 1))].modulus()))
                        || (a[(p, p)].modulus() < sfmin))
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
                    if (a[(p, p)].modulus() == zero) {
                        break 'l3502;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }

        if conda {
            {
                clacpy(Some(Uplo::Upper), n, n, a, lda, v, ldv);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    rtmp = {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        scnrm2(p, &rview(v.get_data(), ow2_), 1)
                    };
                    {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        csscal(p, (one / rtmp), &mut wview(v.get_data_mut(), ow2_), 1);
                    }

                    p += st_;
                }
            }
            if !(lsvec || rsvec) {
                {
                    let w2_n = (cwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(cwork, 0, i32::min(w2_n, i32::max(1, 2 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (rwork.len() as i32 - 0).max(1);
                    let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = cpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(cwork, 0, i32::min(w2_n, i32::max(1, 2 * (nr))), &w2_, &w2_o);
                    vput_(rwork, 0, i32::min(w4_n, i32::max(1, (nr))), &w4_, &w4_o);
                }
            } else {
                {
                    let w2_n = (cwork.len() as i32 - ((n + 1) - 1)).max(1);
                    let mut w2_ = vwin(cwork, ((n + 1) - 1), i32::min(w2_n, i32::max(1, 2 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (rwork.len() as i32 - 0).max(1);
                    let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = cpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(
                        cwork,
                        ((n + 1) - 1),
                        i32::min(w2_n, i32::max(1, 2 * (nr))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(rwork, 0, i32::min(w4_n, i32::max(1, (nr))), &w4_, &w4_o);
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
                    a[(p, p)] = (a[(p, p)]).conjugate();
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            a[(q, p)] = (a[(p, q)]).conjugate();
                            if (q <= nr) {
                                a[(p, q)] = czero;
                            }

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            {
                let w2_n = (lcwork).max(1);
                let mut w2_ = vwin(cwork, 0, w2_n);
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((n), (nr)))),
                );
                let w4_o = w4_.clone();
                let r_ = cgesvd(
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
                    &mut w4_,
                )?;
                info = r_;
                vput_(cwork, 0, w2_n, &w2_, &w2_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    &w4_,
                    &w4_o,
                );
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
                            &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                            lda,
                        );
                    }
                }
            }
            {
                let w2_n = (lcwork).max(1);
                let mut w2_ = vwin(cwork, 0, w2_n);
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((nr), (n)))),
                );
                let w4_o = w4_.clone();
                let r_ = cgesvd(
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
                    &mut w4_,
                )?;
                info = r_;
                vput_(cwork, 0, w2_n, &w2_, &w2_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    &w4_,
                    &w4_o,
                );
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
                            u[(q, p)] = (a[(p, q)]).conjugate();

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
                        claset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                let w6_n = (lcwork - n).max(1);
                let mut w6_ = vwin(cwork, ((n + 1) - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (rwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    rwork,
                    0,
                    i32::min(w8_n, i32::max(1, 5 * i32::min((n), (nr)))),
                );
                let w8_o = w8_.clone();
                let r_ = cgesvd(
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
                    &mut w8_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                mput_(u, 0, w4_ld, w4_c, &w4_, &w4_o);
                vput_(cwork, ((n + 1) - 1), w6_n, &w6_, &w6_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w8_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    &w8_,
                    &w8_o,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    u[(p, p)] = (u[(p, p)]).conjugate();
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            ctmp = (u[(q, p)]).conjugate();
                            u[(q, p)] = (u[(p, q)]).conjugate();
                            u[(p, q)] = ctmp;

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
        } else {
            {
                clacpy(Some(Uplo::Upper), nr, n, a, lda, u, ldu);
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                let w4_n = (lcwork - n).max(1);
                let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    rwork,
                    0,
                    i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                );
                let w6_o = w6_.clone();
                let r_ = cgesvd(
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
                    &mut w6_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    &w6_,
                    &w6_o,
                );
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
                    claset(
                        None,
                        (m - nr),
                        nr,
                        czero,
                        czero,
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
                        claset(
                            None,
                            nr,
                            (n1 - nr),
                            czero,
                            czero,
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
                        claset(
                            None,
                            (m - nr),
                            (n1 - nr),
                            czero,
                            cone,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lcwork - n).max(1);
                let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                cunmqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    cwork,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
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
                claswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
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
                            v[(q, p)] = (a[(p, q)]).conjugate();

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
                        claset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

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
                                    v[(p, q)] = (v[(q, p)]).conjugate();

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                        claset(
                            None,
                            n,
                            (n - nr),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                {
                    clapmt(false, n, n, v, ldv, iwork);
                }
            }
        } else {
            {
                clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                        claset(
                            None,
                            (n - nr),
                            n,
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, n, n, v, ldv, iwork);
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
                                v[(q, p)] = (a[(p, q)]).conjugate();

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
                            claset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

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
                                    v[(p, q)] = (v[(q, p)]).conjugate();

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        u[(p, p)] = (u[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (u[(q, p)]).conjugate();
                                u[(q, p)] = (u[(p, q)]).conjugate();
                                u[(p, q)] = ctmp;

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
                            claset(
                                None,
                                (m - nr),
                                nr,
                                czero,
                                czero,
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
                                claset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    czero,
                                    czero,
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
                                claset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    czero,
                                    cone,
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
                                    v[(q, p)] = (a[(p, q)]).conjugate();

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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            claset(
                                None,
                                n,
                                (n - nr),
                                czero,
                                czero,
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
                        let w4_n = (lcwork - n).max(1);
                        let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            v[(p, p)] = (v[(p, p)]).conjugate();
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    ctmp = (v[(q, p)]).conjugate();
                                    v[(q, p)] = (v[(p, q)]).conjugate();
                                    v[(p, q)] = ctmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            u[(p, p)] = (u[(p, p)]).conjugate();
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    ctmp = (u[(q, p)]).conjugate();
                                    u[(q, p)] = (u[(p, q)]).conjugate();
                                    u[(p, q)] = ctmp;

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
                                claset(
                                    None,
                                    (m - n),
                                    n,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        n,
                                        (n1 - n),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        czero,
                                        cone,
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
                                    u[(q, (nr + p))] = (a[(p, q)]).conjugate();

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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cgeqrf(n, nr, &mut w2_, ldu, &mut w4_, &mut w6_)?;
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = (u[(p, (nr + q))]).conjugate();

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
                            claset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                        let w4_n = ((lcwork - n) - nr).max(1);
                        let mut w4_ = vwin(cwork, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                            &w6_,
                            &w6_o,
                        );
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
                            claset(
                                None,
                                (n - nr),
                                nr,
                                czero,
                                czero,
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
                            claset(
                                None,
                                nr,
                                (n - nr),
                                czero,
                                czero,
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
                            claset(
                                None,
                                (n - nr),
                                (n - nr),
                                czero,
                                cone,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(cwork.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cunmqr(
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
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - nr),
                                    nr,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        czero,
                                        cone,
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
                    clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                            claset(
                                Some(Uplo::Lower),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                            claset(
                                None,
                                (m - nr),
                                nr,
                                czero,
                                czero,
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
                                claset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    czero,
                                    czero,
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
                                claset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    czero,
                                    cone,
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
                        clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                                claset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            claset(
                                None,
                                (n - nr),
                                n,
                                czero,
                                czero,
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
                        let w4_n = (lcwork - n).max(1);
                        let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - n),
                                    n,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        n,
                                        (n1 - n),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        czero,
                                        cone,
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

                        clacpy(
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
                                claset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cgelqf(nr, n, &mut w2_, ldu, &mut w4_, &mut w6_)?;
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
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

                        clacpy(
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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                        let w4_n = ((lcwork - n) - nr).max(1);
                        let mut w4_ = vwin(cwork, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                            &w6_,
                            &w6_o,
                        );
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
                            claset(
                                None,
                                (n - nr),
                                nr,
                                czero,
                                czero,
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
                            claset(
                                None,
                                nr,
                                (n - nr),
                                czero,
                                czero,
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
                            claset(
                                None,
                                (n - nr),
                                (n - nr),
                                czero,
                                cone,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(cwork.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cunmlq(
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
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - nr),
                                    nr,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        czero,
                                        cone,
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
                let w2_n = (lcwork - n).max(1);
                let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                cunmqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    cwork,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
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
                claswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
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
                slaset(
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
                slascl(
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
        return Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]));
    }

    Ok((iwork[1_i32], cwork[1_i32], cwork[2_i32], rwork[1_i32]))
}

/// Complex Single Precision implementation of `cgesvdq`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cgesvdq(
    joba: char,
    jobp: char,
    jobr: char,
    jobu: char,
    jobv: char,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut s: &mut Fa<f32>,
    mut u: &mut Fa<Complex<f32>>,
    ldu: i32,
    mut v: &mut Fa<Complex<f32>>,
    ldv: i32,
    mut iwork: &mut Fa<i32>,
    mut cwork: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut numrank: i32 = 0;
    let mut liwork: i32 = 0;
    let mut lcwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut info: i32 = 0;
    let mut ierr: i32 = 0;
    let mut nr: i32 = 0;
    let mut n1: i32 = 0;
    let mut optratio: i32 = 0;
    let mut p: i32 = 0;
    let mut q: i32 = 0;
    let mut lwcon: i32 = 0;
    let mut lwqp3: i32 = 0;
    let mut lwrk_cgelqf: i32 = 0;
    let mut lwrk_cgesvd: i32 = 0;
    let mut lwrk_cgesvd2: i32 = 0;
    let mut lwrk_cgeqp3: i32 = 0;
    let mut lwrk_cgeqrf: i32 = 0;
    let mut lwrk_cunmlq: i32 = 0;
    let mut lwrk_cunmqr: i32 = 0;
    let mut lwrk_cunmqr2: i32 = 0;
    let mut lwlqf: i32 = 0;
    let mut lwqrf: i32 = 0;
    let mut lwsvd: i32 = 0;
    let mut lwsvd2: i32 = 0;
    let mut lwunq: i32 = 0;
    let mut lwunq2: i32 = 0;
    let mut lwunlq: i32 = 0;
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
    let mut big: f32 = zero;
    let mut epsln: f32 = zero;
    let mut rtmp: f32 = zero;
    let mut sconda: f32 = zero;
    let mut sfmin: f32 = zero;
    let mut ctmp: Complex<f32> = czero;
    let mut cdummy_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1_usize], &[1_usize]);
    let cdummy = &mut cdummy_s;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let rdummy = &mut rdummy_s;
    liwork = iwork.len() as i32;
    lcwork = cwork.len() as i32;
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
        iminwrk = imax(1, ((n + m) - 1));
        rminwrk = imax(imax(2, m), (5 * n));
    } else {
        iminwrk = imax(1, n);
        rminwrk = imax(2, (5 * n));
    }
    lquery = (((liwork == -(1)) || (lcwork == -(1))) || (lrwork == -(1)));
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
        lwqp3 = (n + 1);
        if (wntus || wntur) {
            lwunq = imax(n, 1);
        } else if wntua {
            lwunq = imax(m, 1);
        }
        lwcon = (2 * n);
        lwsvd = imax((3 * n), 1);
        if lquery {
            {
                let q_ = cgeqp3_work_size(m, n);
                cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                ierr = 0;
            }
            lwrk_cgeqp3 = toi((cdummy[1_i32]).real_part());
            if (wntus || wntur) {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, n, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cunmqr = toi((cdummy[1_i32]).real_part());
            } else if wntua {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, m, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cunmqr = toi((cdummy[1_i32]).real_part());
            } else {
                lwrk_cunmqr = 0;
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
                    let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::NoVectors, n, n);
                    cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    ierr = 0;
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = imax(imax((n + lwrk_cgeqp3), (n + lwcon)), lwrk_cgesvd);
                } else {
                    optwrk = imax((n + lwrk_cgeqp3), lwrk_cgesvd);
                }
            }
        } else if (lsvec && (!(rsvec))) {
            if conda {
                minwrk = (n + imax(imax(imax(lwqp3, lwcon), lwsvd), lwunq));
            } else {
                minwrk = (n + imax(imax(lwqp3, lwsvd), lwunq));
            }
            if lquery {
                if rtrans {
                    {
                        let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = (n + imax(imax(imax(lwrk_cgeqp3, lwcon), lwrk_cgesvd), lwrk_cunmqr));
                } else {
                    optwrk = (n + imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr));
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
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::NoVectors, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::NoVectors, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                }
                lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                if conda {
                    optwrk = (n + imax(imax(lwrk_cgeqp3, lwcon), lwrk_cgesvd));
                } else {
                    optwrk = (n + imax(lwrk_cgeqp3, lwrk_cgesvd));
                }
            }
        } else {
            if rtrans {
                minwrk = imax(imax(lwqp3, lwsvd), lwunq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwqrf = imax((n / 2), 1);
                    lwsvd2 = imax((3 * (n / 2)), 1);
                    lwunq2 = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwqrf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lwunq2),
                        ),
                        lwunq,
                    );
                    if conda {
                        minwrk2 = imax(minwrk2, lwcon);
                    }
                    minwrk2 += n;
                    minwrk = imax(minwrk, minwrk2);
                }
            } else {
                minwrk = imax(imax(lwqp3, lwsvd), lwunq);
                if conda {
                    minwrk = imax(minwrk, lwcon);
                }
                minwrk += n;
                if wntva {
                    lwlqf = imax((n / 2), 1);
                    lwsvd2 = imax((3 * (n / 2)), 1);
                    lwunlq = imax(n, 1);
                    minwrk2 = imax(
                        imax(
                            imax(imax(lwqp3, ((n / 2) + lwlqf)), ((n / 2) + lwsvd2)),
                            ((n / 2) + lwunlq),
                        ),
                        lwunq,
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
                        let q_ = cgesvd_work_size(SvdJob::Overwrite, SvdJob::All, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                    optwrk = imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = cgeqrf_work_size(n, (n / 2));
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgeqrf = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = cgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgesvd2 = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = orm_query(
                                "CUNMQR",
                                Side::Right,
                                Trans::ConjugateTranspose,
                                n,
                                n,
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cunmqr2 = toi((cdummy[1_i32]).real_part());
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_cgeqp3, ((n / 2) + lwrk_cgeqrf)),
                                ((n / 2) + lwrk_cgesvd2),
                            ),
                            ((n / 2) + lwrk_cunmqr2),
                        );
                        if conda {
                            optwrk2 = imax(optwrk2, lwcon);
                        }
                        optwrk2 += n;
                        optwrk = imax(optwrk, optwrk2);
                    }
                } else {
                    {
                        let q_ = cgesvd_work_size(SvdJob::Leading, SvdJob::Overwrite, n, n);
                        cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                        ierr = 0;
                    }
                    lwrk_cgesvd = toi((cdummy[1_i32]).real_part());
                    optwrk = imax(imax(lwrk_cgeqp3, lwrk_cgesvd), lwrk_cunmqr);
                    if conda {
                        optwrk = imax(optwrk, lwcon);
                    }
                    optwrk += n;
                    if wntva {
                        {
                            let q_ = cgelqf_work_size((n / 2), n);
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgelqf = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ = cgesvd_work_size(
                                SvdJob::Leading,
                                SvdJob::Overwrite,
                                (n / 2),
                                (n / 2),
                            );
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cgesvd2 = toi((cdummy[1_i32]).real_part());
                        {
                            let q_ =
                                orm_query("CUNMLQ", Side::Right, Trans::NoTranspose, n, n, (n / 2));
                            cdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                            ierr = 0;
                        }
                        lwrk_cunmlq = toi((cdummy[1_i32]).real_part());
                        optwrk2 = imax(
                            imax(
                                imax(lwrk_cgeqp3, ((n / 2) + lwrk_cgelqf)),
                                ((n / 2) + lwrk_cgesvd2),
                            ),
                            ((n / 2) + lwrk_cunmlq),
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
        if ((lcwork < minwrk) && (!(lquery))) {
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
        cwork[1_i32] = T::new(fr(optwrk), zero);
        cwork[2_i32] = T::new(fr(minwrk), zero);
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
    big = slamch(MachineParam::OverflowThreshold);
    ascaled = false;
    if rowprm {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
            p = lo_;
            while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                rwork[p] = {
                    let w2_ld = (lda).max(1);
                    let ow2_ = (p - 1 + (1 - 1) * (a.get_shape()[0] as i32));
                    let ow4_ = 0;

                    clange(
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

                    isamax(((m - p) + 1), &rview(rwork.get_data(), ow2_), 1)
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
                    slaset(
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
                    claset(None, m, n, czero, cone, u, ldu);
                }
            }
            if wntua {
                {
                    claset(None, m, m, czero, cone, u, ldu);
                }
            }
            if wntva {
                {
                    claset(None, n, n, czero, cone, v, ldv);
                }
            }
            if wntuf {
                {
                    let (w2_ld, w2_c) = (
                        (n).max(1),
                        (((cwork.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1)).max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            0_usize.min(cwork.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, (1)))) as usize,
                        );
                        claset(
                            None,
                            n,
                            1,
                            czero,
                            czero,
                            &mut MatMut::new(&mut cwork.get_data_mut()[o0_..], l0_, l0_, c0_),
                            n,
                        );
                    }
                }
                {
                    claset(None, m, n, czero, cone, u, ldu);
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
                clascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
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
            claswp(n, a, lda, 1, (m - 1), &w2_, 1);
        }
    }
    if !(rowprm) {
        rtmp = {
            let ow2_ = 0;

            clange(
                Norm::Max,
                m,
                n,
                a,
                lda,
                &mut wview(rwork.get_data_mut(), ow2_),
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
                clascl(MatrixType::General, 0, 0, (fr(m)).sqrt(), one, m, n, a, lda)?;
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
        let w2_n = (lcwork - n).max(1);
        let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        cgeqp3(m, n, a, lda, iwork, cwork, &mut w2_, &mut w4_)?;
        ierr = 0;
        vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    epsln = slamch(MachineParam::Eps);
    sfmin = slamch(MachineParam::SafeMin);
    nr = n;
    if accla {
        nr = 1;
        rtmp = ((fr(n)).sqrt() * epsln);
        'l3002: {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, n, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    if (a[(p, p)].modulus() < (rtmp * a[(1_i32, 1_i32)].modulus())) {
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
                    if ((a[(p, p)].modulus() < (epsln * a[((p - 1), (p - 1))].modulus()))
                        || (a[(p, p)].modulus() < sfmin))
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
                    if (a[(p, p)].modulus() == zero) {
                        break 'l3502;
                    }
                    nr += 1;

                    p += st_;
                }
            }
        }

        if conda {
            {
                clacpy(Some(Uplo::Upper), n, n, a, lda, v, ldv);
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    rtmp = {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        scnrm2(p, &rview(v.get_data(), ow2_), 1)
                    };
                    {
                        let ow2_ = (1 - 1 + (p - 1) * (v.get_shape()[0] as i32));

                        csscal(p, (one / rtmp), &mut wview(v.get_data_mut(), ow2_), 1);
                    }

                    p += st_;
                }
            }
            if !(lsvec || rsvec) {
                {
                    let w2_n = (cwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(cwork, 0, i32::min(w2_n, i32::max(1, 2 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (rwork.len() as i32 - 0).max(1);
                    let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = cpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(cwork, 0, i32::min(w2_n, i32::max(1, 2 * (nr))), &w2_, &w2_o);
                    vput_(rwork, 0, i32::min(w4_n, i32::max(1, (nr))), &w4_, &w4_o);
                }
            } else {
                {
                    let w2_n = (cwork.len() as i32 - ((n + 1) - 1)).max(1);
                    let mut w2_ = vwin(cwork, ((n + 1) - 1), i32::min(w2_n, i32::max(1, 2 * (nr))));
                    let w2_o = w2_.clone();
                    let w4_n = (rwork.len() as i32 - 0).max(1);
                    let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (nr))));
                    let w4_o = w4_.clone();
                    let r_ = cpocon(Uplo::Upper, nr, v, ldv, one, &mut w2_, &mut w4_)?;
                    rtmp = r_;
                    ierr = 0;
                    vput_(
                        cwork,
                        ((n + 1) - 1),
                        i32::min(w2_n, i32::max(1, 2 * (nr))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(rwork, 0, i32::min(w4_n, i32::max(1, (nr))), &w4_, &w4_o);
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
                    a[(p, p)] = (a[(p, p)]).conjugate();
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            a[(q, p)] = (a[(p, q)]).conjugate();
                            if (q <= nr) {
                                a[(p, q)] = czero;
                            }

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
            {
                let w2_n = (lcwork).max(1);
                let mut w2_ = vwin(cwork, 0, w2_n);
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((n), (nr)))),
                );
                let w4_o = w4_.clone();
                let r_ = cgesvd(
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
                    &mut w4_,
                )?;
                info = r_;
                vput_(cwork, 0, w2_n, &w2_, &w2_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    &w4_,
                    &w4_o,
                );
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
                            &mut MatMut::new(&mut a.get_data_mut()[o0_..], l0_, l0_, c0_),
                            lda,
                        );
                    }
                }
            }
            {
                let w2_n = (lcwork).max(1);
                let mut w2_ = vwin(cwork, 0, w2_n);
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((nr), (n)))),
                );
                let w4_o = w4_.clone();
                let r_ = cgesvd(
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
                    &mut w4_,
                )?;
                info = r_;
                vput_(cwork, 0, w2_n, &w2_, &w2_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w4_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    &w4_,
                    &w4_o,
                );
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
                            u[(q, p)] = (a[(p, q)]).conjugate();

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
                        claset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                let w6_n = (lcwork - n).max(1);
                let mut w6_ = vwin(cwork, ((n + 1) - 1), w6_n);
                let w6_o = w6_.clone();
                let w8_n = (rwork.len() as i32 - 0).max(1);
                let mut w8_ = vwin(
                    rwork,
                    0,
                    i32::min(w8_n, i32::max(1, 5 * i32::min((n), (nr)))),
                );
                let w8_o = w8_.clone();
                let r_ = cgesvd(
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
                    &mut w8_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                mput_(u, 0, w4_ld, w4_c, &w4_, &w4_o);
                vput_(cwork, ((n + 1) - 1), w6_n, &w6_, &w6_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w8_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    &w8_,
                    &w8_o,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                p = lo_;
                while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                    u[(p, p)] = (u[(p, p)]).conjugate();
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                        q = lo_;
                        while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                            ctmp = (u[(q, p)]).conjugate();
                            u[(q, p)] = (u[(p, q)]).conjugate();
                            u[(p, q)] = ctmp;

                            q += st_;
                        }
                    }

                    p += st_;
                }
            }
        } else {
            {
                clacpy(Some(Uplo::Upper), nr, n, a, lda, u, ldu);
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                let w4_n = (lcwork - n).max(1);
                let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                let w4_o = w4_.clone();
                let w6_n = (rwork.len() as i32 - 0).max(1);
                let mut w6_ = vwin(
                    rwork,
                    0,
                    i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                );
                let w6_o = w6_.clone();
                let r_ = cgesvd(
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
                    &mut w6_,
                )?;
                info = r_;
                mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                vput_(
                    rwork,
                    0,
                    i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    &w6_,
                    &w6_o,
                );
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
                    claset(
                        None,
                        (m - nr),
                        nr,
                        czero,
                        czero,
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
                        claset(
                            None,
                            nr,
                            (n1 - nr),
                            czero,
                            czero,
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
                        claset(
                            None,
                            (m - nr),
                            (n1 - nr),
                            czero,
                            cone,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
            }
        }
        if !(wntuf) {
            {
                let w2_n = (lcwork - n).max(1);
                let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                cunmqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    cwork,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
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
                claswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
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
                            v[(q, p)] = (a[(p, q)]).conjugate();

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
                        claset(
                            Some(Uplo::Upper),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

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
                                    v[(p, q)] = (v[(q, p)]).conjugate();

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                        claset(
                            None,
                            n,
                            (n - nr),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(u, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

                                q += st_;
                            }
                        }

                        p += st_;
                    }
                }
                {
                    clapmt(false, n, n, v, ldv, iwork);
                }
            }
        } else {
            {
                clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                        claset(
                            Some(Uplo::Lower),
                            (nr - 1),
                            (nr - 1),
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                        claset(
                            None,
                            (n - nr),
                            n,
                            czero,
                            czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, n, n, v, ldv, iwork);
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
                                v[(q, p)] = (a[(p, q)]).conjugate();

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
                            claset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((n), (nr)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        v[(p, p)] = (v[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (v[(q, p)]).conjugate();
                                v[(q, p)] = (v[(p, q)]).conjugate();
                                v[(p, q)] = ctmp;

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
                                    v[(p, q)] = (v[(q, p)]).conjugate();

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
                }
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                    p = lo_;
                    while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                        u[(p, p)] = (u[(p, p)]).conjugate();
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), nr, 1);
                            q = lo_;
                            while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                ctmp = (u[(q, p)]).conjugate();
                                u[(q, p)] = (u[(p, q)]).conjugate();
                                u[(p, q)] = ctmp;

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
                            claset(
                                None,
                                (m - nr),
                                nr,
                                czero,
                                czero,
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
                                claset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    czero,
                                    czero,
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
                                claset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    czero,
                                    cone,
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
                                    v[(q, p)] = (a[(p, q)]).conjugate();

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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            claset(
                                None,
                                n,
                                (n - nr),
                                czero,
                                czero,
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
                        let w4_n = (lcwork - n).max(1);
                        let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            v[(p, p)] = (v[(p, p)]).conjugate();
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    ctmp = (v[(q, p)]).conjugate();
                                    v[(q, p)] = (v[(p, q)]).conjugate();
                                    v[(p, q)] = ctmp;

                                    q += st_;
                                }
                            }

                            p += st_;
                        }
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            u[(p, p)] = (u[(p, p)]).conjugate();
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    ctmp = (u[(q, p)]).conjugate();
                                    u[(q, p)] = (u[(p, q)]).conjugate();
                                    u[(p, q)] = ctmp;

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
                                claset(
                                    None,
                                    (m - n),
                                    n,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        n,
                                        (n1 - n),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        czero,
                                        cone,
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
                                    u[(q, (nr + p))] = (a[(p, q)]).conjugate();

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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cgeqrf(n, nr, &mut w2_, ldu, &mut w4_, &mut w6_)?;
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((n), (nr)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, nr, 1);
                        p = lo_;
                        while (st_ > 0 && p <= hi_) || (st_ < 0 && p >= hi_) {
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                q = lo_;
                                while (st_ > 0 && q <= hi_) || (st_ < 0 && q >= hi_) {
                                    v[(q, p)] = (u[(p, (nr + q))]).conjugate();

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
                            claset(
                                Some(Uplo::Upper),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                        let w4_n = ((lcwork - n) - nr).max(1);
                        let mut w4_ = vwin(cwork, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                            &w6_,
                            &w6_o,
                        );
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
                            claset(
                                None,
                                (n - nr),
                                nr,
                                czero,
                                czero,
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
                            claset(
                                None,
                                nr,
                                (n - nr),
                                czero,
                                czero,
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
                            claset(
                                None,
                                (n - nr),
                                (n - nr),
                                czero,
                                cone,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(cwork.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cunmqr(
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
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - nr),
                                    nr,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        czero,
                                        cone,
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
                    clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                            claset(
                                Some(Uplo::Lower),
                                (nr - 1),
                                (nr - 1),
                                czero,
                                czero,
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
                    let w4_n = (lcwork - n).max(1);
                    let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                    let w4_o = w4_.clone();
                    let w6_n = (rwork.len() as i32 - 0).max(1);
                    let mut w6_ = vwin(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                    );
                    let w6_o = w6_.clone();
                    let r_ = cgesvd(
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
                        &mut w6_,
                    )?;
                    info = r_;
                    mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                    vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                    vput_(
                        rwork,
                        0,
                        i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (n)))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    clapmt(false, nr, n, v, ldv, iwork);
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
                            claset(
                                None,
                                (m - nr),
                                nr,
                                czero,
                                czero,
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
                                claset(
                                    None,
                                    nr,
                                    (n1 - nr),
                                    czero,
                                    czero,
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
                                claset(
                                    None,
                                    (m - nr),
                                    (n1 - nr),
                                    czero,
                                    cone,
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
                        clacpy(Some(Uplo::Upper), nr, n, a, lda, v, ldv);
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
                                claset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            claset(
                                None,
                                (n - nr),
                                n,
                                czero,
                                czero,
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
                        let w4_n = (lcwork - n).max(1);
                        let mut w4_ = vwin(cwork, ((n + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, ((n + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((n), (n)))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - n),
                                    n,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        n,
                                        (n1 - n),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - n),
                                        (n1 - n),
                                        czero,
                                        cone,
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

                        clacpy(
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
                                claset(
                                    Some(Uplo::Lower),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                        );
                        let w4_o = w4_.clone();
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cgelqf(nr, n, &mut w2_, ldu, &mut w4_, &mut w6_)?;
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(w4_n, i32::max(1, i32::min((nr), (n)))),
                            &w4_,
                            &w4_o,
                        );
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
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

                        clacpy(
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
                                claset(
                                    Some(Uplo::Upper),
                                    (nr - 1),
                                    (nr - 1),
                                    czero,
                                    czero,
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
                        let w4_n = ((lcwork - n) - nr).max(1);
                        let mut w4_ = vwin(cwork, (((n + nr) + 1) - 1), w4_n);
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                        );
                        let w6_o = w6_.clone();
                        let r_ = cgesvd(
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
                            &mut w6_,
                        )?;
                        info = r_;
                        mput_(v, 0, w2_ld, w2_c, &w2_, &w2_o);
                        vput_(cwork, (((n + nr) + 1) - 1), w4_n, &w4_, &w4_o);
                        vput_(
                            rwork,
                            0,
                            i32::min(w6_n, i32::max(1, 5 * i32::min((nr), (nr)))),
                            &w6_,
                            &w6_o,
                        );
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
                            claset(
                                None,
                                (n - nr),
                                nr,
                                czero,
                                czero,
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
                            claset(
                                None,
                                nr,
                                (n - nr),
                                czero,
                                czero,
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
                            claset(
                                None,
                                (n - nr),
                                (n - nr),
                                czero,
                                cone,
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
                            cwork,
                            ((n + 1) - 1),
                            i32::min(cwork.len() as i32 - ((n + 1) - 1), i32::max(1, (nr))),
                        );
                        let w6_n = ((lcwork - n) - nr).max(1);
                        let mut w6_ = vwin(cwork, (((n + nr) + 1) - 1), w6_n);
                        let w6_o = w6_.clone();
                        cunmlq(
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
                        vput_(cwork, (((n + nr) + 1) - 1), w6_n, &w6_, &w6_o);
                    }
                    {
                        clapmt(false, n, n, v, ldv, iwork);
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
                                claset(
                                    None,
                                    (m - nr),
                                    nr,
                                    czero,
                                    czero,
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
                                    claset(
                                        None,
                                        nr,
                                        (n1 - nr),
                                        czero,
                                        czero,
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
                                    claset(
                                        None,
                                        (m - nr),
                                        (n1 - nr),
                                        czero,
                                        cone,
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
                let w2_n = (lcwork - n).max(1);
                let mut w2_ = vwin(cwork, ((n + 1) - 1), w2_n);
                let w2_o = w2_.clone();
                cunmqr(
                    Side::Left,
                    Trans::NoTranspose,
                    m,
                    n1,
                    n,
                    a,
                    lda,
                    cwork,
                    u,
                    ldu,
                    &mut w2_,
                )?;
                ierr = 0;
                vput_(cwork, ((n + 1) - 1), w2_n, &w2_, &w2_o);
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
                claswp(n1, u, ldu, 1, (m - 1), &w2_, -(1));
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
                slaset(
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
                slascl(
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
