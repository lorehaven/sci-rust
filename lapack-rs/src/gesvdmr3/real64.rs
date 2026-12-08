//! `gesvdmr3`: double precision routines.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::default_trait_access,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::identity_op,
    clippy::items_after_statements,
    clippy::unnecessary_min_or_max
)]

use fortran_array::prelude::*;
use num_core::{One, Zero};

use crate::bdsvdmr3::dbdsvdmr3;
use crate::blas::copy::dcopy;
use crate::error::{LapackError, Result};
use crate::gebrd::dgebrd;
use crate::gelqf::dgelqf;
use crate::geqrf::dgeqrf;
use crate::helpers::win::{mput_, mwin, mwview, rview, vput_, vwin, wview};
use crate::ilaenv::ilaenv;
use crate::lacpy::dlacpy;
use crate::lamch::MachineParam;
use crate::lamch::dlamch;
use crate::lange::dlange;
use crate::lascl::dlascl;
use crate::laset::dlaset;
use crate::options::{EigJob, EigRange, MatrixType, Norm, Side, Trans, Uplo, Vect};
use crate::ormbr::dormbr;
use crate::ormlq::dormlq;
use crate::ormqr::dormqr;

type Fa<T> = FortranArray<T>;

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// Real Double Precision implementation of `dgesvdmr3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dgesvdmr3_work_size(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    lda: i32,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<f64> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let s = &mut s_s;
    let mut u_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut vt_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let vt = &mut vt_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32;

    let ns: i32;

    let rngtgk: EigRange;

    let mut i: i32;
    let id: i32;
    let ie: i32;
    let ilqf: i32;
    let iltgk: i32;
    let iqrf: i32;
    let mut iscl: i32;
    let itau: i32;
    let itaup: i32;
    let itauq: i32;
    let mut itemp: i32;
    let itgkz: i32;
    let iutgk: i32;
    let mut j: i32;
    let mut maxwrk: i32 = 0;

    let mut minwrk: i32;
    let mut mnthr: i32 = 0;

    let mut dum_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let lwork: i32 = -1;
    let lquery: bool = lwork == -(1);
    let minmn: i32 = imin(m, n);
    let wantu: bool = jobu == EigJob::Vectors;
    let wantvt: bool = jobvt == EigJob::Vectors;
    let jobz: EigJob = if wantu || wantvt {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let alls: bool = range == EigRange::All;
    let vals: bool = range == EigRange::Value;
    let inds: bool = range == EigRange::Index;
    info = 0;
    if !(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors) {
        info = -(1);
    } else if !(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if m > lda {
        info = -(7);
    } else if minmn > 0 {
        if vals {
            if vl < zero {
                info = -(8);
            } else if vu <= vl {
                info = -(9);
            }
        } else if inds {
            if (il < 1) || (il > imax(1, minmn)) {
                info = -(10);
            } else if (iu < imin(minmn, il)) || (iu > minmn) {
                info = -(11);
            }
        }
        if info == 0 {
            if wantu && (ldu < m) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if ldvt < ((iu - il) + 1) {
                        info = -(17);
                    }
                } else if ldvt < minmn {
                    info = -(17);
                }
            }
        }
    }
    if info == 0 {
        minwrk = 1;
        maxwrk = 1;
        if minmn > 0 {
            if m >= n {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if m >= mnthr {
                    maxwrk = n + (n * ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1)));
                    maxwrk = imax(
                        maxwrk,
                        (n * (n + 5)) + ((2 * n) * ilaenv(1, "DGEBRD", " ", n, n, -(1), -(1))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 3) + 6)) + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 3) + 6)) + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1))),
                        );
                    }
                    minwrk = n * ((n * 3) + 20);
                } else {
                    maxwrk = (4 * n) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1)));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 2) + 5)) + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 2) + 5)) + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1))),
                        );
                    }
                    minwrk = imax(n * ((n * 2) + 19), (4 * n) + m);
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if n >= mnthr {
                    maxwrk = m + (m * ilaenv(1, "DGELQF", " ", m, n, -(1), -(1)));
                    maxwrk = imax(
                        maxwrk,
                        (m * (m + 5)) + ((2 * m) * ilaenv(1, "DGEBRD", " ", m, m, -(1), -(1))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 3) + 6)) + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 3) + 6)) + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1))),
                        );
                    }
                    minwrk = m * ((m * 3) + 20);
                } else {
                    maxwrk = (4 * m) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1)));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 2) + 5)) + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 2) + 5)) + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1))),
                        );
                    }
                    minwrk = imax(m * ((m * 2) + 19), (4 * m) + n);
                }
            }
        }
        minwrk = (minwrk + ((5 * minmn) * minmn)) + (23 * minmn);
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = fr(maxwrk);
        if (lwork < minwrk) && !(lquery) {
            info = -(19);
        }
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    } else if lquery {
        {
            return Ok(work[1_i32]);
        }
    }
    if (m == 0) || (n == 0) {
        {
            return Ok(work[1_i32]);
        }
    }
    if alls {
        rngtgk = EigRange::Index;
        iltgk = 1;
        iutgk = imin(m, n);
    } else if inds {
        rngtgk = EigRange::Index;
        iltgk = il;
        iutgk = iu;
    } else {
        rngtgk = EigRange::Value;
        iltgk = 0;
        iutgk = 0;
    }
    let eps: f64 = dlamch(MachineParam::Precision);
    let smlnum: f64 = (dlamch(MachineParam::SafeMin)).sqrt() / eps;
    let bignum: f64 = one / smlnum;
    let anrm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::Max,
            m,
            n,
            a,
            lda,
            &mut wview(dum.get_data_mut(), ow2_),
        )
    };
    iscl = 0;
    if (anrm > zero) && (anrm < smlnum) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
        }
    } else if anrm > bignum {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
        }
    }
    if m >= n {
        if m >= mnthr {
            itau = 1;
            itemp = itau + n;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, itau - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, itemp - 1, w4_n);
                let w4_o = w4_.clone();
                dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                vput_(
                    work,
                    itau - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            id = iqrf + (n * n);
            ie = id + n;
            itauq = ie + n;
            itaup = itauq + n;
            itemp = itaup + n;
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let ow2_ = iqrf - 1;
                let lw2_ = w2_ld;
                let cw2_ = i32::min(w2_c, i32::max(1, n));

                dlacpy(
                    Some(Uplo::Upper),
                    n,
                    n,
                    a,
                    lda,
                    &mut mwview(work.get_data_mut(), ow2_, lw2_, cw2_),
                    n,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((iqrf + 1) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, n - 1))) as usize,
                    );
                    dlaset(
                        Some(Uplo::Lower),
                        n - 1,
                        n - 1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        n,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, iqrf - 1, w2_ld, i32::min(w2_c, i32::max(1, n)));
                let w2_o = w2_.clone();
                let w4_n = (imin(n, n)).max(1);
                let mut w4_ = vwin(work, id - 1, i32::min(w4_n, i32::max(1, i32::min(n, n))));
                let w4_o = w4_.clone();
                let w6_n = (imin(n, n) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(n, n) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin(n, n)).max(1);
                let mut w8_ = vwin(work, itauq - 1, i32::min(w8_n, i32::max(1, i32::min(n, n))));
                let w8_o = w8_.clone();
                let w10_n = (imin(n, n)).max(1);
                let mut w10_ = vwin(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(n, n))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, itemp - 1, w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                mput_(
                    work,
                    iqrf - 1,
                    w2_ld,
                    i32::min(w2_c, i32::max(1, n)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    id - 1,
                    i32::min(w4_n, i32::max(1, i32::min(n, n))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(n, n) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w8_n, i32::max(1, i32::min(n, n))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(n, n))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, itemp - 1, w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = itgkz + (n * ((n * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, n)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    n,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    n * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, ns))) as usize,
                        );
                        dlaset(
                            None,
                            m - n,
                            ns,
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        iqrf - 1,
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, itauq - 1, work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, itemp - 1, w6_n);
                    let w6_o = w6_.clone();
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        n,
                        ns,
                        n,
                        &w2_,
                        n,
                        &w4_,
                        u,
                        ldu,
                        &mut w6_,
                    )?;
                    vput_(work, itemp - 1, w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        itau - 1,
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, n)),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = itgkz + n;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        iqrf - 1,
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, itaup - 1, work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, itemp - 1, w6_n);
                    let w6_o = w6_.clone();
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        n,
                        &w2_,
                        n,
                        &w4_,
                        vt,
                        ldvt,
                        &mut w6_,
                    )?;
                    vput_(work, itemp - 1, w6_n, &w6_, &w6_o);
                }
            }
        } else {
            id = 1;
            ie = id + n;
            itauq = ie + n;
            itaup = itauq + n;
            itemp = itaup + n;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, id - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, n) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin(m, n)).max(1);
                let mut w6_ = vwin(work, itauq - 1, i32::min(w6_n, i32::max(1, i32::min(m, n))));
                let w6_o = w6_.clone();
                let w8_n = (imin(m, n)).max(1);
                let mut w8_ = vwin(work, itaup - 1, i32::min(w8_n, i32::max(1, i32::min(m, n))));
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, itemp - 1, w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                vput_(
                    work,
                    id - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, n))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, n))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, itemp - 1, w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = itgkz + (n * ((n * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, n)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    n,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    n * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, ns))) as usize,
                        );
                        dlaset(
                            None,
                            m - n,
                            ns,
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let w2_ = vwin(work, itauq - 1, work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = itgkz + n;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, itaup - 1, work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        n,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if n >= mnthr {
            itau = 1;
            itemp = itau + m;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, itau - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, itemp - 1, w4_n);
                let w4_o = w4_.clone();
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                vput_(
                    work,
                    itau - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            id = ilqf + (m * m);
            ie = id + m;
            itauq = ie + m;
            itaup = itauq + m;
            itemp = itaup + m;
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let ow2_ = ilqf - 1;
                let lw2_ = w2_ld;
                let cw2_ = i32::min(w2_c, i32::max(1, m));

                dlacpy(
                    Some(Uplo::Lower),
                    m,
                    m,
                    a,
                    lda,
                    &mut mwview(work.get_data_mut(), ow2_, lw2_, cw2_),
                    m,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((ilqf + m) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, m - 1))) as usize,
                    );
                    dlaset(
                        Some(Uplo::Upper),
                        m - 1,
                        m - 1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        m,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, ilqf - 1, w2_ld, i32::min(w2_c, i32::max(1, m)));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, m)).max(1);
                let mut w4_ = vwin(work, id - 1, i32::min(w4_n, i32::max(1, i32::min(m, m))));
                let w4_o = w4_.clone();
                let w6_n = (imin(m, m) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, m) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin(m, m)).max(1);
                let mut w8_ = vwin(work, itauq - 1, i32::min(w8_n, i32::max(1, i32::min(m, m))));
                let w8_o = w8_.clone();
                let w10_n = (imin(m, m)).max(1);
                let mut w10_ = vwin(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(m, m))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, itemp - 1, w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                mput_(
                    work,
                    ilqf - 1,
                    w2_ld,
                    i32::min(w2_c, i32::max(1, m)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    id - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, m))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, m) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, m))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(m, m))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, itemp - 1, w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = itgkz + (m * ((m * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, m)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    m,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    m * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        ilqf - 1,
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, itauq - 1, work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, itemp - 1, w6_n);
                    let w6_o = w6_.clone();
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        m,
                        &w2_,
                        m,
                        &w4_,
                        u,
                        ldu,
                        &mut w6_,
                    )?;
                    vput_(work, itemp - 1, w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                j = itgkz + m;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldvt).max(1),
                        (((vt.len() as i32
                            - (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)))
                            .max(1)
                            + (ldvt).max(1)
                            - 1)
                            / (ldvt).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)).max(0) as usize)
                                .min(vt.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, n - m))) as usize,
                        );
                        dlaset(
                            None,
                            ns,
                            n - m,
                            zero,
                            zero,
                            &mut MatMut::new(&mut vt.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldvt,
                        );
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        ilqf - 1,
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, itaup - 1, work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, itemp - 1, w6_n);
                    let w6_o = w6_.clone();
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        m,
                        m,
                        &w2_,
                        m,
                        &w4_,
                        vt,
                        ldvt,
                        &mut w6_,
                    )?;
                    vput_(work, itemp - 1, w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        itau - 1,
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, m)),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormlq(
                        Side::Right,
                        Trans::NoTranspose,
                        ns,
                        n,
                        m,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
        } else {
            id = 1;
            ie = id + m;
            itauq = ie + m;
            itaup = itauq + m;
            itemp = itaup + m;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, id - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, n) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin(m, n)).max(1);
                let mut w6_ = vwin(work, itauq - 1, i32::min(w6_n, i32::max(1, i32::min(m, n))));
                let w6_o = w6_.clone();
                let w8_n = (imin(m, n)).max(1);
                let mut w8_ = vwin(work, itaup - 1, i32::min(w8_n, i32::max(1, i32::min(m, n))));
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, itemp - 1, w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                vput_(
                    work,
                    id - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, n))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, n))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, itemp - 1, w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = itgkz + (m * ((m * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, m)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Lower,
                    jobz,
                    rngtgk,
                    m,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    m * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, itauq - 1, work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = itgkz + m;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldvt).max(1),
                        (((vt.len() as i32
                            - (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)))
                            .max(1)
                            + (ldvt).max(1)
                            - 1)
                            / (ldvt).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)).max(0) as usize)
                                .min(vt.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, n - m))) as usize,
                        );
                        dlaset(
                            None,
                            ns,
                            n - m,
                            zero,
                            zero,
                            &mut MatMut::new(&mut vt.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldvt,
                        );
                    }
                }
                {
                    let w2_ = vwin(work, itaup - 1, work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, itemp - 1, w4_n);
                    let w4_o = w4_.clone();
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        m,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                    vput_(work, itemp - 1, w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if (iscl == 1) && (ns > 0) {
        if anrm > bignum {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, 1))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        ns,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
            }
        } else if anrm < smlnum {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, 1))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        ns,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
            }
        }
    }
    work[1_i32] = fr(maxwrk);
    Ok(work[1_i32])
}

/// Real Double Precision implementation of `dgesvdmr3`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dgesvdmr3(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    a: &mut Fa<f64>,
    lda: i32,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    s: &mut Fa<f64>,
    u: &mut Fa<f64>,
    ldu: i32,
    vt: &mut Fa<f64>,
    ldvt: i32,
    work: &mut Fa<f64>,
    iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    let wcap_: i32 = 64 * (m + n) + 4160;
    let tcap_: i32 = m + n + 8;
    let bcap_: i32 = 5 * m.max(n) * m.max(n) + 48 * m.max(n) + 128;

    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut ns: i32;

    let rngtgk: EigRange;

    let mut i: i32;
    let id: i32;
    let ie: i32;
    let ilqf: i32;
    let iltgk: i32;
    let iqrf: i32;
    let mut iscl: i32;
    let itau: i32;
    let itaup: i32;
    let itauq: i32;
    let mut itemp: i32;
    let itgkz: i32;
    let iutgk: i32;
    let mut j: i32;
    let mut maxwrk: i32 = 0;

    let mut minwrk: i32;
    let mut mnthr: i32 = 0;

    let mut dum_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let lwork: i32 = work.len() as i32;
    ns = 0;
    let lquery: bool = lwork == -(1);
    let minmn: i32 = imin(m, n);
    let wantu: bool = jobu == EigJob::Vectors;
    let wantvt: bool = jobvt == EigJob::Vectors;
    let jobz: EigJob = if wantu || wantvt {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let alls: bool = range == EigRange::All;
    let vals: bool = range == EigRange::Value;
    let inds: bool = range == EigRange::Index;
    info = 0;
    if !(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors) {
        info = -(1);
    } else if !(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if m < 0 {
        info = -(4);
    } else if n < 0 {
        info = -(5);
    } else if m > lda {
        info = -(7);
    } else if minmn > 0 {
        if vals {
            if vl < zero {
                info = -(8);
            } else if vu <= vl {
                info = -(9);
            }
        } else if inds {
            if (il < 1) || (il > imax(1, minmn)) {
                info = -(10);
            } else if (iu < imin(minmn, il)) || (iu > minmn) {
                info = -(11);
            }
        }
        if info == 0 {
            if wantu && (ldu < m) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if ldvt < ((iu - il) + 1) {
                        info = -(17);
                    }
                } else if ldvt < minmn {
                    info = -(17);
                }
            }
        }
    }
    if info == 0 {
        minwrk = 1;
        maxwrk = 1;
        if minmn > 0 {
            if m >= n {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if m >= mnthr {
                    maxwrk = n + (n * ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1)));
                    maxwrk = imax(
                        maxwrk,
                        (n * (n + 5)) + ((2 * n) * ilaenv(1, "DGEBRD", " ", n, n, -(1), -(1))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 3) + 6)) + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 3) + 6)) + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1))),
                        );
                    }
                    minwrk = n * ((n * 3) + 20);
                } else {
                    maxwrk = (4 * n) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1)));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 2) + 5)) + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (n * ((n * 2) + 5)) + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1))),
                        );
                    }
                    minwrk = imax(n * ((n * 2) + 19), (4 * n) + m);
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if n >= mnthr {
                    maxwrk = m + (m * ilaenv(1, "DGELQF", " ", m, n, -(1), -(1)));
                    maxwrk = imax(
                        maxwrk,
                        (m * (m + 5)) + ((2 * m) * ilaenv(1, "DGEBRD", " ", m, m, -(1), -(1))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 3) + 6)) + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 3) + 6)) + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1))),
                        );
                    }
                    minwrk = m * ((m * 3) + 20);
                } else {
                    maxwrk = (4 * m) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1)));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 2) + 5)) + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            (m * ((m * 2) + 5)) + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1))),
                        );
                    }
                    minwrk = imax(m * ((m * 2) + 19), (4 * m) + n);
                }
            }
        }
        minwrk = (minwrk + ((5 * minmn) * minmn)) + (23 * minmn);
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = fr(maxwrk);
        if (lwork < minwrk) && !(lquery) {
            info = -(19);
        }
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    } else if lquery {
        {
            return Ok((ns, info));
        }
    }
    if (m == 0) || (n == 0) {
        {
            return Ok((ns, info));
        }
    }
    if alls {
        rngtgk = EigRange::Index;
        iltgk = 1;
        iutgk = imin(m, n);
    } else if inds {
        rngtgk = EigRange::Index;
        iltgk = il;
        iutgk = iu;
    } else {
        rngtgk = EigRange::Value;
        iltgk = 0;
        iutgk = 0;
    }
    let eps: f64 = dlamch(MachineParam::Precision);
    let smlnum: f64 = (dlamch(MachineParam::SafeMin)).sqrt() / eps;
    let bignum: f64 = one / smlnum;
    let anrm: f64 = {
        let ow2_ = 0;

        dlange(
            Norm::Max,
            m,
            n,
            a,
            lda,
            &mut wview(dum.get_data_mut(), ow2_),
        )
    };
    iscl = 0;
    if (anrm > zero) && (anrm < smlnum) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
        }
    } else if anrm > bignum {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
        }
    }
    if m >= n {
        if m >= mnthr {
            itau = 1;
            itemp = itau + n;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, itau - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                vput_(
                    work,
                    itau - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
            }
            iqrf = itemp;
            id = iqrf + (n * n);
            ie = id + n;
            itauq = ie + n;
            itaup = itauq + n;
            itemp = itaup + n;
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let ow2_ = iqrf - 1;
                let lw2_ = w2_ld;
                let cw2_ = i32::min(w2_c, i32::max(1, n));

                dlacpy(
                    Some(Uplo::Upper),
                    n,
                    n,
                    a,
                    lda,
                    &mut mwview(work.get_data_mut(), ow2_, lw2_, cw2_),
                    n,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((iqrf + 1) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, n - 1))) as usize,
                    );
                    dlaset(
                        Some(Uplo::Lower),
                        n - 1,
                        n - 1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        n,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, iqrf - 1, w2_ld, i32::min(w2_c, i32::max(1, n)));
                let w2_o = w2_.clone();
                let w4_n = (imin(n, n)).max(1);
                let mut w4_ = vwin(work, id - 1, i32::min(w4_n, i32::max(1, i32::min(n, n))));
                let w4_o = w4_.clone();
                let w6_n = (imin(n, n) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(n, n) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin(n, n)).max(1);
                let mut w8_ = vwin(work, itauq - 1, i32::min(w8_n, i32::max(1, i32::min(n, n))));
                let w8_o = w8_.clone();
                let w10_n = (imin(n, n)).max(1);
                let mut w10_ = vwin(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(n, n))),
                );
                let w10_o = w10_.clone();
                let w12_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w12_ =
                    FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
                dgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                mput_(
                    work,
                    iqrf - 1,
                    w2_ld,
                    i32::min(w2_c, i32::max(1, n)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    id - 1,
                    i32::min(w4_n, i32::max(1, i32::min(n, n))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(n, n) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w8_n, i32::max(1, i32::min(n, n))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(n, n))),
                    &w10_,
                    &w10_o,
                );
            }
            itgkz = itemp;
            itemp = itgkz + (n * ((n * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, n)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1)
                    .min(n + 1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((lwork - itemp) + 1).max(1)).min(bcap_);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    n,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    n * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, ns))) as usize,
                        );
                        dlaset(
                            None,
                            m - n,
                            ns,
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        iqrf - 1,
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(
                        work,
                        itauq - 1,
                        (work.len() as i32 - (itauq - 1)).min(tcap_),
                    );
                    let w6_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w6_ = FortranArray::new(
                        &vec![Default::default(); w6_n as usize],
                        &[w6_n as usize],
                    );
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        n,
                        ns,
                        n,
                        &w2_,
                        n,
                        &w4_,
                        u,
                        ldu,
                        &mut w6_,
                    )?;
                }
                {
                    let w2_ = vwin(
                        work,
                        itau - 1,
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, n)),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    info = 0;
                }
            }
            if wantvt {
                j = itgkz + n;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        iqrf - 1,
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(
                        work,
                        itaup - 1,
                        (work.len() as i32 - (itaup - 1)).min(tcap_),
                    );
                    let w6_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w6_ = FortranArray::new(
                        &vec![Default::default(); w6_n as usize],
                        &[w6_n as usize],
                    );
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        n,
                        &w2_,
                        n,
                        &w4_,
                        vt,
                        ldvt,
                        &mut w6_,
                    )?;
                    info = 0;
                }
            }
        } else {
            id = 1;
            ie = id + n;
            itauq = ie + n;
            itaup = itauq + n;
            itemp = itaup + n;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, id - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, n) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin(m, n)).max(1);
                let mut w6_ = vwin(work, itauq - 1, i32::min(w6_n, i32::max(1, i32::min(m, n))));
                let w6_o = w6_.clone();
                let w8_n = (imin(m, n)).max(1);
                let mut w8_ = vwin(work, itaup - 1, i32::min(w8_n, i32::max(1, i32::min(m, n))));
                let w8_o = w8_.clone();
                let w10_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                vput_(
                    work,
                    id - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, n))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, n))),
                    &w8_,
                    &w8_o,
                );
            }
            itgkz = itemp;
            itemp = itgkz + (n * ((n * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, n)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1)
                    .min(n + 1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((lwork - itemp) + 1).max(1)).min(bcap_);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    n,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    n * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldu).max(1),
                        (((u.len() as i32 - ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)))
                            .max(1)
                            + (ldu).max(1)
                            - 1)
                            / (ldu).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)).max(0) as usize)
                                .min(u.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, ns))) as usize,
                        );
                        dlaset(
                            None,
                            m - n,
                            ns,
                            zero,
                            zero,
                            &mut MatMut::new(&mut u.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldu,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        itauq - 1,
                        (work.len() as i32 - (itauq - 1)).min(tcap_),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                }
            }
            if wantvt {
                j = itgkz + n;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                n,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += n * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        itaup - 1,
                        (work.len() as i32 - (itaup - 1)).min(tcap_),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        n,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                }
            }
        }
    } else {
        if n >= mnthr {
            itau = 1;
            itemp = itau + m;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, itau - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w4_ =
                    FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                vput_(
                    work,
                    itau - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
            }
            ilqf = itemp;
            id = ilqf + (m * m);
            ie = id + m;
            itauq = ie + m;
            itaup = itauq + m;
            itemp = itaup + m;
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let ow2_ = ilqf - 1;
                let lw2_ = w2_ld;
                let cw2_ = i32::min(w2_c, i32::max(1, m));

                dlacpy(
                    Some(Uplo::Lower),
                    m,
                    m,
                    a,
                    lda,
                    &mut mwview(work.get_data_mut(), ow2_, lw2_, cw2_),
                    m,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((ilqf + m) - 1).max(0) as usize).min(work.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, m - 1))) as usize,
                    );
                    dlaset(
                        Some(Uplo::Upper),
                        m - 1,
                        m - 1,
                        zero,
                        zero,
                        &mut MatMut::new(&mut work.get_data_mut()[o0_..], l0_, l0_, c0_),
                        m,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, ilqf - 1, w2_ld, i32::min(w2_c, i32::max(1, m)));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, m)).max(1);
                let mut w4_ = vwin(work, id - 1, i32::min(w4_n, i32::max(1, i32::min(m, m))));
                let w4_o = w4_.clone();
                let w6_n = (imin(m, m) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, m) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin(m, m)).max(1);
                let mut w8_ = vwin(work, itauq - 1, i32::min(w8_n, i32::max(1, i32::min(m, m))));
                let w8_o = w8_.clone();
                let w10_n = (imin(m, m)).max(1);
                let mut w10_ = vwin(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(m, m))),
                );
                let w10_o = w10_.clone();
                let w12_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w12_ =
                    FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
                dgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                mput_(
                    work,
                    ilqf - 1,
                    w2_ld,
                    i32::min(w2_c, i32::max(1, m)),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    id - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, m))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, m) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, m))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w10_n, i32::max(1, i32::min(m, m))),
                    &w10_,
                    &w10_o,
                );
            }
            itgkz = itemp;
            itemp = itgkz + (m * ((m * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, m)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((lwork - itemp) + 1).max(1)).min(bcap_);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Upper,
                    jobz,
                    rngtgk,
                    m,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    m * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        ilqf - 1,
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(
                        work,
                        itauq - 1,
                        (work.len() as i32 - (itauq - 1)).min(tcap_),
                    );
                    let w6_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w6_ = FortranArray::new(
                        &vec![Default::default(); w6_n as usize],
                        &[w6_n as usize],
                    );
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        m,
                        &w2_,
                        m,
                        &w4_,
                        u,
                        ldu,
                        &mut w6_,
                    )?;
                    info = 0;
                }
            }
            if wantvt {
                j = itgkz + m;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldvt).max(1),
                        (((vt.len() as i32
                            - (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)))
                            .max(1)
                            + (ldvt).max(1)
                            - 1)
                            / (ldvt).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)).max(0) as usize)
                                .min(vt.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, n - m))) as usize,
                        );
                        dlaset(
                            None,
                            ns,
                            n - m,
                            zero,
                            zero,
                            &mut MatMut::new(&mut vt.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldvt,
                        );
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        ilqf - 1,
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(
                        work,
                        itaup - 1,
                        (work.len() as i32 - (itaup - 1)).min(tcap_),
                    );
                    let w6_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w6_ = FortranArray::new(
                        &vec![Default::default(); w6_n as usize],
                        &[w6_n as usize],
                    );
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        m,
                        m,
                        &w2_,
                        m,
                        &w4_,
                        vt,
                        ldvt,
                        &mut w6_,
                    )?;
                }
                {
                    let w2_ = vwin(
                        work,
                        itau - 1,
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, m)),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormlq(
                        Side::Right,
                        Trans::NoTranspose,
                        ns,
                        n,
                        m,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                    info = 0;
                }
            }
        } else {
            id = 1;
            ie = id + m;
            itauq = ie + m;
            itaup = itauq + m;
            itemp = itaup + m;
            {
                let w2_n = (imin(m, n)).max(1);
                let mut w2_ = vwin(work, id - 1, i32::min(w2_n, i32::max(1, i32::min(m, n))));
                let w2_o = w2_.clone();
                let w4_n = (imin(m, n) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin(m, n)).max(1);
                let mut w6_ = vwin(work, itauq - 1, i32::min(w6_n, i32::max(1, i32::min(m, n))));
                let w6_o = w6_.clone();
                let w8_n = (imin(m, n)).max(1);
                let mut w8_ = vwin(work, itaup - 1, i32::min(w8_n, i32::max(1, i32::min(m, n))));
                let w8_o = w8_.clone();
                let w10_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                let mut w10_ =
                    FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                vput_(
                    work,
                    id - 1,
                    i32::min(w2_n, i32::max(1, i32::min(m, n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    ie - 1,
                    i32::min(w4_n, i32::max(1, i32::min(m, n) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    itauq - 1,
                    i32::min(w6_n, i32::max(1, i32::min(m, n))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    itaup - 1,
                    i32::min(w8_n, i32::max(1, i32::min(m, n))),
                    &w8_,
                    &w8_o,
                );
            }
            itgkz = itemp;
            itemp = itgkz + (m * ((m * 2) + 1));
            {
                let w2_ = vwin(
                    work,
                    id - 1,
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, m)),
                );
                let w4_ = vwin(
                    work,
                    ie - 1,
                    i32::min(
                        work.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((work.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(work, itgkz - 1, w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((lwork - itemp) + 1).max(1)).min(bcap_);
                let mut w8_ = vwin(work, itemp - 1, w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = dbdsvdmr3(
                    Uplo::Lower,
                    jobz,
                    rngtgk,
                    m,
                    &w2_,
                    &w4_,
                    vl,
                    vu,
                    iltgk,
                    iutgk,
                    s,
                    &mut w6_,
                    m * 2,
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, itgkz - 1, w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, itemp - 1, w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = 1 - 1 + (i - 1) * (u.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(u.get_data_mut(), ow4_),
                                1,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        itauq - 1,
                        (work.len() as i32 - (itauq - 1)).min(tcap_),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormbr(
                        Vect::Q,
                        Side::Left,
                        Trans::NoTranspose,
                        m,
                        ns,
                        n,
                        a,
                        lda,
                        &w2_,
                        u,
                        ldu,
                        &mut w4_,
                    )?;
                    info = 0;
                }
            }
            if wantvt {
                j = itgkz + m;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let ow2_ = j - 1;
                            let ow4_ = i - 1 + (1 - 1) * (vt.get_shape()[0] as i32);

                            dcopy(
                                m,
                                &rview(work.get_data(), ow2_),
                                1,
                                &mut wview(vt.get_data_mut(), ow4_),
                                ldvt,
                            );
                        }
                        j += m * 2;
                        i += st_;
                    }
                }
                {
                    let (w2_ld, w2_c) = (
                        (ldvt).max(1),
                        (((vt.len() as i32
                            - (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)))
                            .max(1)
                            + (ldvt).max(1)
                            - 1)
                            / (ldvt).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)).max(0) as usize)
                                .min(vt.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(w2_c, i32::max(1, n - m))) as usize,
                        );
                        dlaset(
                            None,
                            ns,
                            n - m,
                            zero,
                            zero,
                            &mut MatMut::new(&mut vt.get_data_mut()[o0_..], l0_, l0_, c0_),
                            ldvt,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        work,
                        itaup - 1,
                        (work.len() as i32 - (itaup - 1)).min(tcap_),
                    );
                    let w4_n = (((lwork - itemp) + 1).max(1)).min(wcap_);
                    let mut w4_ = FortranArray::new(
                        &vec![Default::default(); w4_n as usize],
                        &[w4_n as usize],
                    );
                    dormbr(
                        Vect::P,
                        Side::Right,
                        Trans::Transpose,
                        ns,
                        n,
                        m,
                        a,
                        lda,
                        &w2_,
                        vt,
                        ldvt,
                        &mut w4_,
                    )?;
                    info = 0;
                }
            }
        }
    }
    if (iscl == 1) && (ns > 0) {
        if anrm > bignum {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, 1))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        bignum,
                        anrm,
                        ns,
                        1,
                        &mut MatMut::new(&mut s.get_data_mut()[o0_..], l0_, l0_, c0_),
                        minmn,
                    )?;
                }
                info = 0;
            }
        } else if anrm < smlnum {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        0_usize.min(s.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, 1))) as usize,
                    );
                    dlascl(
                        MatrixType::General,
                        0,
                        0,
                        smlnum,
                        anrm,
                        ns,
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
    Ok((ns, info))
}
