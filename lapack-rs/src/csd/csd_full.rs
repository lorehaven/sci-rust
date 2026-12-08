//! `orcsd` / `uncsd` (s, d, c, z) and their workspace queries.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::approx_constant,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::imprecise_flops,
    clippy::items_after_statements,
    clippy::suboptimal_flops,
    clippy::unreadable_literal,
    clippy::while_float,
    unreachable_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, vput_, vwin};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lapmr::{clapmr, dlapmr, slapmr, zlapmr};
use crate::lapmt::{clapmt, dlapmt, slapmt, zlapmt};
use crate::options::{Signs, Trans, Uplo};
use crate::orglq::{
    cunglq, cunglq_work_size, dorglq, dorglq_work_size, sorglq, sorglq_work_size, zunglq,
    zunglq_work_size,
};
use crate::orgqr::{
    cungqr, cungqr_work_size, dorgqr, dorgqr_work_size, sorgqr, sorgqr_work_size, zungqr,
    zungqr_work_size,
};
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};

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
use super::bbcsd::{
    cbbcsd, cbbcsd_work_size, dbbcsd, dbbcsd_work_size, sbbcsd, sbbcsd_work_size, zbbcsd,
    zbbcsd_work_size,
};
use super::bdb::{
    cunbdb, cunbdb_work_size, dorbdb, dorbdb_work_size, sorbdb, sorbdb_work_size, zunbdb,
    zunbdb_work_size,
};

/// Real Single Precision implementation of `sorcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x12_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x12 = &mut x12_s;
    let mut x21_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut x22_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x22 = &mut x22_s;
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut dummy_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dummy = &mut dummy_s;
    lwork = -1;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = sorcsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = sorcsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iphi = 2;
        itaup1 = (iphi + imax(1, (q - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorgqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi(work[1_i32]);
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi(work[1_i32]);
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi(work[1_i32]);
        lorbdbworkmin = lorbdbworkopt;
        ib11d = (itauq2 + imax(1, (m - q)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = sbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lbbcsdworkopt = toi(work[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lworkopt = (imax(
            imax(
                imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkopt),
        ) - 1);
        lworkmin = (imax(
            imax(
                imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkmin),
        ) - 1);
        work[1_i32] = fr(imax(lworkopt, lworkmin));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        sorbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                slacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                slacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                slacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                slacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                slacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                slacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w4_ = FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
        let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w6_ = FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
        let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w8_ = FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
        let w10_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w10_ =
            FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
        let w12_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w12_ =
            FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
        let w14_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w14_ =
            FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
        let w16_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w16_ =
            FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
        let w18_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w18_ =
            FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
        );
        let w20_o = w20_.clone();
        let t_ = sbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            &w20_,
            &w20_o,
        );
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                slapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                slapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                slapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sorcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f32>,
    ldx11: i32,
    mut x12: &mut Fa<f32>,
    ldx12: i32,
    mut x21: &mut Fa<f32>,
    ldx21: i32,
    mut x22: &mut Fa<f32>,
    ldx22: i32,
    mut theta: &mut Fa<f32>,
    mut u1: &mut Fa<f32>,
    ldu1: i32,
    mut u2: &mut Fa<f32>,
    ldu2: i32,
    mut v1t: &mut Fa<f32>,
    ldv1t: i32,
    mut v2t: &mut Fa<f32>,
    ldv2t: i32,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut dummy_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dummy = &mut dummy_s;
    lwork = work.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = sorcsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(info);
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = sorcsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iphi = 2;
        itaup1 = (iphi + imax(1, (q - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorgqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi(work[1_i32]);
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi(work[1_i32]);
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = sorbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi(work[1_i32]);
        lorbdbworkmin = lorbdbworkopt;
        ib11d = (itauq2 + imax(1, (m - q)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = sbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lbbcsdworkopt = toi(work[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lworkopt = (imax(
            imax(
                imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkopt),
        ) - 1);
        lworkmin = (imax(
            imax(
                imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkmin),
        ) - 1);
        work[1_i32] = fr(imax(lworkopt, lworkmin));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lwork - ibbcsd) + 1);
        }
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
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        sorbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                slacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                slacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                slacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                slacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                slacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                slacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w4_ = FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
        let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w6_ = FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
        let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w8_ = FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
        let w10_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w10_ =
            FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
        let w12_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w12_ =
            FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
        let w14_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w14_ =
            FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
        let w16_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w16_ =
            FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
        let w18_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w18_ =
            FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
        );
        let w20_o = w20_.clone();
        let t_ = sbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            &w20_,
            &w20_o,
        );
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                slapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                slapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                slapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dorcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorcsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x12_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x12 = &mut x12_s;
    let mut x21_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut x22_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x22 = &mut x22_s;
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    lwork = -1;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = dorcsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = dorcsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iphi = 2;
        itaup1 = (iphi + imax(1, (q - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorgqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi(work[1_i32]);
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi(work[1_i32]);
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi(work[1_i32]);
        lorbdbworkmin = lorbdbworkopt;
        ib11d = (itauq2 + imax(1, (m - q)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = dbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lbbcsdworkopt = toi(work[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lworkopt = (imax(
            imax(
                imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkopt),
        ) - 1);
        lworkmin = (imax(
            imax(
                imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkmin),
        ) - 1);
        work[1_i32] = fr(imax(lworkopt, lworkmin));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if lquery {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        dorbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                dlacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                dlacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                dlacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        dlacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    dorglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                dlacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                dlacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                dlacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w4_ = FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
        let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w6_ = FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
        let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w8_ = FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
        let w10_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w10_ =
            FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
        let w12_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w12_ =
            FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
        let w14_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w14_ =
            FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
        let w16_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w16_ =
            FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
        let w18_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w18_ =
            FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
        );
        let w20_o = w20_.clone();
        let t_ = dbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            &w20_,
            &w20_o,
        );
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                dlapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                dlapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                dlapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dorcsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorcsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f64>,
    ldx11: i32,
    mut x12: &mut Fa<f64>,
    ldx12: i32,
    mut x21: &mut Fa<f64>,
    ldx21: i32,
    mut x22: &mut Fa<f64>,
    ldx22: i32,
    mut theta: &mut Fa<f64>,
    mut u1: &mut Fa<f64>,
    ldu1: i32,
    mut u2: &mut Fa<f64>,
    ldu2: i32,
    mut v1t: &mut Fa<f64>,
    ldv1t: i32,
    mut v2t: &mut Fa<f64>,
    ldv2t: i32,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    lwork = work.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = dorcsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(info);
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w4_ = vwin(iwork, 0, w4_n);
            let w4_o = w4_.clone();
            let t_ = dorcsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(iwork, 0, w4_n, &w4_, &w4_o);
        }
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iphi = 2;
        itaup1 = (iphi + imax(1, (q - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorgqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi(work[1_i32]);
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi(work[1_i32]);
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = dorbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi(work[1_i32]);
        lorbdbworkmin = lorbdbworkopt;
        ib11d = (itauq2 + imax(1, (m - q)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = dbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lbbcsdworkopt = toi(work[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lworkopt = (imax(
            imax(
                imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkopt),
        ) - 1);
        lworkmin = (imax(
            imax(
                imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
                (iorbdb + lorbdbworkopt),
            ),
            (ibbcsd + lbbcsdworkmin),
        ) - 1);
        work[1_i32] = fr(imax(lworkopt, lworkmin));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(28);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lwork - ibbcsd) + 1);
        }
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
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        dorbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                dlacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                dlacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                dlacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        dlacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    dorglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                dlacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                dlacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = zero;
                    v1t[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                dlacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            {
                let w2_ld = (ldx22).max(1);

                let (w4_ld, w4_c) = (
                    (ldv2t).max(1),
                    (((v2t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv2t).max(1)
                        - 1)
                        / (ldv2t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x22.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x22.len() as i32
                                - ((p + 1) - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - q)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v2t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - q),
                        ((m - p) - q),
                        &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                        ldx22,
                        &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv2t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w4_ = FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
        let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w6_ = FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
        let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w8_ = FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
        let w10_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w10_ =
            FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
        let w12_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w12_ =
            FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
        let w14_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w14_ =
            FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
        let w16_n = ((q).max(1)).min(70 * (m + 1) + 4160);
        let mut w16_ =
            FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
        let w18_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
        let mut w18_ =
            FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
        );
        let w20_o = w20_.clone();
        let t_ = dbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            work,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (ibbcsd - 1),
            i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            &w20_,
            &w20_o,
        );
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                dlapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                dlapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                dlapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `cuncsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cuncsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x12_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x12 = &mut x12_s;
    let mut x21_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut x22_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x22 = &mut x22_s;
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut p1: i32 = 0;
    let mut q1: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut lrquery: bool = false;
    lwork = -1;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    lrquery = (lrwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = cuncsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_, &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = cuncsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (q - 1)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = cbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            rwork.get_data_mut()[0] = sroundup_lwork(q_);
            childinfo = 0;
        }
        lbbcsdworkopt = toi(rwork[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lrworkopt = ((ibbcsd + lbbcsdworkopt) - 1);
        lrworkmin = ((ibbcsd + lbbcsdworkmin) - 1);
        rwork[1_i32] = fr(lrworkopt);
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cungqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi((work[1_i32]).real_part());
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cunglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi((work[1_i32]).real_part());
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cunbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi((work[1_i32]).real_part());
        lorbdbworkmin = lorbdbworkopt;
        lworkopt = (imax(
            imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
            (iorbdb + lorbdbworkopt),
        ) - 1);
        lworkmin = (imax(
            imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
            (iorbdb + lorbdbworkmin),
        ) - 1);
        lworkopt = imax(lworkopt, lworkmin);
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery || lrquery)) {
            info = -(28);
        } else if ((lrwork < lrworkmin) && !(lquery || lrquery)) {
            info = -(30);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lrwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if (lquery || lrquery) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        cunbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                clacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                clacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                clacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        clacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    cunglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                clacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                clacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            p1 = imin((p + 1), m);
            q1 = imin((q + 1), m);
            {
                clacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            if (m > (p + q)) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)).max(0) as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - (p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        clacpy(
                            Some(Uplo::Lower),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (q).max(1);
        let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = ((q) - 1).max(1);
        let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
        let w8_o = w8_.clone();
        let w10_n = ((q) - 1).max(1);
        let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
        let w10_o = w10_.clone();
        let w12_n = (q).max(1);
        let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
        let w12_o = w12_.clone();
        let w14_n = ((q) - 1).max(1);
        let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
        let w14_o = w14_.clone();
        let w16_n = (q).max(1);
        let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
        let w16_o = w16_.clone();
        let w18_n = ((q) - 1).max(1);
        let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
        let w18_o = w18_.clone();
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
        let w20_o = w20_.clone();
        let t_ = cbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(rwork, (ib11d - 1), w4_n, &w4_, &w4_o);
        vput_(rwork, (ib11e - 1), w6_n, &w6_, &w6_o);
        vput_(rwork, (ib12d - 1), w8_n, &w8_, &w8_o);
        vput_(rwork, (ib12e - 1), w10_n, &w10_, &w10_o);
        vput_(rwork, (ib21d - 1), w12_n, &w12_, &w12_o);
        vput_(rwork, (ib21e - 1), w14_n, &w14_, &w14_o);
        vput_(rwork, (ib22d - 1), w16_n, &w16_, &w16_o);
        vput_(rwork, (ib22e - 1), w18_n, &w18_, &w18_o);
        vput_(rwork, (ibbcsd - 1), w20_n, &w20_, &w20_o);
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                clapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                clapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                clapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cuncsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cuncsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f32>>,
    ldx11: i32,
    mut x12: &mut Fa<Complex<f32>>,
    ldx12: i32,
    mut x21: &mut Fa<Complex<f32>>,
    ldx21: i32,
    mut x22: &mut Fa<Complex<f32>>,
    ldx22: i32,
    mut theta: &mut Fa<f32>,
    mut u1: &mut Fa<Complex<f32>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f32>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f32>>,
    ldv1t: i32,
    mut v2t: &mut Fa<Complex<f32>>,
    ldv2t: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut p1: i32 = 0;
    let mut q1: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut lrquery: bool = false;
    lwork = work.len() as i32;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    lrquery = (lrwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = cuncsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_, &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(info);
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = cuncsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (q - 1)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = cbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            rwork.get_data_mut()[0] = sroundup_lwork(q_);
            childinfo = 0;
        }
        lbbcsdworkopt = toi(rwork[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lrworkopt = ((ibbcsd + lbbcsdworkopt) - 1);
        lrworkmin = ((ibbcsd + lbbcsdworkmin) - 1);
        rwork[1_i32] = fr(lrworkopt);
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cungqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi((work[1_i32]).real_part());
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cunglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi((work[1_i32]).real_part());
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = cunbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi((work[1_i32]).real_part());
        lorbdbworkmin = lorbdbworkopt;
        lworkopt = (imax(
            imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
            (iorbdb + lorbdbworkopt),
        ) - 1);
        lworkmin = (imax(
            imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
            (iorbdb + lorbdbworkmin),
        ) - 1);
        lworkopt = imax(lworkopt, lworkmin);
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery || lrquery)) {
            info = -(28);
        } else if ((lrwork < lrworkmin) && !(lquery || lrquery)) {
            info = -(30);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lrwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if (lquery || lrquery) {
        {
            return Ok(info);
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        cunbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                clacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                clacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                clacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        clacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    cunglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                clacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                clacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            p1 = imin((p + 1), m);
            q1 = imin((q + 1), m);
            {
                clacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            if (m > (p + q)) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)).max(0) as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - (p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        clacpy(
                            Some(Uplo::Lower),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (q).max(1);
        let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = ((q) - 1).max(1);
        let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
        let w8_o = w8_.clone();
        let w10_n = ((q) - 1).max(1);
        let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
        let w10_o = w10_.clone();
        let w12_n = (q).max(1);
        let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
        let w12_o = w12_.clone();
        let w14_n = ((q) - 1).max(1);
        let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
        let w14_o = w14_.clone();
        let w16_n = (q).max(1);
        let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
        let w16_o = w16_.clone();
        let w18_n = ((q) - 1).max(1);
        let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
        let w18_o = w18_.clone();
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
        let w20_o = w20_.clone();
        let t_ = cbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(rwork, (ib11d - 1), w4_n, &w4_, &w4_o);
        vput_(rwork, (ib11e - 1), w6_n, &w6_, &w6_o);
        vput_(rwork, (ib12d - 1), w8_n, &w8_, &w8_o);
        vput_(rwork, (ib12e - 1), w10_n, &w10_, &w10_o);
        vput_(rwork, (ib21d - 1), w12_n, &w12_, &w12_o);
        vput_(rwork, (ib21e - 1), w14_n, &w14_, &w14_o);
        vput_(rwork, (ib22d - 1), w16_n, &w16_, &w16_o);
        vput_(rwork, (ib22e - 1), w18_n, &w18_, &w18_o);
        vput_(rwork, (ibbcsd - 1), w20_n, &w20_, &w20_o);
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                clapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                clapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                clapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zuncsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zuncsd_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
    ldv2t: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x12_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x12 = &mut x12_s;
    let mut x21_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut x22_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x22 = &mut x22_s;
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut v2t_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v2t = &mut v2t_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut p1: i32 = 0;
    let mut q1: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut lrquery: bool = false;
    lwork = -1;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    lrquery = (lrwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = zuncsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_, &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = zuncsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (q - 1)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = zbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            rwork.get_data_mut()[0] = droundup_lwork(q_);
            childinfo = 0;
        }
        lbbcsdworkopt = toi(rwork[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lrworkopt = ((ibbcsd + lbbcsdworkopt) - 1);
        lrworkmin = ((ibbcsd + lbbcsdworkmin) - 1);
        rwork[1_i32] = fr(lrworkopt);
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zungqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi((work[1_i32]).real_part());
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zunglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi((work[1_i32]).real_part());
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zunbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi((work[1_i32]).real_part());
        lorbdbworkmin = lorbdbworkopt;
        lworkopt = (imax(
            imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
            (iorbdb + lorbdbworkopt),
        ) - 1);
        lworkmin = (imax(
            imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
            (iorbdb + lorbdbworkmin),
        ) - 1);
        work[1_i32] = T::from_real(fr(imax(lworkopt, lworkmin)));
        if ((lwork < lworkmin) && !(lquery || lrquery)) {
            info = -(28);
        } else if ((lrwork < lrworkmin) && !(lquery || lrquery)) {
            info = -(30);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lrwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    } else if (lquery || lrquery) {
        {
            return Ok(toi(work[1_i32].real_part()));
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        zunbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                zlacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                zlacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                zlacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        zlacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    zunglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                zlacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                zlacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            p1 = imin((p + 1), m);
            q1 = imin((q + 1), m);
            {
                zlacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            if (m > (p + q)) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)).max(0) as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - (p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        zlacpy(
                            Some(Uplo::Lower),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (q).max(1);
        let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = ((q) - 1).max(1);
        let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
        let w8_o = w8_.clone();
        let w10_n = ((q) - 1).max(1);
        let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
        let w10_o = w10_.clone();
        let w12_n = (q).max(1);
        let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
        let w12_o = w12_.clone();
        let w14_n = ((q) - 1).max(1);
        let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
        let w14_o = w14_.clone();
        let w16_n = (q).max(1);
        let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
        let w16_o = w16_.clone();
        let w18_n = ((q) - 1).max(1);
        let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
        let w18_o = w18_.clone();
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
        let w20_o = w20_.clone();
        let t_ = zbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(rwork, (ib11d - 1), w4_n, &w4_, &w4_o);
        vput_(rwork, (ib11e - 1), w6_n, &w6_, &w6_o);
        vput_(rwork, (ib12d - 1), w8_n, &w8_, &w8_o);
        vput_(rwork, (ib12e - 1), w10_n, &w10_, &w10_o);
        vput_(rwork, (ib21d - 1), w12_n, &w12_, &w12_o);
        vput_(rwork, (ib21e - 1), w14_n, &w14_, &w14_o);
        vput_(rwork, (ib22d - 1), w16_n, &w16_, &w16_o);
        vput_(rwork, (ib22e - 1), w18_n, &w18_, &w18_o);
        vput_(rwork, (ibbcsd - 1), w20_n, &w20_, &w20_o);
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                zlapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                zlapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                zlapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zuncsd`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zuncsd(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    jobv2t: bool,
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f64>>,
    ldx11: i32,
    mut x12: &mut Fa<Complex<f64>>,
    ldx12: i32,
    mut x21: &mut Fa<Complex<f64>>,
    ldx21: i32,
    mut x22: &mut Fa<Complex<f64>>,
    ldx22: i32,
    mut theta: &mut Fa<f64>,
    mut u1: &mut Fa<Complex<f64>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f64>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f64>>,
    ldv1t: i32,
    mut v2t: &mut Fa<Complex<f64>>,
    ldv2t: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut transt: Trans = Trans::NoTranspose;
    let mut signst: Signs = Signs::Default;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ib11d: i32 = 0;
    let mut ib11e: i32 = 0;
    let mut ib12d: i32 = 0;
    let mut ib12e: i32 = 0;
    let mut ib21d: i32 = 0;
    let mut ib21e: i32 = 0;
    let mut ib22d: i32 = 0;
    let mut ib22e: i32 = 0;
    let mut ibbcsd: i32 = 0;
    let mut iorbdb: i32 = 0;
    let mut iorglq: i32 = 0;
    let mut iorgqr: i32 = 0;
    let mut iphi: i32 = 0;
    let mut itaup1: i32 = 0;
    let mut itaup2: i32 = 0;
    let mut itauq1: i32 = 0;
    let mut itauq2: i32 = 0;
    let mut j: i32 = 0;
    let mut lbbcsdwork: i32 = 0;
    let mut lbbcsdworkmin: i32 = 0;
    let mut lbbcsdworkopt: i32 = 0;
    let mut lorbdbwork: i32 = 0;
    let mut lorbdbworkmin: i32 = 0;
    let mut lorbdbworkopt: i32 = 0;
    let mut lorglqwork: i32 = 0;
    let mut lorglqworkmin: i32 = 0;
    let mut lorglqworkopt: i32 = 0;
    let mut lorgqrwork: i32 = 0;
    let mut lorgqrworkmin: i32 = 0;
    let mut lorgqrworkopt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut p1: i32 = 0;
    let mut q1: i32 = 0;
    let mut colmajor: bool = false;
    let mut defaultsigns: bool = false;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut wantv2t: bool = false;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
    let mut lrquery: bool = false;
    lwork = work.len() as i32;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    wantv2t = jobv2t;
    colmajor = !(trans == Trans::Transpose);
    defaultsigns = !(signs == Signs::Other);
    lquery = (lwork == -(1));
    lrquery = (lrwork == -(1));
    if (m < 0) {
        info = -(7);
    } else if ((p < 0) || (p > m)) {
        info = -(8);
    } else if ((q < 0) || (q > m)) {
        info = -(9);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(11);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(13);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(13);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(15);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(15);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(17);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(17);
    } else if (wantu1 && (ldu1 < p)) {
        info = -(20);
    } else if (wantu2 && (ldu2 < (m - p))) {
        info = -(22);
    } else if (wantv1t && (ldv1t < q)) {
        info = -(24);
    } else if (wantv2t && (ldv2t < (m - q))) {
        info = -(26);
    }
    if ((info == 0) && (imin(p, (m - p)) < imin(q, (m - q)))) {
        if colmajor {
            transt = Trans::Transpose;
        } else {
            transt = Trans::NoTranspose;
        }
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m) - imin(imin(imin((q), ((m) - (q))), (p)), ((m) - (p)))).max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = zuncsd(
                jobv1t, jobv2t, jobu1, jobu2, transt, signst, m, q, p, x11, ldx11, x21, ldx21, x12,
                ldx12, x22, ldx22, theta, v1t, ldv1t, v2t, ldv2t, u1, ldu1, u2, ldu2, &mut w2_,
                &mut w4_, &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(info);
        }
    }
    if ((info == 0) && ((m - q) < q)) {
        if defaultsigns {
            signst = Signs::Other;
        } else {
            signst = Signs::Default;
        }
        {
            let w2_n = (lwork).min(100 * (m) + 4160).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let w4_n = (lrwork).max(1);
            let mut w4_ = vwin(rwork, 0, w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m)
                - imin(
                    imin(imin((m - p), ((m) - (m - p))), (m - q)),
                    ((m) - (m - q)),
                ))
            .max(1);
            let mut w6_ = vwin(iwork, 0, w6_n);
            let w6_o = w6_.clone();
            let t_ = zuncsd(
                jobu2,
                jobu1,
                jobv2t,
                jobv1t,
                trans,
                signst,
                m,
                (m - p),
                (m - q),
                x22,
                ldx22,
                x21,
                ldx21,
                x12,
                ldx12,
                x11,
                ldx11,
                theta,
                u2,
                ldu2,
                u1,
                ldu1,
                v2t,
                ldv2t,
                v1t,
                ldv1t,
                &mut w2_,
                &mut w4_,
                &mut w6_,
            )?;
            info = t_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
            vput_(rwork, 0, w4_n, &w4_, &w4_o);
            vput_(iwork, 0, w6_n, &w6_, &w6_o);
        }
        {
            return Ok(info);
        }
    }
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (q - 1)));
        ib11e = (ib11d + imax(1, q));
        ib12d = (ib11e + imax(1, (q - 1)));
        ib12e = (ib12d + imax(1, q));
        ib21d = (ib12e + imax(1, (q - 1)));
        ib21e = (ib21d + imax(1, q));
        ib22d = (ib21e + imax(1, (q - 1)));
        ib22e = (ib22d + imax(1, q));
        ibbcsd = (ib22e + imax(1, (q - 1)));
        {
            let q_ = zbbcsd_work_size(
                jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, ldu1, ldu2, ldv1t, ldv2t,
            )?;
            rwork.get_data_mut()[0] = droundup_lwork(q_);
            childinfo = 0;
        }
        lbbcsdworkopt = toi(rwork[1_i32]);
        lbbcsdworkmin = lbbcsdworkopt;
        lrworkopt = ((ibbcsd + lbbcsdworkopt) - 1);
        lrworkmin = ((ibbcsd + lbbcsdworkmin) - 1);
        rwork[1_i32] = fr(lrworkopt);
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        itauq2 = (itauq1 + imax(1, q));
        iorgqr = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zungqr_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorgqrworkopt = toi((work[1_i32]).real_part());
        lorgqrworkmin = imax(1, (m - q));
        iorglq = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zunglq_work_size((m - q), (m - q), (m - q));
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorglqworkopt = toi((work[1_i32]).real_part());
        lorglqworkmin = imax(1, (m - q));
        iorbdb = (itauq2 + imax(1, (m - q)));
        {
            let q_ = zunbdb_work_size(trans, signs, m, p, q, ldx11, ldx12, ldx21, ldx22)?;
            work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
            childinfo = 0;
        }
        lorbdbworkopt = toi((work[1_i32]).real_part());
        lorbdbworkmin = lorbdbworkopt;
        lworkopt = (imax(
            imax((iorgqr + lorgqrworkopt), (iorglq + lorglqworkopt)),
            (iorbdb + lorbdbworkopt),
        ) - 1);
        lworkmin = (imax(
            imax((iorgqr + lorgqrworkmin), (iorglq + lorglqworkmin)),
            (iorbdb + lorbdbworkmin),
        ) - 1);
        work[1_i32] = T::from_real(fr(imax(lworkopt, lworkmin)));
        if ((lwork < lworkmin) && !(lquery || lrquery)) {
            info = -(28);
        } else if ((lrwork < lrworkmin) && !(lquery || lrquery)) {
            info = -(30);
        } else {
            lorgqrwork = ((lwork - iorgqr) + 1);
            lorglqwork = ((lwork - iorglq) + 1);
            lorbdbwork = ((lwork - iorbdb) + 1);
            lbbcsdwork = ((lrwork - ibbcsd) + 1);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(info);
        }
    } else if (lquery || lrquery) {
        {
            return Ok(info);
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (p).max(1);
        let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p))));
        let w4_o = w4_.clone();
        let w6_n = ((m) - (p)).max(1);
        let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (p))));
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
        let w8_o = w8_.clone();
        let w10_n = ((m) - (q)).max(1);
        let mut w10_ = vwin(work, (itauq2 - 1), i32::min(w10_n, i32::max(1, (m) - (q))));
        let w10_o = w10_.clone();
        let w12_n = (lorbdbwork).max(1);
        let mut w12_ = vwin(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
        );
        let w12_o = w12_.clone();
        zunbdb(
            trans, signs, m, p, q, x11, ldx11, x12, ldx12, x21, ldx21, x22, ldx22, theta, &mut w2_,
            &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
        )?;
        childinfo = 0;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(
            work,
            (itaup1 - 1),
            i32::min(w4_n, i32::max(1, (p))),
            &w4_,
            &w4_o,
        );
        vput_(
            work,
            (itaup2 - 1),
            i32::min(w6_n, i32::max(1, (m) - (p))),
            &w6_,
            &w6_o,
        );
        vput_(
            work,
            (itauq1 - 1),
            i32::min(w8_n, i32::max(1, (q))),
            &w8_,
            &w8_o,
        );
        vput_(
            work,
            (itauq2 - 1),
            i32::min(w10_n, i32::max(1, (m) - (q))),
            &w10_,
            &w10_o,
        );
        vput_(
            work,
            (iorbdb - 1),
            i32::min(w12_n, i32::max(1, 16 * (m) + 16)),
            &w12_,
            &w12_o,
        );
    }
    if colmajor {
        if (wantu1 && (p > 0)) {
            {
                zlacpy(Some(Uplo::Lower), p, q, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                zlacpy(Some(Uplo::Lower), (m - p), q, x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (1 - 1 + (2 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorglqwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            {
                zlacpy(Some(Uplo::Upper), p, (m - q), x12, ldx12, v2t, ldv2t);
            }
            if ((m - p) > q) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            (((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - ((q + 1) - 1 + ((p + 1) - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        zlacpy(
                            Some(Uplo::Upper),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            if (m > q) {
                {
                    let w2_ = vwin(
                        work,
                        (itauq2 - 1),
                        i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                    );
                    let w4_n = (lorglqwork).max(1);
                    let mut w4_ = vwin(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    );
                    let w4_o = w4_.clone();
                    zunglq((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                    info = 0;
                    vput_(
                        work,
                        (iorglq - 1),
                        i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                        &w4_,
                        &w4_o,
                    );
                }
            }
        }
    } else {
        if (wantu1 && (p > 0)) {
            {
                zlacpy(Some(Uplo::Upper), q, p, x11, ldx11, u1, ldu1);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                zlacpy(Some(Uplo::Upper), q, (m - p), x21, ldx21, u2, ldu2);
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglqwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)).max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32 - (2 - 1 + (1 - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)).max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (q - 1),
                        (q - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            v1t[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, q, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    v1t[(1_i32, j)] = T::from_real(zero);
                    v1t[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32 - (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32))).max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q - 1))),
                );
                let w6_n = (lorgqrwork).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                info = 0;
                mput_(
                    v1t,
                    (2 - 1 + (2 - 1) * (v1t.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (q - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv2t && ((m - q) > 0)) {
            p1 = imin((p + 1), m);
            q1 = imin((q + 1), m);
            {
                zlacpy(Some(Uplo::Lower), (m - q), p, x12, ldx12, v2t, ldv2t);
            }
            if (m > (p + q)) {
                {
                    let w2_ld = (ldx22).max(1);

                    let (w4_ld, w4_c) = (
                        (ldv2t).max(1),
                        (((v2t.len() as i32
                            - ((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)))
                            .max(1)
                            + (ldv2t).max(1)
                            - 1)
                            / (ldv2t).max(1))
                        .max(1),
                    );

                    {
                        let (o0_, l0_, c0_) = (
                            ((p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)).max(0) as usize)
                                .min(x22.get_data().len()),
                            (w2_ld) as usize,
                            (i32::min(
                                ((x22.len() as i32
                                    - (p1 - 1 + (q1 - 1) * (x22.get_shape()[0] as i32)))
                                    .max(1)
                                    + w2_ld
                                    - 1)
                                    / w2_ld,
                                i32::max(1, ((m - p) - q)),
                            )) as usize,
                        );
                        let (o1_, l1_, c1_) = (
                            (((p + 1) - 1 + ((p + 1) - 1) * (v2t.get_shape()[0] as i32)).max(0)
                                as usize)
                                .min(v2t.get_data().len()),
                            (w4_ld) as usize,
                            (i32::min(w4_c, i32::max(1, ((m - p) - q)))) as usize,
                        );
                        zlacpy(
                            Some(Uplo::Lower),
                            ((m - p) - q),
                            ((m - p) - q),
                            &MatRef::new(&x22.get_data()[o0_..], l0_, l0_, c0_),
                            ldx22,
                            &mut MatMut::new(&mut v2t.get_data_mut()[o1_..], l1_, l1_, c1_),
                            ldv2t,
                        );
                    }
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq2 - 1),
                    i32::min(work.len() as i32 - (itauq2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqrwork).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - q), (m - q), (m - q), v2t, ldv2t, &w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
    }
    {
        let w2_n = ((q) - 1).max(1);
        let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
        let w2_o = w2_.clone();
        let w4_n = (q).max(1);
        let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
        let w4_o = w4_.clone();
        let w6_n = ((q) - 1).max(1);
        let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
        let w6_o = w6_.clone();
        let w8_n = (q).max(1);
        let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
        let w8_o = w8_.clone();
        let w10_n = ((q) - 1).max(1);
        let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
        let w10_o = w10_.clone();
        let w12_n = (q).max(1);
        let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
        let w12_o = w12_.clone();
        let w14_n = ((q) - 1).max(1);
        let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
        let w14_o = w14_.clone();
        let w16_n = (q).max(1);
        let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
        let w16_o = w16_.clone();
        let w18_n = ((q) - 1).max(1);
        let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
        let w18_o = w18_.clone();
        let w20_n = (lbbcsdwork).max(1);
        let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
        let w20_o = w20_.clone();
        let t_ = zbbcsd(
            jobu1, jobu2, jobv1t, jobv2t, trans, m, p, q, theta, &mut w2_, u1, ldu1, u2, ldu2, v1t,
            ldv1t, v2t, ldv2t, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_, &mut w14_,
            &mut w16_, &mut w18_, &mut w20_,
        )?;
        info = t_;
        vput_(
            rwork,
            (iphi - 1),
            i32::min(w2_n, i32::max(1, (q) - 1)),
            &w2_,
            &w2_o,
        );
        vput_(rwork, (ib11d - 1), w4_n, &w4_, &w4_o);
        vput_(rwork, (ib11e - 1), w6_n, &w6_, &w6_o);
        vput_(rwork, (ib12d - 1), w8_n, &w8_, &w8_o);
        vput_(rwork, (ib12e - 1), w10_n, &w10_, &w10_o);
        vput_(rwork, (ib21d - 1), w12_n, &w12_, &w12_o);
        vput_(rwork, (ib21e - 1), w14_n, &w14_, &w14_o);
        vput_(rwork, (ib22d - 1), w16_n, &w16_, &w16_o);
        vput_(rwork, (ib22e - 1), w18_n, &w18_, &w18_o);
        vput_(rwork, (ibbcsd - 1), w20_n, &w20_, &w20_o);
    }
    if ((q > 0) && wantu2) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), (m - p), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - q);
                i += st_;
            }
        }
        if colmajor {
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        } else {
            {
                zlapmr(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    }
    if ((m > 0) && wantv2t) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (((m - p) - q) + i);
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), (m - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                iwork[i] = (i - p);
                i += st_;
            }
        }
        if !(colmajor) {
            {
                zlapmt(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        } else {
            {
                zlapmr(false, (m - q), (m - q), v2t, ldv2t, iwork);
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}
