//! `orcsd2by1` / `uncsd2by1` (s, d, c, z) and their workspace queries.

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

use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mput_, mwin, rview, vput_, vwin, wview};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lapmr::{clapmr, dlapmr, slapmr, zlapmr};
use crate::lapmt::{clapmt, dlapmt, slapmt, zlapmt};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::{Trans, Uplo};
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
use super::bdb1::{
    cunbdb1, cunbdb1_work_size, dorbdb1, dorbdb1_work_size, sorbdb1, sorbdb1_work_size, zunbdb1,
    zunbdb1_work_size,
};
use super::bdb2::{
    cunbdb2, cunbdb2_work_size, dorbdb2, dorbdb2_work_size, sorbdb2, sorbdb2_work_size, zunbdb2,
    zunbdb2_work_size,
};
use super::bdb3::{
    cunbdb3, cunbdb3_work_size, dorbdb3, dorbdb3_work_size, sorbdb3, sorbdb3_work_size, zunbdb3,
    zunbdb3_work_size,
};
use super::bdb4::{
    cunbdb4, cunbdb4_work_size, dorbdb4, dorbdb4_work_size, sorbdb4, sorbdb4_work_size, zunbdb4,
    zunbdb4_work_size,
};

/// Real Single Precision implementation of `sorcsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorcsd2by1_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx21: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x21_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum1_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum1 = &mut dum1_s;
    let mut dum2_s: Fa<f32> =
        FortranArray::new(&vec![zero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let dum2 = &mut dum2_s;
    lwork = -1;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = (iphi + imax(1, (r_ - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = sorbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = sorbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = sorbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else {
            {
                let q_ = sorbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi(work[1_i32]));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        }
        lworkmin = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
                ((iorglq + lorglqmin) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        lworkopt = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
                ((iorglq + lorglqopt) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    slaset(None, p, p, zero, one, u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    slaset(None, (m - p), (m - p), zero, one, u2, ldu2);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    slacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    slaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    slacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    slaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w4_ =
                FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
            let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            );
            let w20_o = w20_.clone();
            let t_ = sbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                dum2,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    u1[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                slacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                &mut w4_,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
                &w22_,
                &w22_o,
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
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    u2[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                slacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    slapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    slapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            sorbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                scopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                scopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                slacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    slapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    slapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sorcsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorcsd2by1(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f32>,
    ldx11: i32,
    mut x21: &mut Fa<f32>,
    ldx21: i32,
    mut theta: &mut Fa<f32>,
    mut u1: &mut Fa<f32>,
    ldu1: i32,
    mut u2: &mut Fa<f32>,
    ldu2: i32,
    mut v1t: &mut Fa<f32>,
    ldv1t: i32,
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum1_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum1 = &mut dum1_s;
    let mut dum2_s: Fa<f32> =
        FortranArray::new(&vec![zero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let dum2 = &mut dum2_s;
    lwork = work.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = (iphi + imax(1, (r_ - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = sorbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = sorbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = sorbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else {
            {
                let q_ = sorbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi(work[1_i32]));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = sorgqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = sorgqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = sorglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = sbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        }
        lworkmin = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
                ((iorglq + lorglqmin) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        lworkopt = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
                ((iorglq + lorglqopt) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    slaset(None, p, p, zero, one, u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    slaset(None, (m - p), (m - p), zero, one, u2, ldu2);
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    slacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    slaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    slacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    slaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(info);
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w4_ =
                FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
            let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            );
            let w20_o = w20_.clone();
            let t_ = sbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                dum2,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    u1[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                slacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                &mut w4_,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
                &w22_,
                &w22_o,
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
            {
                slapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            sorbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    u2[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                sorgqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                slacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    slapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    slapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            sorbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                scopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                scopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                sorgqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                slacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    slacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                sorglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = sbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    slapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    slapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Real Double Precision implementation of `dorcsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorcsd2by1_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx21: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x21_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum1_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum1 = &mut dum1_s;
    let mut dum2_s: Fa<f64> =
        FortranArray::new(&vec![zero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let dum2 = &mut dum2_s;
    lwork = -1;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = (iphi + imax(1, (r_ - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = dorbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = dorbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = dorbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else {
            {
                let q_ = dorbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi(work[1_i32]));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        }
        lworkmin = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
                ((iorglq + lorglqmin) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        lworkopt = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
                ((iorglq + lorglqopt) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    dlaset(None, p, p, zero, one, u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    dlaset(None, (m - p), (m - p), zero, one, u2, ldu2);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    dlacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    dlaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    dlacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    dlaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w4_ =
                FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
            let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            );
            let w20_o = w20_.clone();
            let t_ = dbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                dum2,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    u1[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                dlacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                &mut w4_,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
                &w22_,
                &w22_o,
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
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    u2[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                dlacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    dlapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    dlapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            dorbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                dcopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                dcopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                dlacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    dlapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    dlapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dorcsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorcsd2by1(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f64>,
    ldx11: i32,
    mut x21: &mut Fa<f64>,
    ldx21: i32,
    mut theta: &mut Fa<f64>,
    mut u1: &mut Fa<f64>,
    ldu1: i32,
    mut u2: &mut Fa<f64>,
    ldu2: i32,
    mut v1t: &mut Fa<f64>,
    ldv1t: i32,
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum1_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum1 = &mut dum1_s;
    let mut dum2_s: Fa<f64> =
        FortranArray::new(&vec![zero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let dum2 = &mut dum2_s;
    lwork = work.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = (iphi + imax(1, (r_ - 1)));
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = dorbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = dorbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = dorbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi(work[1_i32]);
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        } else {
            {
                let q_ = dorbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi(work[1_i32]));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = dorgqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = dorgqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi(work[1_i32]));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = dorglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi(work[1_i32]));
            }
            {
                let q_ = dbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lbbcsd = toi(work[1_i32]);
        }
        lworkmin = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
                ((iorglq + lorglqmin) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        lworkopt = imax(
            imax(
                imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
                ((iorglq + lorglqopt) - 1),
            ),
            ((ibbcsd + lbbcsd) - 1),
        );
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    dlaset(None, p, p, zero, one, u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    dlaset(None, (m - p), (m - p), zero, one, u2, ldu2);
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    dlacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    dlaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    dlacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    dlaset(None, q, q, zero, one, v1t, ldv1t);
                }
            }
            {
                return Ok(info);
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w4_ =
                FortranArray::new(&vec![Default::default(); w4_n as usize], &[w4_n as usize]);
            let w6_n = (((q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = ((q).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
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
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w20_n, i32::max(1, 10 * (q) + 16)),
            );
            let w20_o = w20_.clone();
            let t_ = dbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                dum2,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    u1[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                dlacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                &mut w4_,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (p) + 16)),
                &w22_,
                &w22_o,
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
            {
                dlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            dorbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = one;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    u2[(j, 1_i32)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                dorgqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                dlacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - p).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - p) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - p) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    dlapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    dlapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            dorbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                dcopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                dcopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = zero;
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                dorgqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                dlacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    dlacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                dorglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(work, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (1, (((dum1.len() as i32 - 0).max(1) + 1 - 1) / 1).max(1));
            let mut w4_ = mwin(dum1, 0, w4_ld, i32::min(w4_c, i32::max(1, (m - q))));
            let w4_o = w4_.clone();
            let w6_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w6_ =
                FortranArray::new(&vec![Default::default(); w6_n as usize], &[w6_n as usize]);
            let w8_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w8_ =
                FortranArray::new(&vec![Default::default(); w8_n as usize], &[w8_n as usize]);
            let w10_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w10_ =
                FortranArray::new(&vec![Default::default(); w10_n as usize], &[w10_n as usize]);
            let w12_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w12_ =
                FortranArray::new(&vec![Default::default(); w12_n as usize], &[w12_n as usize]);
            let w14_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w14_ =
                FortranArray::new(&vec![Default::default(); w14_n as usize], &[w14_n as usize]);
            let w16_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w16_ =
                FortranArray::new(&vec![Default::default(); w16_n as usize], &[w16_n as usize]);
            let w18_n = ((m - q).max(1)).min(70 * (m + 1) + 4160);
            let mut w18_ =
                FortranArray::new(&vec![Default::default(); w18_n as usize], &[w18_n as usize]);
            let w20_n = (((m - q) - 1).max(1)).min(70 * (m + 1) + 4160);
            let mut w20_ =
                FortranArray::new(&vec![Default::default(); w20_n as usize], &[w20_n as usize]);
            let w22_n = (lbbcsd).max(1);
            let mut w22_ = vwin(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
            );
            let w22_o = w22_.clone();
            let t_ = dbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                1,
                v1t,
                ldv1t,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            childinfo = t_;
            vput_(
                work,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
                &w2_,
                &w2_o,
            );
            mput_(
                dum1,
                0,
                w4_ld,
                i32::min(w4_c, i32::max(1, (m - q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (ibbcsd - 1),
                i32::min(w22_n, i32::max(1, 10 * (m - q) + 16)),
                &w22_,
                &w22_o,
            );
        }
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    dlapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    dlapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Single Precision implementation of `cuncsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cuncsd2by1_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx21: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x21_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut theta_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let mut cdum_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let cdum = &mut cdum_s;
    lwork = -1;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = ((lwork == -(1)) || (lrwork == -(1)));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = cunbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = cunbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = cunbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else {
            {
                let q_ = cunbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi((work[1_i32]).real_part()));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        }
        lrworkmin = ((ibbcsd + lbbcsd) - 1);
        lrworkopt = lrworkmin;
        rwork[1_i32] = fr(lrworkopt);
        lworkmin = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
            ((iorglq + lorglqmin) - 1),
        );
        lworkopt = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
            ((iorglq + lorglqopt) - 1),
        );
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
        }
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(21);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    claset(None, p, p, T::from_real(zero), T::from_real(one), u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    claset(
                        None,
                        (m - p),
                        (m - p),
                        T::from_real(zero),
                        T::from_real(one),
                        u2,
                        ldu2,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    clacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    claset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    clacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    claset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
            let w20_n = ((lrwork - ibbcsd) + 1).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                cdum,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    u1[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                clacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                cdum,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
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
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    u2[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                clacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                cdum,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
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
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    clapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    clapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            cunbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                ccopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                ccopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                clacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - q).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - q) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - q).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - q) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - q).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - q) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - q).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - q) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                cdum,
                1,
                v1t,
                ldv1t,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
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
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    clapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    clapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cuncsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cuncsd2by1(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f32>>,
    ldx11: i32,
    mut x21: &mut Fa<Complex<f32>>,
    ldx21: i32,
    mut theta: &mut Fa<f32>,
    mut u1: &mut Fa<Complex<f32>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f32>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f32>>,
    ldv1t: i32,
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
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum_s: Fa<f32> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let mut cdum_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let cdum = &mut cdum_s;
    lwork = work.len() as i32;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = ((lwork == -(1)) || (lrwork == -(1)));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = cunbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = cunbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = cunbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else {
            {
                let q_ = cunbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi((work[1_i32]).real_part()));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = cungqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = cungqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = cunglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(sroundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = cbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                rwork.get_data_mut()[(1 - 1)] = sroundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        }
        lrworkmin = ((ibbcsd + lbbcsd) - 1);
        lrworkopt = lrworkmin;
        rwork[1_i32] = fr(lrworkopt);
        lworkmin = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
            ((iorglq + lorglqmin) - 1),
        );
        lworkopt = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
            ((iorglq + lorglqopt) - 1),
        );
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
        }
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(21);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    claset(None, p, p, T::from_real(zero), T::from_real(one), u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    claset(
                        None,
                        (m - p),
                        (m - p),
                        T::from_real(zero),
                        T::from_real(one),
                        u2,
                        ldu2,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    clacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    claset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    clacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    claset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
            let w20_n = ((lrwork - ibbcsd) + 1).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                cdum,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    u1[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                clacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                cdum,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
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
            {
                clapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            cunbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    u2[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                cungqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                clacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                cdum,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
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
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    clapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    clapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            cunbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                ccopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                ccopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                cungqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                clacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    clacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                cunglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - q).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - q) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - q).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - q) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - q).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - q) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - q).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - q) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = cbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                cdum,
                1,
                v1t,
                ldv1t,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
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
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    clapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    clapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}

/// Complex Double Precision implementation of `zuncsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zuncsd2by1_work_size(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx21: i32,
    ldu1: i32,
    ldu2: i32,
    ldv1t: i32,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut x11_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x11 = &mut x11_s;
    let mut x21_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let x21 = &mut x21_s;
    let mut theta_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let theta = &mut theta_s;
    let mut u1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u1 = &mut u1_s;
    let mut u2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let u2 = &mut u2_s;
    let mut v1t_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1, 1]);
    let v1t = &mut v1t_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&[0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let mut cdum_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let cdum = &mut cdum_s;
    lwork = -1;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = ((lwork == -(1)) || (lrwork == -(1)));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = zunbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = zunbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = zunbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else {
            {
                let q_ = zunbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi((work[1_i32]).real_part()));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        }
        lrworkmin = ((ibbcsd + lbbcsd) - 1);
        lrworkopt = lrworkmin;
        rwork[1_i32] = fr(lrworkopt);
        lworkmin = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
            ((iorglq + lorglqmin) - 1),
        );
        lworkopt = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
            ((iorglq + lorglqopt) - 1),
        );
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
        }
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(21);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    zlaset(None, p, p, T::from_real(zero), T::from_real(one), u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    zlaset(
                        None,
                        (m - p),
                        (m - p),
                        T::from_real(zero),
                        T::from_real(one),
                        u2,
                        ldu2,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    zlacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    zlaset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    zlacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    zlaset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(toi(work[1_i32].real_part()));
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
            let w20_n = ((lrwork - ibbcsd) + 1).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                cdum,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    u1[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                zlacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                cdum,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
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
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    u2[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                zlacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                cdum,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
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
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    zlapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    zlapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            zunbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                zcopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                zcopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                zlacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - q).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - q) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - q).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - q) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - q).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - q) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - q).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - q) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                cdum,
                1,
                v1t,
                ldv1t,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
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
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    zlapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    zlapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zuncsd2by1`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zuncsd2by1(
    jobu1: bool,
    jobu2: bool,
    jobv1t: bool,
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f64>>,
    ldx11: i32,
    mut x21: &mut Fa<Complex<f64>>,
    ldx21: i32,
    mut theta: &mut Fa<f64>,
    mut u1: &mut Fa<Complex<f64>>,
    ldu1: i32,
    mut u2: &mut Fa<Complex<f64>>,
    ldu2: i32,
    mut v1t: &mut Fa<Complex<f64>>,
    ldv1t: i32,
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
    let mut lwork: i32 = 0;
    let mut lrwork: i32 = 0;
    let mut lrworkmin: i32 = 0;
    let mut lrworkopt: i32 = 0;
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
    let mut j: i32 = 0;
    let mut lbbcsd: i32 = 0;
    let mut lorbdb: i32 = 0;
    let mut lorglq: i32 = 0;
    let mut lorglqmin: i32 = 0;
    let mut lorglqopt: i32 = 0;
    let mut lorgqr: i32 = 0;
    let mut lorgqrmin: i32 = 0;
    let mut lorgqropt: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut r_: i32 = 0;
    let mut lquery: bool = false;
    let mut wantu1: bool = false;
    let mut wantu2: bool = false;
    let mut wantv1t: bool = false;
    let mut dum_s: Fa<f64> = FortranArray::new(&[zero; 1_usize], &[1_usize]);
    let dum = &mut dum_s;
    let mut cdum_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; ((1) * (1)) as usize], &[1_usize, 1_usize]);
    let cdum = &mut cdum_s;
    lwork = work.len() as i32;
    lrwork = rwork.len() as i32;
    info = 0;
    wantu1 = jobu1;
    wantu2 = jobu2;
    wantv1t = jobv1t;
    lquery = ((lwork == -(1)) || (lrwork == -(1)));
    if (m < 0) {
        info = -(4);
    } else if ((p < 0) || (p > m)) {
        info = -(5);
    } else if ((q < 0) || (q > m)) {
        info = -(6);
    } else if (ldx11 < imax(1, p)) {
        info = -(8);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(10);
    } else if (wantu1 && (ldu1 < imax(1, p))) {
        info = -(13);
    } else if (wantu2 && (ldu2 < imax(1, (m - p)))) {
        info = -(15);
    } else if (wantv1t && (ldv1t < imax(1, q))) {
        info = -(17);
    }
    r_ = imin(imin(imin(p, (m - p)), q), (m - q));
    if (info == 0) {
        iphi = 2;
        ib11d = (iphi + imax(1, (r_ - 1)));
        ib11e = (ib11d + imax(1, r_));
        ib12d = (ib11e + imax(1, (r_ - 1)));
        ib12e = (ib12d + imax(1, r_));
        ib21d = (ib12e + imax(1, (r_ - 1)));
        ib21e = (ib21d + imax(1, r_));
        ib22d = (ib21e + imax(1, (r_ - 1)));
        ib22e = (ib22d + imax(1, r_));
        ibbcsd = (ib22e + imax(1, (r_ - 1)));
        itaup1 = 2;
        itaup2 = (itaup1 + imax(1, p));
        itauq1 = (itaup2 + imax(1, (m - p)));
        iorbdb = (itauq1 + imax(1, q));
        iorgqr = (itauq1 + imax(1, q));
        iorglq = (itauq1 + imax(1, q));
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;
        if (r_ == q) {
            {
                let q_ = zunbdb1_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size((q - 1), (q - 1), (q - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, (q - 1));
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobu1,
                    jobu2,
                    jobv1t,
                    false,
                    Trans::NoTranspose,
                    m,
                    p,
                    q,
                    ldu1,
                    ldu2,
                    ldv1t,
                    1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == p) {
            {
                let q_ = zunbdb2_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size((p - 1), (p - 1), (p - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (p - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobv1t,
                    false,
                    jobu1,
                    jobu2,
                    Trans::Transpose,
                    m,
                    q,
                    p,
                    ldv1t,
                    1,
                    ldu1,
                    ldu2,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else if (r_ == (m - p)) {
            {
                let q_ = zunbdb3_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = toi((work[1_i32]).real_part());
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size(((m - p) - 1), ((m - p) - 1), ((m - p) - 1));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, ((m - p) - 1));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, r_);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    false,
                    jobv1t,
                    jobu2,
                    jobu1,
                    Trans::Transpose,
                    m,
                    (m - q),
                    (m - p),
                    1,
                    ldv1t,
                    ldu2,
                    ldu1,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        } else {
            {
                let q_ = zunbdb4_work_size(m, p, q, ldx11, ldx21)?;
                work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                childinfo = 0;
            }
            lorbdb = (m + toi((work[1_i32]).real_part()));
            if (wantu1 && (p > 0)) {
                {
                    let q_ = zungqr_work_size(p, p, (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, p);
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    let q_ = zungqr_work_size((m - p), (m - p), (m - q));
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorgqrmin = imax(lorgqrmin, (m - p));
                lorgqropt = imax(lorgqropt, toi((work[1_i32]).real_part()));
            }
            if (wantv1t && (q > 0)) {
                {
                    let q_ = zunglq_work_size(q, q, q);
                    work.get_data_mut()[(1 - 1)] = T::from_real(droundup_lwork(q_));
                    childinfo = 0;
                }
                lorglqmin = imax(lorglqmin, q);
                lorglqopt = imax(lorglqopt, toi((work[1_i32]).real_part()));
            }
            {
                let q_ = zbbcsd_work_size(
                    jobu2,
                    jobu1,
                    false,
                    jobv1t,
                    Trans::NoTranspose,
                    m,
                    (m - p),
                    (m - q),
                    ldu2,
                    ldu1,
                    1,
                    ldv1t,
                )?;
                rwork.get_data_mut()[(1 - 1)] = droundup_lwork(q_);
                childinfo = 0;
            }
            lbbcsd = toi(rwork[1_i32]);
        }
        lrworkmin = ((ibbcsd + lbbcsd) - 1);
        lrworkopt = lrworkmin;
        rwork[1_i32] = fr(lrworkopt);
        lworkmin = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqrmin) - 1)),
            ((iorglq + lorglqmin) - 1),
        );
        lworkopt = imax(
            imax(((iorbdb + lorbdb) - 1), ((iorgqr + lorgqropt) - 1)),
            ((iorglq + lorglqopt) - 1),
        );
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(19);
        }
        if ((lrwork < lrworkmin) && !(lquery)) {
            info = -(21);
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
    lorgqr = ((lwork - iorgqr) + 1);
    lorglq = ((lwork - iorglq) + 1);
    if (r_ == 0) {
        if (q == 0) {
            if (wantu1 && (p > 0)) {
                {
                    zlaset(None, p, p, T::from_real(zero), T::from_real(one), u1, ldu1);
                }
            }
            if (wantu2 && ((m - p) > 0)) {
                {
                    zlaset(
                        None,
                        (m - p),
                        (m - p),
                        T::from_real(zero),
                        T::from_real(one),
                        u2,
                        ldu2,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == 0) && (m == q)) {
            if wantu2 {
                {
                    zlacpy(None, (m - p), q, x21, ldx21, u2, ldu2);
                }
            }
            if wantv1t {
                {
                    zlaset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
        if ((p == m) && (m == q)) {
            if wantu1 {
                {
                    zlacpy(None, p, q, x11, ldx11, u1, ldu1);
                }
            }
            if wantv1t {
                {
                    zlaset(
                        None,
                        q,
                        q,
                        T::from_real(zero),
                        T::from_real(one),
                        v1t,
                        ldv1t,
                    );
                }
            }
            {
                return Ok(info);
            }
        }
    }
    if (r_ == q) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb1(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let w2_ld = (ldx21).max(1);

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
                        ((1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (1 - 1 + (2 - 1) * (x21.get_shape()[0] as i32)))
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
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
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
                let w6_n = (lorglq).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (q - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zunglq((q - 1), (q - 1), (q - 1), &mut w2_, ldv1t, &w4_, &mut w6_)?;
                childinfo = 0;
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
            let w20_n = ((lrwork - ibbcsd) + 1).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobu1,
                jobu2,
                jobv1t,
                false,
                Trans::NoTranspose,
                m,
                p,
                q,
                theta,
                &mut w2_,
                u1,
                ldu1,
                u2,
                ldu2,
                v1t,
                ldv1t,
                cdum,
                1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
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
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == p) {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((p) - 1).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (p) - 1)));
            let w4_o = w4_.clone();
            let w6_n = (q).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb2(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
                i32::min(w4_n, i32::max(1, (p) - 1)),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (q))),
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
        if (wantu1 && (p > 0)) {
            u1[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    u1[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, (p - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (p - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        (p - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (p - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr((p - 1), (p - 1), (p - 1), &mut w2_, ldu1, &w4_, &mut w6_)?;
                childinfo = 0;
                mput_(
                    u1,
                    (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (p - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, (p - 1)) * 64)),
                    &w6_,
                    &w6_o,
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), q, u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                zlacpy(Some(Uplo::Upper), p, q, x11, ldx11, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobv1t,
                false,
                jobu1,
                jobu2,
                Trans::Transpose,
                m,
                q,
                p,
                theta,
                &mut w2_,
                v1t,
                ldv1t,
                cdum,
                1,
                u1,
                ldu1,
                u2,
                ldu2,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (p) - 1)),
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
            {
                zlapmt(false, (m - p), (m - p), u2, ldu2, iwork);
            }
        }
    } else if (r_ == (m - p)) {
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
            let w10_n = (lorbdb).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), w10_n);
            let w10_o = w10_.clone();
            zunbdb3(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_,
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
            vput_(work, (iorbdb - 1), w10_n, &w10_, &w10_o);
        }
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
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, q, u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
            u2[(1_i32, 1_i32)] = T::from_real(one);
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    u2[(j, 1_i32)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - p) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - p) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - p) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let (w2_ld, w2_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );
                let mut w2_ = mwin(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                );
                let w2_o = w2_.clone();
                let w4_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, ((m - p) - 1))),
                );
                let w6_n = (lorgqr).max(1);
                let mut w6_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                );
                let w6_o = w6_.clone();
                zungqr(
                    ((m - p) - 1),
                    ((m - p) - 1),
                    ((m - p) - 1),
                    &mut w2_,
                    ldu2,
                    &w4_,
                    &mut w6_,
                )?;
                childinfo = 0;
                mput_(
                    u2,
                    (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, ((m - p) - 1))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (iorgqr - 1),
                    i32::min(w6_n, i32::max(1, i32::max(1, ((m - p) - 1)) * 64)),
                    &w6_,
                    &w6_o,
                );
            }
        }
        if (wantv1t && (q > 0)) {
            {
                zlacpy(Some(Uplo::Upper), (m - p), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (r_))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, r_, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - p) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - p) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - p).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - p) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - p).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - p) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - p).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - p) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - p).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - p) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                false,
                jobv1t,
                jobu2,
                jobu1,
                Trans::Transpose,
                m,
                (m - q),
                (m - p),
                theta,
                &mut w2_,
                cdum,
                1,
                v1t,
                ldv1t,
                u2,
                ldu2,
                u1,
                ldu1,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - p) - 1)),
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
        if (q > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((q - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), q, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    zlapmt(false, p, q, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    zlapmr(false, q, q, v1t, ldv1t, iwork);
                }
            }
        }
    } else {
        {
            let w2_n = ((q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = ((m) - (q)).max(1);
            let mut w4_ = vwin(work, (itaup1 - 1), i32::min(w4_n, i32::max(1, (m) - (q))));
            let w4_o = w4_.clone();
            let w6_n = ((m) - (q)).max(1);
            let mut w6_ = vwin(work, (itaup2 - 1), i32::min(w6_n, i32::max(1, (m) - (q))));
            let w6_o = w6_.clone();
            let w8_n = (q).max(1);
            let mut w8_ = vwin(work, (itauq1 - 1), i32::min(w8_n, i32::max(1, (q))));
            let w8_o = w8_.clone();
            let w10_n = (m).max(1);
            let mut w10_ = vwin(work, (iorbdb - 1), i32::min(w10_n, i32::max(1, (m))));
            let w10_o = w10_.clone();
            let w12_n = (lorbdb - m).max(1);
            let mut w12_ = vwin(work, ((iorbdb + m) - 1), w12_n);
            let w12_o = w12_.clone();
            zunbdb4(
                m, p, q, x11, ldx11, x21, ldx21, theta, &mut w2_, &mut w4_, &mut w6_, &mut w8_,
                &mut w10_, &mut w12_,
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
                i32::min(w4_n, i32::max(1, (m) - (q))),
                &w4_,
                &w4_o,
            );
            vput_(
                work,
                (itaup2 - 1),
                i32::min(w6_n, i32::max(1, (m) - (q))),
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
                (iorbdb - 1),
                i32::min(w10_n, i32::max(1, (m))),
                &w10_,
                &w10_o,
            );
            vput_(work, ((iorbdb + m) - 1), w12_n, &w12_, &w12_o);
        }
        if (wantu2 && ((m - p) > 0)) {
            {
                let ow2_ = ((iorbdb + p) - 1);
                let ow4_ = 0;

                zcopy(
                    (m - p),
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u2.get_data_mut(), ow4_),
                    1,
                );
            }
        }
        if (wantu1 && (p > 0)) {
            {
                let ow2_ = (iorbdb - 1);
                let ow4_ = 0;

                zcopy(
                    p,
                    &rview(work.get_data(), ow2_),
                    1,
                    &mut wview(u1.get_data_mut(), ow4_),
                    1,
                );
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (2, p, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u1[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldu1).max(1),
                    (((u1.len() as i32 - (2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32))).max(1)
                        + (ldu1).max(1)
                        - 1)
                        / (ldu1).max(1))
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
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u1.get_shape()[0] as i32)).max(0) as usize)
                            .min(u1.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        (p - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut u1.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu1,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup1 - 1),
                    i32::min(work.len() as i32 - (itaup1 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr(p, p, (m - q), u1, ldu1, &w2_, &mut w4_)?;
                childinfo = 0;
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
                let (lo_, hi_, st_): (i32, i32, i32) = (2, (m - p), 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    u2[(1_i32, j)] = T::from_real(zero);
                    j += st_;
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldu2).max(1),
                    (((u2.len() as i32 - (2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32))).max(1)
                        + (ldu2).max(1)
                        - 1)
                        / (ldu2).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)).max(0) as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32 - (2 - 1 + (1 - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, ((m - q) - 1)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((2 - 1 + (2 - 1) * (u2.get_shape()[0] as i32)).max(0) as usize)
                            .min(u2.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, ((m - q) - 1)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Lower),
                        ((m - p) - 1),
                        ((m - q) - 1),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut u2.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldu2,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itaup2 - 1),
                    i32::min(work.len() as i32 - (itaup2 - 1), i32::max(1, (m - q))),
                );
                let w4_n = (lorgqr).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorgqr - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (m - p)) * 64)),
                );
                let w4_o = w4_.clone();
                zungqr((m - p), (m - p), (m - q), u2, ldu2, &w2_, &mut w4_)?;
                childinfo = 0;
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
                zlacpy(Some(Uplo::Upper), (m - q), q, x21, ldx21, v1t, ldv1t);
            }
            {
                let w2_ld = (ldx11).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - (((m - q) + 1) - 1
                            + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(x11.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x11.len() as i32
                                - (((m - q) + 1) - 1
                                    + (((m - q) + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - (m - q))),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        ((((m - q) + 1) - 1 + (((m - q) + 1) - 1) * (v1t.get_shape()[0] as i32))
                            .max(0) as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - (m - q))))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (p - (m - q)),
                        (q - (m - q)),
                        &MatRef::new(&x11.get_data()[o0_..], l0_, l0_, c0_),
                        ldx11,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ld = (ldx21).max(1);

                let (w4_ld, w4_c) = (
                    (ldv1t).max(1),
                    (((v1t.len() as i32
                        - ((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)))
                        .max(1)
                        + (ldv1t).max(1)
                        - 1)
                        / (ldv1t).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        ((((m - q) + 1) - 1 + ((p + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(x21.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(
                            ((x21.len() as i32
                                - (((m - q) + 1) - 1
                                    + ((p + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w2_ld
                                - 1)
                                / w2_ld,
                            i32::max(1, (q - p)),
                        )) as usize,
                    );
                    let (o1_, l1_, c1_) = (
                        (((p + 1) - 1 + ((p + 1) - 1) * (v1t.get_shape()[0] as i32)).max(0)
                            as usize)
                            .min(v1t.get_data().len()),
                        (w4_ld) as usize,
                        (i32::min(w4_c, i32::max(1, (q - p)))) as usize,
                    );
                    zlacpy(
                        Some(Uplo::Upper),
                        (-(p) + q),
                        (q - p),
                        &MatRef::new(&x21.get_data()[o0_..], l0_, l0_, c0_),
                        ldx21,
                        &mut MatMut::new(&mut v1t.get_data_mut()[o1_..], l1_, l1_, c1_),
                        ldv1t,
                    );
                }
            }
            {
                let w2_ = vwin(
                    work,
                    (itauq1 - 1),
                    i32::min(work.len() as i32 - (itauq1 - 1), i32::max(1, (q))),
                );
                let w4_n = (lorglq).max(1);
                let mut w4_ = vwin(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                );
                let w4_o = w4_.clone();
                zunglq(q, q, q, v1t, ldv1t, &w2_, &mut w4_)?;
                childinfo = 0;
                vput_(
                    work,
                    (iorglq - 1),
                    i32::min(w4_n, i32::max(1, i32::max(1, (q)) * 64)),
                    &w4_,
                    &w4_o,
                );
            }
        }
        {
            let w2_n = ((m - q) - 1).max(1);
            let mut w2_ = vwin(rwork, (iphi - 1), i32::min(w2_n, i32::max(1, (m - q) - 1)));
            let w2_o = w2_.clone();
            let w4_n = (m - q).max(1);
            let mut w4_ = vwin(rwork, (ib11d - 1), w4_n);
            let w4_o = w4_.clone();
            let w6_n = ((m - q) - 1).max(1);
            let mut w6_ = vwin(rwork, (ib11e - 1), w6_n);
            let w6_o = w6_.clone();
            let w8_n = (m - q).max(1);
            let mut w8_ = vwin(rwork, (ib12d - 1), w8_n);
            let w8_o = w8_.clone();
            let w10_n = ((m - q) - 1).max(1);
            let mut w10_ = vwin(rwork, (ib12e - 1), w10_n);
            let w10_o = w10_.clone();
            let w12_n = (m - q).max(1);
            let mut w12_ = vwin(rwork, (ib21d - 1), w12_n);
            let w12_o = w12_.clone();
            let w14_n = ((m - q) - 1).max(1);
            let mut w14_ = vwin(rwork, (ib21e - 1), w14_n);
            let w14_o = w14_.clone();
            let w16_n = (m - q).max(1);
            let mut w16_ = vwin(rwork, (ib22d - 1), w16_n);
            let w16_o = w16_.clone();
            let w18_n = ((m - q) - 1).max(1);
            let mut w18_ = vwin(rwork, (ib22e - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lbbcsd).max(1);
            let mut w20_ = vwin(rwork, (ibbcsd - 1), w20_n);
            let w20_o = w20_.clone();
            let t_ = zbbcsd(
                jobu2,
                jobu1,
                false,
                jobv1t,
                Trans::NoTranspose,
                m,
                (m - p),
                (m - q),
                theta,
                &mut w2_,
                u2,
                ldu2,
                u1,
                ldu1,
                cdum,
                1,
                v1t,
                ldv1t,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                &mut w12_,
                &mut w14_,
                &mut w16_,
                &mut w18_,
                &mut w20_,
            )?;
            childinfo = t_;
            vput_(
                rwork,
                (iphi - 1),
                i32::min(w2_n, i32::max(1, (m - q) - 1)),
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
        if (p > r_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, r_, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = ((p - r_) + i);
                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = ((r_ + 1), p, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    iwork[i] = (i - r_);
                    i += st_;
                }
            }
            if wantu1 {
                {
                    zlapmt(false, p, p, u1, ldu1, iwork);
                }
            }
            if wantv1t {
                {
                    zlapmr(false, p, q, v1t, ldv1t, iwork);
                }
            }
        }
    }
    {
        return Ok(info);
    }

    Ok(info)
}
