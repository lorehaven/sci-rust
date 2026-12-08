//! `orbdb4` / `unbdb4` (s, d, c, z) and their workspace queries.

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

use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::rot::{csrot, drot, srot, zdrot};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{mwin, rview, sput_, swin, vput_, vwin, wview};
use crate::lacgv::{clacgv, zlacgv};
use crate::larf1f::larf1f_s;
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfgp::{clarfgp, dlarfgp, slarfgp, zlarfgp};
use crate::options::{Side, Trans};
use crate::roundup_lwork::sroundup_lwork;

type Fa<T> = FortranArray<T>;

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}
use super::bdb5::{cunbdb5, dorbdb5, sorbdb5, zunbdb5};

/// Real Single Precision implementation of `sorbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb4_work_size(m: i32, p: i32, q: i32, ldx11: i32, ldx21: i32) -> Result<i32> {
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
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut phantom_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phantom = &mut phantom_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f32 = zero;
    let mut s: f32 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = zero;
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    sorbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    sscal(p, lit(-1.0), &mut wview(phantom.get_data_mut(), ow2_), 1);
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    slarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    slarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = (phantom[1_i32]).atan2(phantom[(p + 1)]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    slarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        taup1[1_i32],
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    slarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        taup2[1_i32],
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    sorbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    sscal(
                        ((p - i) + 1),
                        lit(-1.0),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    slarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    slarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = (x11[(i, (i - 1))]).atan2(x21[(i, (i - 1))]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let w4_o = w4_.clone();
                srot(
                    ((q - i) + 1),
                    &mut w2_,
                    i32::signum(ldx11),
                    &mut w4_,
                    i32::signum(ldx21),
                    s,
                    -(c),
                );
                sput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = x21[(i, i)];
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sorbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb4(
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f32>,
    ldx11: i32,
    mut x21: &mut Fa<f32>,
    ldx21: i32,
    mut theta: &mut Fa<f32>,
    mut phi: &mut Fa<f32>,
    mut taup1: &mut Fa<f32>,
    mut taup2: &mut Fa<f32>,
    mut tauq1: &mut Fa<f32>,
    mut phantom: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f32 = zero;
    let mut s: f32 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    } else if lquery {
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = zero;
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    sorbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    sscal(p, lit(-1.0), &mut wview(phantom.get_data_mut(), ow2_), 1);
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    slarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    slarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = (phantom[1_i32]).atan2(phantom[(p + 1)]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    slarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        taup1[1_i32],
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    slarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        taup2[1_i32],
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    sorbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    sscal(
                        ((p - i) + 1),
                        lit(-1.0),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    slarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    slarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = (x11[(i, (i - 1))]).atan2(x21[(i, (i - 1))]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let w4_o = w4_.clone();
                srot(
                    ((q - i) + 1),
                    &mut w2_,
                    i32::signum(ldx11),
                    &mut w4_,
                    i32::signum(ldx21),
                    s,
                    -(c),
                );
                sput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = x21[(i, i)];
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                slarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dorbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb4_work_size(m: i32, p: i32, q: i32, ldx11: i32, ldx21: i32) -> Result<i32> {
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
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut phantom_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phantom = &mut phantom_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f64 = zero;
    let mut s: f64 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = zero;
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    dorbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    dscal(p, lit(-1.0), &mut wview(phantom.get_data_mut(), ow2_), 1);
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    dlarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    dlarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = (phantom[1_i32]).atan2(phantom[(p + 1)]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    dlarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        taup1[1_i32],
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    dlarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        taup2[1_i32],
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    dorbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    dscal(
                        ((p - i) + 1),
                        lit(-1.0),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    dlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    dlarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = (x11[(i, (i - 1))]).atan2(x21[(i, (i - 1))]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let w4_o = w4_.clone();
                drot(
                    ((q - i) + 1),
                    &mut w2_,
                    i32::signum(ldx11),
                    &mut w4_,
                    i32::signum(ldx21),
                    s,
                    -(c),
                );
                sput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = x21[(i, i)];
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dorbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb4(
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<f64>,
    ldx11: i32,
    mut x21: &mut Fa<f64>,
    ldx21: i32,
    mut theta: &mut Fa<f64>,
    mut phi: &mut Fa<f64>,
    mut taup1: &mut Fa<f64>,
    mut taup2: &mut Fa<f64>,
    mut tauq1: &mut Fa<f64>,
    mut phantom: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f64 = zero;
    let mut s: f64 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    } else if lquery {
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = zero;
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    dorbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    dscal(p, lit(-1.0), &mut wview(phantom.get_data_mut(), ow2_), 1);
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    dlarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    dlarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = (phantom[1_i32]).atan2(phantom[(p + 1)]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    dlarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        taup1[1_i32],
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    dlarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        taup2[1_i32],
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    dorbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    dscal(
                        ((p - i) + 1),
                        lit(-1.0),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    dlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    dlarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = (x11[(i, (i - 1))]).atan2(x21[(i, (i - 1))]);
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let w4_o = w4_.clone();
                drot(
                    ((q - i) + 1),
                    &mut w2_,
                    i32::signum(ldx11),
                    &mut w4_,
                    i32::signum(ldx21),
                    s,
                    -(c),
                );
                sput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                    &w2_,
                    &w2_o,
                );
                sput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                    &w4_,
                    &w4_o,
                );
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = x21[(i, i)];
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                dlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::Transpose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `cunbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb4_work_size(m: i32, p: i32, q: i32, ldx11: i32, ldx21: i32) -> Result<i32> {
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
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut phantom_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let phantom = &mut phantom_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f32 = zero;
    let mut s: f32 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = T::from_real(zero);
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    cunbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    cscal(
                        p,
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(phantom.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    clarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    clarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = ((phantom[1_i32]).real_part()).atan2((phantom[(p + 1)]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    clarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        (taup1[1_i32]).conjugate(),
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    clarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        (taup2[1_i32]).conjugate(),
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    cunbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    cscal(
                        ((p - i) + 1),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    clarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    clarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = ((x11[(i, (i - 1))]).real_part()).atan2((x21[(i, (i - 1))]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup1[i]).conjugate(),
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup2[i]).conjugate(),
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = vwin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = vwin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                );
                let w4_o = w4_.clone();
                csrot(((q - i) + 1), &mut w2_, ldx11, &mut w4_, ldx21, s, -(c));
                vput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = (x21[(i, i)]).real_part();
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cunbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb4(
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f32>>,
    ldx11: i32,
    mut x21: &mut Fa<Complex<f32>>,
    ldx21: i32,
    mut theta: &mut Fa<f32>,
    mut phi: &mut Fa<f32>,
    mut taup1: &mut Fa<Complex<f32>>,
    mut taup2: &mut Fa<Complex<f32>>,
    mut tauq1: &mut Fa<Complex<f32>>,
    mut phantom: &mut Fa<Complex<f32>>,
    mut work: &mut Fa<Complex<f32>>,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f32 = zero;
    let mut s: f32 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    } else if lquery {
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = T::from_real(zero);
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    cunbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    cscal(
                        p,
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(phantom.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    clarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    clarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = ((phantom[1_i32]).real_part()).atan2((phantom[(p + 1)]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    clarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        (taup1[1_i32]).conjugate(),
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    clarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        (taup2[1_i32]).conjugate(),
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    cunbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    cscal(
                        ((p - i) + 1),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    clarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    clarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = ((x11[(i, (i - 1))]).real_part()).atan2((x21[(i, (i - 1))]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup1[i]).conjugate(),
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup2[i]).conjugate(),
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = vwin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = vwin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                );
                let w4_o = w4_.clone();
                csrot(((q - i) + 1), &mut w2_, ldx11, &mut w4_, ldx21, s, -(c));
                vput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = (x21[(i, i)]).real_part();
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                clarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                clacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zunbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb4_work_size(m: i32, p: i32, q: i32, ldx11: i32, ldx21: i32) -> Result<i32> {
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
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut phantom_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let phantom = &mut phantom_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f64 = zero;
    let mut s: f64 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = -1;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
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
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = T::from_real(zero);
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    zunbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    zscal(
                        p,
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(phantom.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    zlarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    zlarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = ((phantom[1_i32]).real_part()).atan2((phantom[(p + 1)]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    zlarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        (taup1[1_i32]).conjugate(),
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    zlarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        (taup2[1_i32]).conjugate(),
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    zunbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    zscal(
                        ((p - i) + 1),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    zlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = ((x11[(i, (i - 1))]).real_part()).atan2((x21[(i, (i - 1))]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup1[i]).conjugate(),
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup2[i]).conjugate(),
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = vwin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = vwin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                );
                let w4_o = w4_.clone();
                zdrot(((q - i) + 1), &mut w2_, ldx11, &mut w4_, ldx21, s, -(c));
                vput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = (x21[(i, i)]).real_part();
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            i += st_;
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zunbdb4`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb4(
    m: i32,
    p: i32,
    q: i32,
    mut x11: &mut Fa<Complex<f64>>,
    ldx11: i32,
    mut x21: &mut Fa<Complex<f64>>,
    ldx21: i32,
    mut theta: &mut Fa<f64>,
    mut phi: &mut Fa<f64>,
    mut taup1: &mut Fa<Complex<f64>>,
    mut taup2: &mut Fa<Complex<f64>>,
    mut tauq1: &mut Fa<Complex<f64>>,
    mut phantom: &mut Fa<Complex<f64>>,
    mut work: &mut Fa<Complex<f64>>,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut c: f64 = zero;
    let mut s: f64 = zero;
    let mut childinfo: i32 = 0;
    let mut i: i32 = 0;
    let mut ilarf: i32 = 0;
    let mut iorbdb5: i32 = 0;
    let mut j: i32 = 0;
    let mut llarf: i32 = 0;
    let mut lorbdb5: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut lquery: bool = false;
    lwork = work.len() as i32;
    info = 0;
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(1);
    } else if ((p < (m - q)) || ((m - p) < (m - q))) {
        info = -(2);
    } else if ((q < (m - q)) || (q > m)) {
        info = -(3);
    } else if (ldx11 < imax(1, p)) {
        info = -(5);
    } else if (ldx21 < imax(1, (m - p))) {
        info = -(7);
    }
    if (info == 0) {
        ilarf = 2;
        llarf = imax(imax((q - 1), (p - 1)), ((m - p) - 1));
        iorbdb5 = 2;
        lorbdb5 = q;
        lworkopt = ((ilarf + llarf) - 1);
        lworkopt = imax(lworkopt, ((iorbdb5 + lorbdb5) - 1));
        lworkmin = lworkopt;
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(15);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(());
        }
    } else if lquery {
        {
            return Ok(());
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, (m - q), 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            if (i == 1) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                    j = lo_;
                    while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                        phantom[j] = T::from_real(zero);
                        j += st_;
                    }
                }
                {
                    let w2_n = (p).max(1);
                    let mut w2_ = vwin(phantom, (1 - 1), i32::min(w2_n, i32::max(1, (p))));
                    let w2_o = w2_.clone();
                    let w4_n = (m - p).max(1);
                    let mut w4_ =
                        vwin(phantom, ((p + 1) - 1), i32::min(w4_n, i32::max(1, (m - p))));
                    let w4_o = w4_.clone();
                    let w6_n = (lorbdb5).max(1);
                    let mut w6_ = vwin(work, (iorbdb5 - 1), i32::min(w6_n, i32::max(1, (q))));
                    let w6_o = w6_.clone();
                    zunbdb5(
                        p,
                        (m - p),
                        q,
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        x11,
                        ldx11,
                        x21,
                        ldx21,
                        &mut w6_,
                    )?;
                    childinfo = 0;
                    vput_(
                        phantom,
                        (1 - 1),
                        i32::min(w2_n, i32::max(1, (p))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(w4_n, i32::max(1, (m - p))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w6_n, i32::max(1, (q))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (1 - 1);

                    zscal(
                        p,
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(phantom.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = phantom[1_i32];
                    let mut t4_ = taup1[1_i32];
                    let ow3_ = (2 - 1);

                    zlarfgp(
                        p,
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[1_i32] = t1_;
                    taup1[1_i32] = t4_;
                }
                {
                    let mut t1_ = phantom[(p + 1)];
                    let mut t4_ = taup2[1_i32];
                    let ow3_ = ((p + 2) - 1);

                    zlarfgp(
                        (m - p),
                        &mut t1_,
                        &mut wview(phantom.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    phantom[(p + 1)] = t1_;
                    taup2[1_i32] = t4_;
                }
                theta[i] = ((phantom[1_i32]).real_part()).atan2((phantom[(p + 1)]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        phantom,
                        (1 - 1),
                        i32::min(
                            phantom.len() as i32 - (1 - 1),
                            i32::max(1, 1 + ((p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    zlarf1f(
                        Side::Left,
                        p,
                        q,
                        &w2_,
                        1,
                        (taup1[1_i32]).conjugate(),
                        x11,
                        ldx11,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
                {
                    let w2_ = vwin(
                        phantom,
                        ((p + 1) - 1),
                        i32::min(
                            phantom.len() as i32 - ((p + 1) - 1),
                            i32::max(1, 1 + ((m - p) - 1) * i32::abs(1)),
                        ),
                    );
                    let w4_n = (imax((m - p), (q))).max(1);
                    let mut w4_ = vwin(work, (ilarf - 1), i32::min(w4_n, i32::max(1, (q))));
                    let w4_o = w4_.clone();
                    zlarf1f(
                        Side::Left,
                        (m - p),
                        q,
                        &w2_,
                        1,
                        (taup2[1_i32]).conjugate(),
                        x21,
                        ldx21,
                        &mut w4_,
                    )?;
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w4_n, i32::max(1, (q))),
                        &w4_,
                        &w4_o,
                    );
                }
            } else {
                {
                    let w2_n = ((p - i) + 1).max(1);
                    let mut w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                    );
                    let w2_o = w2_.clone();
                    let w4_n = (((m - p) - i) + 1).max(1);
                    let mut w4_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                    );
                    let w4_o = w4_.clone();
                    let w6_ld = (ldx11).max(1);
                    let w6_ = mwin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        w6_ld,
                        i32::min(
                            ((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + w6_ld
                                - 1)
                                / w6_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w8_ld = (ldx21).max(1);
                    let w8_ = mwin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        w8_ld,
                        i32::min(
                            ((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + w8_ld
                                - 1)
                                / w8_ld,
                            i32::max(1, ((q - i) + 1)),
                        ),
                    );
                    let w10_n = (lorbdb5).max(1);
                    let mut w10_ = vwin(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w10_o = w10_.clone();
                    zunbdb5(
                        ((p - i) + 1),
                        (((m - p) - i) + 1),
                        ((q - i) + 1),
                        &mut w2_,
                        1,
                        &mut w4_,
                        1,
                        &w6_,
                        ldx11,
                        &w8_,
                        ldx21,
                        &mut w10_,
                    )?;
                    childinfo = 0;
                    vput_(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(w2_n, i32::max(1, ((p - i) + 1))),
                        &w2_,
                        &w2_o,
                    );
                    vput_(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(w4_n, i32::max(1, (((m - p) - i) + 1))),
                        &w4_,
                        &w4_o,
                    );
                    vput_(
                        work,
                        (iorbdb5 - 1),
                        i32::min(w10_n, i32::max(1, ((q - i) + 1))),
                        &w10_,
                        &w10_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    zscal(
                        ((p - i) + 1),
                        T::new(lit(-1.0), lit(0.0)),
                        &mut wview(x11.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x11[(i, (i - 1))];
                    let mut t4_ = taup1[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32));

                    zlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x11[(i, (i - 1))] = t1_;
                    taup1[i] = t4_;
                }
                {
                    let mut t1_ = x21[(i, (i - 1))];
                    let mut t4_ = taup2[i];
                    let ow3_ = ((i + 1) - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - p) - i) + 1),
                        &mut t1_,
                        &mut wview(x21.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x21[(i, (i - 1))] = t1_;
                    taup2[i] = t4_;
                }
                theta[i] = ((x11[(i, (i - 1))]).real_part()).atan2((x21[(i, (i - 1))]).real_part());
                c = (theta[i]).cos();
                s = (theta[i]).sin();
                {
                    let w2_ = vwin(
                        x11,
                        (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                        i32::min(
                            x11.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x11.get_shape()[0] as i32)),
                            i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax(((p - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            ((p - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup1[i]).conjugate(),
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = vwin(
                        x21,
                        (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                        i32::min(
                            x21.len() as i32
                                - (i - 1 + ((i - 1) - 1) * (x21.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - i) + 1), ((q - i) + 1))).max(1);
                    let mut w6_ = vwin(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                    );
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - p) - i) + 1),
                            ((q - i) + 1),
                            w2_.get_data(),
                            0,
                            1,
                            (taup2[i]).conjugate(),
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        (ilarf - 1),
                        i32::min(w6_n, i32::max(1, ((q - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
            }
            {
                let w2_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx11))).max(1);
                let mut w2_ = vwin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                );
                let w2_o = w2_.clone();
                let w4_n = (1 + ((((q - i) + 1) - 1) * i32::abs(ldx21))).max(1);
                let mut w4_ = vwin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                );
                let w4_o = w4_.clone();
                zdrot(((q - i) + 1), &mut w2_, ldx11, &mut w4_, ldx21, s, -(c));
                vput_(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    i32::min(w2_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx11))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    i32::min(w4_n, i32::max(1, 1 + (((q - i) + 1) - 1) * i32::abs(ldx21))),
                    &w4_,
                    &w4_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            c = (x21[(i, i)]).real_part();
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x21,
                    (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32 - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax(((m - p) - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                );
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        ((m - p) - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, ((m - p) - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            if (i < (m - q)) {
                s = (({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2((p - i), &rview(x11.get_data(), ow2_), 1)
                }) + ({
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                } * {
                    let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2(((m - p) - i), &rview(x21.get_data(), ow2_), 1)
                }))
                .sqrt();
                phi[i] = (s).atan2(c);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (((m - q) + 1), p, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            {
                let mut t1_ = x11[(i, i)];
                let mut t4_ = tauq1[i];
                let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x11.get_data_mut(), ow3_),
                    ldx11,
                    &mut t4_,
                );
                x11[(i, i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx11).max(1),
                    (((x11.len() as i32 - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx11).max(1)
                        - 1)
                        / (ldx11).max(1))
                    .max(1),
                );

                let w6_n = (imax((p - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (p - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (p - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x11.get_data_mut(),
                        co_,
                        ldx11,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (p - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let w2_ = swin(
                    x11,
                    (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx11,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - p), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - p))));
                let w6_o = w6_.clone();
                {
                    let co_ =
                        (((m - q) + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - p),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx11),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - p))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
            }
            i += st_;
        }
    }
    {
        let (lo_, hi_, st_): (i32, i32, i32) = ((p + 1), q, 1);
        i = lo_;
        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            {
                let mut t1_ = x21[((((m - q) + i) - p), i)];
                let mut t4_ = tauq1[i];
                let ow3_ = ((((m - q) + i) - p) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                zlarfgp(
                    ((q - i) + 1),
                    &mut t1_,
                    &mut wview(x21.get_data_mut(), ow3_),
                    ldx21,
                    &mut t4_,
                );
                x21[((((m - q) + i) - p), i)] = t1_;
                tauq1[i] = t4_;
            }
            {
                let w2_ = swin(
                    x21,
                    ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                    ((q - i) + 1),
                    ldx21,
                );
                let (w4_ld, w4_c) = (
                    (ldx21).max(1),
                    (((x21.len() as i32
                        - (((((m - q) + i) - p) + 1) - 1
                            + (i - 1) * (x21.get_shape()[0] as i32)))
                        .max(1)
                        + (ldx21).max(1)
                        - 1)
                        / (ldx21).max(1))
                    .max(1),
                );

                let w6_n = (imax((q - i), ((q - i) + 1))).max(1);
                let mut w6_ = vwin(work, (ilarf - 1), i32::min(w6_n, i32::max(1, (q - i))));
                let w6_o = w6_.clone();
                {
                    let co_ = (((((m - q) + i) - p) + 1) - 1
                        + (i - 1) * (x21.get_shape()[0] as i32))
                        .max(0) as usize;
                    larf1f_s(
                        Side::Right,
                        (q - i),
                        ((q - i) + 1),
                        w2_.get_data(),
                        0,
                        i32::signum(ldx21),
                        tauq1[i],
                        x21.get_data_mut(),
                        co_,
                        ldx21,
                        w6_.get_data_mut(),
                        Trans::ConjugateTranspose,
                    )?;
                }
                vput_(
                    work,
                    (ilarf - 1),
                    i32::min(w6_n, i32::max(1, (q - i))),
                    &w6_,
                    &w6_o,
                );
            }
            {
                let ow2_ = ((((m - q) + i) - p) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                zlacgv(((q - i) + 1), &mut wview(x21.get_data_mut(), ow2_), ldx21);
            }
            i += st_;
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
