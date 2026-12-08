//! `orbdb` / `unbdb` (s, d, c, z) and their workspace queries.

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

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{cscal, dscal, sscal, zscal};
use crate::error::{LapackError, Result};
use crate::helpers::win::{rview, swin, vput_, vwin, wview};
use crate::lacgv::{clacgv, zlacgv};
use crate::larf1f::larf1f_s;
use crate::larfgp::{clarfgp, dlarfgp, slarfgp, zlarfgp};
use crate::options::{Side, Signs, Trans};
use crate::roundup_lwork::sroundup_lwork;

type Fa<T> = FortranArray<T>;

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

/// Fortran `INT(x)` of a real.
fn toi<R: RealScalar>(x: R) -> i32 {
    num_core::ToPrimitive::to_i32(&x).unwrap_or(0)
}

/// Real Single Precision implementation of `sorbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb_work_size(
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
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
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut tauq2_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let tauq2 = &mut tauq2_s;
    let mut work_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f32 = zero;
    let mut z2: f32 = zero;
    let mut z3: f32 = zero;
    let mut z4: f32 = zero;
    lwork = -1;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(((p - i) + 1), z1, &mut wview(x11.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        saxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        slarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        slarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    saxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        snrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        snrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((q + i) - 1) < m) {
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            slarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            slarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    sscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                if (i == ((m - p) - q)) {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                }
                if (i < ((m - p) - q)) {
                    {
                        let w2_ = swin(
                            x22,
                            ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                            ((((m - p) - q) - i) + 1),
                            ldx22,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (((q + i) + 1) - 1
                                    + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (((q + i) + 1) - 1
                                + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - p) - q) - i),
                                ((((m - p) - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx22),
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            z1,
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        saxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    slarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    saxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        snrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        snrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if ((m - q) > i) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            tauq2[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if (((m - p) - i) > 0) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    slarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    sscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                if (((m - p) - q) == i) {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Single Precision implementation of `sorbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn sorbdb(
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
    mut phi: &mut Fa<f32>,
    mut taup1: &mut Fa<f32>,
    mut taup2: &mut Fa<f32>,
    mut tauq1: &mut Fa<f32>,
    mut tauq2: &mut Fa<f32>,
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
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f32 = zero;
    let mut z2: f32 = zero;
    let mut z3: f32 = zero;
    let mut z4: f32 = zero;
    lwork = work.len() as i32;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(21);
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(((p - i) + 1), z1, &mut wview(x11.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        saxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        slarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        slarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    saxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        snrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        snrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((q + i) - 1) < m) {
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            slarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            slarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    sscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                if (i == ((m - p) - q)) {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                }
                if (i < ((m - p) - q)) {
                    {
                        let w2_ = swin(
                            x22,
                            ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                            ((((m - p) - q) - i) + 1),
                            ldx22,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (((q + i) + 1) - 1
                                    + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (((q + i) + 1) - 1
                                + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - p) - q) - i),
                                ((((m - p) - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx22),
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            z1,
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        sscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        saxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    snrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    snrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    slarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        slarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        sscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        saxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    saxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        snrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        snrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            slarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if ((m - q) > i) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        slarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            tauq2[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if (((m - p) - i) > 0) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    sscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    slarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    sscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                if (((m - p) - q) == i) {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        slarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Real Double Precision implementation of `dorbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb_work_size(
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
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
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut tauq2_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let tauq2 = &mut tauq2_s;
    let mut work_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f64 = zero;
    let mut z2: f64 = zero;
    let mut z3: f64 = zero;
    let mut z4: f64 = zero;
    lwork = -1;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(((p - i) + 1), z1, &mut wview(x11.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        daxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    daxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dnrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((q + i) - 1) < m) {
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            dlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            dlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    dscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                if (i == ((m - p) - q)) {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                }
                if (i < ((m - p) - q)) {
                    {
                        let w2_ = swin(
                            x22,
                            ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                            ((((m - p) - q) - i) + 1),
                            ldx22,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (((q + i) + 1) - 1
                                    + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (((q + i) + 1) - 1
                                + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - p) - q) - i),
                                ((((m - p) - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx22),
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            z1,
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        daxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    dlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    daxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dnrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if ((m - q) > i) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            tauq2[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if (((m - p) - i) > 0) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    dscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                if (((m - p) - q) == i) {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Real Double Precision implementation of `dorbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn dorbdb(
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
    mut phi: &mut Fa<f64>,
    mut taup1: &mut Fa<f64>,
    mut taup2: &mut Fa<f64>,
    mut tauq1: &mut Fa<f64>,
    mut tauq2: &mut Fa<f64>,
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
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f64 = zero;
    let mut z2: f64 = zero;
    let mut z3: f64 = zero;
    let mut z4: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = fr(lworkopt);
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(21);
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(((p - i) + 1), z1, &mut wview(x11.get_data_mut(), ow2_), 1);
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        daxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    daxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dnrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((q + i) - 1) < m) {
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            dlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            dlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    dscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                if (i == ((m - p) - q)) {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((q + i), (p + i))];
                        let w3_n = (1 + ((((((m - p) - q) - i) + 1) - 2) * i32::abs(ldx22))).max(1);
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            ldx22,
                            &mut t4_,
                        );
                        x22[((q + i), (p + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                }
                if (i < ((m - p) - q)) {
                    {
                        let w2_ = swin(
                            x22,
                            ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                            ((((m - p) - q) - i) + 1),
                            ldx22,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (((q + i) + 1) - 1
                                    + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (((q + i) + 1) - 1
                                + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - p) - q) - i),
                                ((((m - p) - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx22),
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            z1,
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            ((p - i) + 1),
                            (z1 * (phi[(i - 1)]).cos()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            ((p - i) + 1),
                            -(((z1 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            z2,
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dscal(
                            (((m - p) - i) + 1),
                            (z2 * (phi[(i - 1)]).cos()),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        daxpy(
                            (((m - p) - i) + 1),
                            -(((z2 * z3) * z4) * (phi[(i - 1)]).sin()),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    dlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            ((p - i) + 1),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                ((p - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx11),
                                taup1[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (q > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (q - i),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = swin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            (((m - p) - i) + 1),
                            ldx21,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (((m - q) - i) + 1),
                                (((m - p) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx21),
                                taup2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dscal(
                            (q - i),
                            -((z1 * z3) * (theta[i]).sin()),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        daxpy(
                            (q - i),
                            ((z2 * z3) * (theta[i]).cos()),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -((z1 * z4) * (theta[i]).sin()),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    daxpy(
                        (((m - q) - i) + 1),
                        ((z2 * z4) * (theta[i]).cos()),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dnrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    if ((q - i) == 1) {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[((i + 1), i)];
                            let mut t4_ = tauq1[i];
                            let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                            dlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                1,
                                &mut t4_,
                            );
                            x11[((i + 1), i)] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if ((m - q) > i) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq1[i],
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            tauq2[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::Transpose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if (((m - p) - i) > 0) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dscal(
                        (((m - q) - i) + 1),
                        -(z1 * z4),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    dlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    dscal(
                        ((((m - p) - q) - i) + 1),
                        (z2 * z4),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                if (((m - p) - q) == i) {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x22[((p + i), (q + i))];
                        let mut t4_ = tauq2[(p + i)];
                        let ow3_ =
                            (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                        dlarfgp(
                            ((((m - p) - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x22.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x22[((p + i), (q + i))] = t1_;
                        tauq2[(p + i)] = t4_;
                    }
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                tauq2[(p + i)],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::Transpose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Single Precision implementation of `cunbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb_work_size(
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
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
    let mut phi_s: Fa<f32> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut tauq2_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq2 = &mut tauq2_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f32 = zero;
    let mut z2: f32 = zero;
    let mut z3: f32 = zero;
    let mut z4: f32 = zero;
    lwork = -1;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        caxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup1[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    caxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        scnrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        scnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        clacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                    if (i == (q - 1)) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            clarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            clarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        clacgv(
                            (((m - q) - i) + 1),
                            &mut wview(x12.get_data_mut(), ow2_),
                            ldx12,
                        );
                    }
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            clarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            clarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        clacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        clarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        clarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    cscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    clacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let mut t1_ = x22[((q + i), (p + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                    clarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        ldx22,
                        &mut t4_,
                    );
                    x22[((q + i), (p + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                {
                    let w2_ = swin(
                        x22,
                        ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                        ((((m - p) - q) - i) + 1),
                        ldx22,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32
                            - (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                            .max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - p) - q) - i),
                            ((((m - p) - q) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx22),
                            tauq2[(p + i)],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    clacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        caxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    clacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    clacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    clarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32 - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    clacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    clacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    caxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        scnrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        scnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    {
                        let mut t1_ = x11[((i + 1), i)];
                        let mut t4_ = tauq1[i];
                        let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            (q - i),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[((i + 1), i)] = t1_;
                        tauq1[i] = t4_;
                    }
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            (tauq2[i]).conjugate(),
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if ((m - p) > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    cscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x22[((p + i), (q + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    clarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x22[((p + i), (q + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                if (((m - p) - q) != i) {
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[(p + i)]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Single Precision implementation of `cunbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn cunbdb(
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
    mut phi: &mut Fa<f32>,
    mut taup1: &mut Fa<Complex<f32>>,
    mut taup2: &mut Fa<Complex<f32>>,
    mut tauq1: &mut Fa<Complex<f32>>,
    mut tauq2: &mut Fa<Complex<f32>>,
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
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f32 = zero;
    let mut z2: f32 = zero;
    let mut z3: f32 = zero;
    let mut z4: f32 = zero;
    lwork = work.len() as i32;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = T::from_real(sroundup_lwork(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(21);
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        caxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup1[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    caxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        scnrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        scnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        clacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                    if (i == (q - 1)) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            clarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            clarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        clacgv(
                            (((m - q) - i) + 1),
                            &mut wview(x12.get_data_mut(), ow2_),
                            ldx12,
                        );
                    }
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            clarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            clarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        clacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        clarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        clarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    cscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    clacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let mut t1_ = x22[((q + i), (p + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                    clarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        ldx22,
                        &mut t4_,
                    );
                    x22[((q + i), (p + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                {
                    let w2_ = swin(
                        x22,
                        ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                        ((((m - p) - q) - i) + 1),
                        ldx22,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32
                            - (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                            .max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - p) - q) - i),
                            ((((m - p) - q) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx22),
                            tauq2[(p + i)],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    clacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        cscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        caxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    scnrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    scnrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    clacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    clacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    clarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        clarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32 - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    clacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    clacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        cscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        caxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    caxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        scnrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        scnrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    {
                        let mut t1_ = x11[((i + 1), i)];
                        let mut t4_ = tauq1[i];
                        let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        clarfgp(
                            (q - i),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[((i + 1), i)] = t1_;
                        tauq1[i] = t4_;
                    }
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            (tauq2[i]).conjugate(),
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if ((m - p) > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    cscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    clarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    cscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x22[((p + i), (q + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    clarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x22[((p + i), (q + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                if (((m - p) - q) != i) {
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[(p + i)]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}

/// Complex Double Precision implementation of `zunbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb_work_size(
    trans: Trans,
    signs: Signs,
    m: i32,
    p: i32,
    q: i32,
    ldx11: i32,
    ldx12: i32,
    ldx21: i32,
    ldx22: i32,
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
    let mut phi_s: Fa<f64> = FortranArray::new(&[zero; 1], &[1]);
    let phi = &mut phi_s;
    let mut taup1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let taup1 = &mut taup1_s;
    let mut taup2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let taup2 = &mut taup2_s;
    let mut tauq1_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq1 = &mut tauq1_s;
    let mut tauq2_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let tauq2 = &mut tauq2_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&[czero; 1], &[1]);
    let work = &mut work_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f64 = zero;
    let mut z2: f64 = zero;
    let mut z3: f64 = zero;
    let mut z4: f64 = zero;
    lwork = -1;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zaxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup1[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zaxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dznrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dznrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zlacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                    if (i == (q - 1)) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            zlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            zlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        zlacgv(
                            (((m - q) - i) + 1),
                            &mut wview(x12.get_data_mut(), ow2_),
                            ldx12,
                        );
                    }
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            zlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            zlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zlacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zlacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let mut t1_ = x22[((q + i), (p + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                    zlarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        ldx22,
                        &mut t4_,
                    );
                    x22[((q + i), (p + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                {
                    let w2_ = swin(
                        x22,
                        ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                        ((((m - p) - q) - i) + 1),
                        ldx22,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32
                            - (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                            .max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - p) - q) - i),
                            ((((m - p) - q) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx22),
                            tauq2[(p + i)],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zlacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zaxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    zlacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    zlacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    zlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32 - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    zlacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    zlacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zaxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dznrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dznrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    {
                        let mut t1_ = x11[((i + 1), i)];
                        let mut t4_ = tauq1[i];
                        let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            (q - i),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[((i + 1), i)] = t1_;
                        tauq1[i] = t4_;
                    }
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            (tauq2[i]).conjugate(),
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if ((m - p) > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    zscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x22[((p + i), (q + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    zlarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x22[((p + i), (q + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                if (((m - p) - q) != i) {
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[(p + i)]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(toi(work[1_i32].real_part()));
    }

    Ok(toi(work[1_i32].real_part()))
}

/// Complex Double Precision implementation of `zunbdb`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
#[allow(unused_variables, unused_assignments, unused_mut, unused_parens)]
pub fn zunbdb(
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
    mut phi: &mut Fa<f64>,
    mut taup1: &mut Fa<Complex<f64>>,
    mut taup2: &mut Fa<Complex<f64>>,
    mut tauq1: &mut Fa<Complex<f64>>,
    mut tauq2: &mut Fa<Complex<f64>>,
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
    let mut colmajor: bool = false;
    let mut lquery: bool = false;
    let mut i: i32 = 0;
    let mut lworkmin: i32 = 0;
    let mut lworkopt: i32 = 0;
    let mut z1: f64 = zero;
    let mut z2: f64 = zero;
    let mut z3: f64 = zero;
    let mut z4: f64 = zero;
    lwork = work.len() as i32;
    info = 0;
    colmajor = !(trans == Trans::Transpose);
    if !(signs == Signs::Other) {
        z1 = one;
        z2 = one;
        z3 = one;
        z4 = one;
    } else {
        z1 = one;
        z2 = -(one);
        z3 = one;
        z4 = -(one);
    }
    lquery = (lwork == -(1));
    if (m < 0) {
        info = -(3);
    } else if ((p < 0) || (p > m)) {
        info = -(4);
    } else if ((((q < 0) || (q > p)) || (q > (m - p))) || (q > (m - q))) {
        info = -(5);
    } else if (colmajor && (ldx11 < imax(1, p))) {
        info = -(7);
    } else if (!(colmajor) && (ldx11 < imax(1, q))) {
        info = -(7);
    } else if (colmajor && (ldx12 < imax(1, p))) {
        info = -(9);
    } else if (!(colmajor) && (ldx12 < imax(1, (m - q)))) {
        info = -(9);
    } else if (colmajor && (ldx21 < imax(1, (m - p)))) {
        info = -(11);
    } else if (!(colmajor) && (ldx21 < imax(1, q))) {
        info = -(11);
    } else if (colmajor && (ldx22 < imax(1, (m - p)))) {
        info = -(13);
    } else if (!(colmajor) && (ldx22 < imax(1, (m - q)))) {
        info = -(13);
    }
    if (info == 0) {
        lworkopt = (m - q);
        lworkmin = (m - q);
        work[1_i32] = T::from_real(fr(lworkopt));
        if ((lwork < lworkmin) && !(lquery)) {
            info = -(21);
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
    if colmajor {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i - 1) - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zaxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            1,
                            &mut wview(x21.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), 1)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), 1)
                });
                if (p > i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                } else if (p == i) {
                    {
                        let mut t1_ = x11[(i, i)];
                        let mut t4_ = taup1[i];
                        let ow3_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            ((p - i) + 1),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[(i, i)] = t1_;
                        taup1[i] = t4_;
                    }
                }
                if ((m - p) > i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else if ((m - p) == i) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                if (q > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let w2_ = vwin(
                            x11,
                            (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32 - (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((p - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((p - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((p - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup1[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                    {
                        let w2_ = vwin(
                            x21,
                            (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                            i32::min(
                                x21.len() as i32 - (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - p) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - p) - i) + 1), (((m - q) - i) + 1))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                        let w6_o = w6_.clone();
                        {
                            let co_ =
                                (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - p) - i) + 1),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                1,
                                (taup2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            ldx21,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zaxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        ldx22,
                        &mut wview(x12.get_data_mut(), ow4_),
                        ldx12,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        dznrm2((q - i), &rview(x11.get_data(), ow2_), ldx11)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dznrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), ldx12)
                    });
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zlacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                    if (i == (q - 1)) {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                            zlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x11[(i, (i + 1))];
                            let mut t4_ = tauq1[i];
                            let ow3_ = (i - 1 + ((i + 2) - 1) * (x11.get_shape()[0] as i32));

                            zlarfgp(
                                (q - i),
                                &mut t1_,
                                &mut wview(x11.get_data_mut(), ow3_),
                                ldx11,
                                &mut t4_,
                            );
                            x11[(i, (i + 1))] = t1_;
                            tauq1[i] = t4_;
                        }
                    }
                }
                if (((m - q) + 1) > i) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        zlacgv(
                            (((m - q) - i) + 1),
                            &mut wview(x12.get_data_mut(), ow2_),
                            ldx12,
                        );
                    }
                    if ((m - q) == i) {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                            zlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    } else {
                        {
                            let mut t1_ = x12[(i, i)];
                            let mut t4_ = tauq2[i];
                            let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                            zlarfgp(
                                (((m - q) - i) + 1),
                                &mut t1_,
                                &mut wview(x12.get_data_mut(), ow3_),
                                ldx12,
                                &mut t4_,
                            );
                            x12[(i, i)] = t1_;
                            tauq2[i] = t4_;
                        }
                    }
                }
                if (i < q) {
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (q - i),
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
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = swin(
                            x11,
                            (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)),
                            (q - i),
                            ldx11,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (q - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (q - i),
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
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if ((m - p) > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                if (i < q) {
                    {
                        let ow2_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                        zlacgv((q - i), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                if (i >= (m - q)) {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x12[(i, i)];
                        let mut t4_ = tauq2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - q) - i) + 1),
                            &mut t1_,
                            &mut wview(x12.get_data_mut(), ow3_),
                            ldx12,
                            &mut t4_,
                        );
                        x12[(i, i)] = t1_;
                        tauq2[i] = t4_;
                    }
                }
                if (p > i) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((p - i), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                (p - i),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = swin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            (((m - q) - i) + 1),
                            ldx12,
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((m - p) - q), (((m - q) - i) + 1))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((q + 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Right,
                                ((m - p) - q),
                                (((m - q) - i) + 1),
                                w2_.get_data(),
                                0,
                                i32::signum(ldx12),
                                tauq2[i],
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlacgv(
                        (((m - q) - i) + 1),
                        &mut wview(x12.get_data_mut(), ow2_),
                        ldx12,
                    );
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zlacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                {
                    let mut t1_ = x22[((q + i), (p + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = ((q + i) - 1 + (((p + i) + 1) - 1) * (x22.get_shape()[0] as i32));

                    zlarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        ldx22,
                        &mut t4_,
                    );
                    x22[((q + i), (p + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                {
                    let w2_ = swin(
                        x22,
                        ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)),
                        ((((m - p) - q) - i) + 1),
                        ldx22,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32
                            - (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - p) - q) - i), ((((m - p) - q) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (((q + i) + 1) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32))
                            .max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - p) - q) - i),
                            ((((m - p) - q) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx22),
                            tauq2[(p + i)],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = ((q + i) - 1 + ((p + i) - 1) * (x22.get_shape()[0] as i32));

                    zlacgv(
                        ((((m - p) - q) - i) + 1),
                        &mut wview(x22.get_data_mut(), ow2_),
                        ldx22,
                    );
                }
                i += st_;
            }
        }
    } else {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, q, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new(z1, zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            ((p - i) + 1),
                            T::new((z1 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            ldx11,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            ((p - i) + 1),
                            T::new(-(((z1 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x12.get_data(), ow2_),
                            ldx12,
                            &mut wview(x11.get_data_mut(), ow4_),
                            ldx11,
                        );
                    }
                }
                if (i == 1) {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new(z2, zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                } else {
                    {
                        let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zscal(
                            (((m - p) - i) + 1),
                            T::new((z2 * (phi[(i - 1)]).cos()), zero),
                            &mut wview(x21.get_data_mut(), ow2_),
                            ldx21,
                        );
                    }
                    {
                        let ow2_ = ((i - 1) - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                        let ow4_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zaxpy(
                            (((m - p) - i) + 1),
                            T::new(-(((z2 * z3) * z4) * (phi[(i - 1)]).sin()), zero),
                            &rview(x22.get_data(), ow2_),
                            ldx22,
                            &mut wview(x21.get_data_mut(), ow4_),
                            ldx21,
                        );
                    }
                }
                theta[i] = ({
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    dznrm2((((m - p) - i) + 1), &rview(x21.get_data(), ow2_), ldx21)
                })
                .atan2({
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    dznrm2(((p - i) + 1), &rview(x11.get_data(), ow2_), ldx11)
                });
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    zlacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    zlacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                {
                    let mut t1_ = x11[(i, i)];
                    let mut t4_ = taup1[i];
                    let ow3_ = (i - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32));

                    zlarfgp(
                        ((p - i) + 1),
                        &mut t1_,
                        &mut wview(x11.get_data_mut(), ow3_),
                        ldx11,
                        &mut t4_,
                    );
                    x11[(i, i)] = t1_;
                    taup1[i] = t4_;
                }
                if (i == (m - p)) {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                } else {
                    {
                        let mut t1_ = x21[(i, i)];
                        let mut t4_ = taup2[i];
                        let ow3_ = (i - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32));

                        zlarfgp(
                            (((m - p) - i) + 1),
                            &mut t1_,
                            &mut wview(x21.get_data_mut(), ow3_),
                            ldx21,
                            &mut t4_,
                        );
                        x21[(i, i)] = t1_;
                        taup2[i] = t4_;
                    }
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx11).max(1),
                        (((x11.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx11).max(1)
                            - 1)
                            / (ldx11).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x11.get_data_mut(),
                            co_,
                            ldx11,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x11,
                        (i - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                        ((p - i) + 1),
                        ldx11,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), ((p - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            ((p - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx11),
                            taup1[i],
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx21).max(1),
                        (((x21.len() as i32
                            - ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx21).max(1)
                            - 1)
                            / (ldx21).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((q - i), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (q - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (q - i),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x21.get_data_mut(),
                            co_,
                            ldx21,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (q - i))), &w6_, &w6_o);
                }
                {
                    let w2_ = swin(
                        x21,
                        (i - 1 + (i - 1) * (x21.get_shape()[0] as i32)),
                        (((m - p) - i) + 1),
                        ldx21,
                    );
                    let (w4_ld, w4_c) = (
                        (ldx22).max(1),
                        (((x22.len() as i32 - (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx22).max(1)
                            - 1)
                            / (ldx22).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (((m - p) - i) + 1))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))));
                    let w6_o = w6_.clone();
                    {
                        let co_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Right,
                            (((m - q) - i) + 1),
                            (((m - p) - i) + 1),
                            w2_.get_data(),
                            0,
                            i32::signum(ldx21),
                            taup2[i],
                            x22.get_data_mut(),
                            co_,
                            ldx22,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(
                        work,
                        0,
                        i32::min(w6_n, i32::max(1, (((m - q) - i) + 1))),
                        &w6_,
                        &w6_o,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                    zlacgv(((p - i) + 1), &mut wview(x11.get_data_mut(), ow2_), ldx11);
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x21.get_shape()[0] as i32));

                    zlacgv(
                        (((m - p) - i) + 1),
                        &mut wview(x21.get_data_mut(), ow2_),
                        ldx21,
                    );
                }
                if (i < q) {
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zscal(
                            (q - i),
                            T::new(-((z1 * z3) * (theta[i]).sin()), zero),
                            &mut wview(x11.get_data_mut(), ow2_),
                            1,
                        );
                    }
                    {
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x21.get_shape()[0] as i32));
                        let ow4_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zaxpy(
                            (q - i),
                            T::new(((z2 * z3) * (theta[i]).cos()), zero),
                            &rview(x21.get_data(), ow2_),
                            1,
                            &mut wview(x11.get_data_mut(), ow4_),
                            1,
                        );
                    }
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-((z1 * z4) * (theta[i]).sin()), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let ow2_ = (i - 1 + (i - 1) * (x22.get_shape()[0] as i32));
                    let ow4_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zaxpy(
                        (((m - q) - i) + 1),
                        T::new(((z2 * z4) * (theta[i]).cos()), zero),
                        &rview(x22.get_data(), ow2_),
                        1,
                        &mut wview(x12.get_data_mut(), ow4_),
                        1,
                    );
                }
                if (i < q) {
                    phi[i] = ({
                        let ow2_ = ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        dznrm2((q - i), &rview(x11.get_data(), ow2_), 1)
                    })
                    .atan2({
                        let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                        dznrm2((((m - q) - i) + 1), &rview(x12.get_data(), ow2_), 1)
                    });
                }
                if (i < q) {
                    {
                        let mut t1_ = x11[((i + 1), i)];
                        let mut t4_ = tauq1[i];
                        let ow3_ = ((i + 2) - 1 + (i - 1) * (x11.get_shape()[0] as i32));

                        zlarfgp(
                            (q - i),
                            &mut t1_,
                            &mut wview(x11.get_data_mut(), ow3_),
                            1,
                            &mut t4_,
                        );
                        x11[((i + 1), i)] = t1_;
                        tauq1[i] = t4_;
                    }
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (i < q) {
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx11).max(1),
                            (((x11.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx11).max(1)
                                - 1)
                                / (ldx11).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x11.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x11.get_data_mut(),
                                co_,
                                ldx11,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                    {
                        let w2_ = vwin(
                            x11,
                            ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                            i32::min(
                                x11.len() as i32
                                    - ((i + 1) - 1 + (i - 1) * (x11.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((q - i) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx21).max(1),
                            (((x21.len() as i32
                                - ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx21).max(1)
                                - 1)
                                / (ldx21).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((q - i), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((i + 1) - 1 + ((i + 1) - 1) * (x21.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                (q - i),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq1[i]).conjugate(),
                                x21.get_data_mut(),
                                co_,
                                ldx21,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                {
                    let w2_ = vwin(
                        x12,
                        (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                        i32::min(
                            x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                        ),
                    );
                    let (w4_ld, w4_c) = (
                        (ldx12).max(1),
                        (((x12.len() as i32
                            - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                            .max(1)
                            + (ldx12).max(1)
                            - 1)
                            / (ldx12).max(1))
                        .max(1),
                    );

                    let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                    let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                    let w6_o = w6_.clone();
                    {
                        let co_ =
                            (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0) as usize;
                        larf1f_s(
                            Side::Left,
                            (((m - q) - i) + 1),
                            (p - i),
                            w2_.get_data(),
                            0,
                            1,
                            (tauq2[i]).conjugate(),
                            x12.get_data_mut(),
                            co_,
                            ldx12,
                            w6_.get_data_mut(),
                            Trans::ConjugateTranspose,
                        )?;
                    }
                    vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                }
                if ((m - p) > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = ((q + 1), p, 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = (i - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zscal(
                        (((m - q) - i) + 1),
                        T::new(-(z1 * z4), zero),
                        &mut wview(x12.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x12[(i, i)];
                    let mut t4_ = tauq2[i];
                    let ow3_ = ((i + 1) - 1 + (i - 1) * (x12.get_shape()[0] as i32));

                    zlarfgp(
                        (((m - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x12.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x12[(i, i)] = t1_;
                    tauq2[i] = t4_;
                }
                if (p > i) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx12).max(1),
                            (((x12.len() as i32
                                - (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx12).max(1)
                                - 1)
                                / (ldx12).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), (p - i))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, (p - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((i + 1) - 1) * (x12.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                (p - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x12.get_data_mut(),
                                co_,
                                ldx12,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(work, 0, i32::min(w6_n, i32::max(1, (p - i))), &w6_, &w6_o);
                    }
                }
                if (((m - p) - q) >= 1) {
                    {
                        let w2_ = vwin(
                            x12,
                            (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                            i32::min(
                                x12.len() as i32 - (i - 1 + (i - 1) * (x12.get_shape()[0] as i32)),
                                i32::max(1, 1 + ((((m - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax((((m - q) - i) + 1), ((m - p) - q))).max(1);
                        let mut w6_ = vwin(work, 0, i32::min(w6_n, i32::max(1, ((m - p) - q))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = (i - 1 + ((q + 1) - 1) * (x22.get_shape()[0] as i32)).max(0)
                                as usize;
                            larf1f_s(
                                Side::Left,
                                (((m - q) - i) + 1),
                                ((m - p) - q),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[i]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, ((m - p) - q))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, ((m - p) - q), 1);
            i = lo_;
            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                {
                    let ow2_ = ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    zscal(
                        ((((m - p) - q) - i) + 1),
                        T::new((z2 * z4), zero),
                        &mut wview(x22.get_data_mut(), ow2_),
                        1,
                    );
                }
                {
                    let mut t1_ = x22[((p + i), (q + i))];
                    let mut t4_ = tauq2[(p + i)];
                    let ow3_ = (((p + i) + 1) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32));

                    zlarfgp(
                        ((((m - p) - q) - i) + 1),
                        &mut t1_,
                        &mut wview(x22.get_data_mut(), ow3_),
                        1,
                        &mut t4_,
                    );
                    x22[((p + i), (q + i))] = t1_;
                    tauq2[(p + i)] = t4_;
                }
                if (((m - p) - q) != i) {
                    {
                        let w2_ = vwin(
                            x22,
                            ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                            i32::min(
                                x22.len() as i32
                                    - ((p + i) - 1 + ((q + i) - 1) * (x22.get_shape()[0] as i32)),
                                i32::max(1, 1 + (((((m - p) - q) - i) + 1) - 1) * i32::abs(1)),
                            ),
                        );
                        let (w4_ld, w4_c) = (
                            (ldx22).max(1),
                            (((x22.len() as i32
                                - ((p + i) - 1
                                    + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32)))
                                .max(1)
                                + (ldx22).max(1)
                                - 1)
                                / (ldx22).max(1))
                            .max(1),
                        );

                        let w6_n = (imax(((((m - p) - q) - i) + 1), (((m - p) - q) - i))).max(1);
                        let mut w6_ =
                            vwin(work, 0, i32::min(w6_n, i32::max(1, (((m - p) - q) - i))));
                        let w6_o = w6_.clone();
                        {
                            let co_ = ((p + i) - 1
                                + (((q + i) + 1) - 1) * (x22.get_shape()[0] as i32))
                                .max(0) as usize;
                            larf1f_s(
                                Side::Left,
                                ((((m - p) - q) - i) + 1),
                                (((m - p) - q) - i),
                                w2_.get_data(),
                                0,
                                1,
                                (tauq2[(p + i)]).conjugate(),
                                x22.get_data_mut(),
                                co_,
                                ldx22,
                                w6_.get_data_mut(),
                                Trans::ConjugateTranspose,
                            )?;
                        }
                        vput_(
                            work,
                            0,
                            i32::min(w6_n, i32::max(1, (((m - p) - q) - i))),
                            &w6_,
                            &w6_o,
                        );
                    }
                }
                i += st_;
            }
        }
    }
    {
        return Ok(());
    }

    Ok(())
}
