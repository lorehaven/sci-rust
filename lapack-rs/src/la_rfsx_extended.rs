//! Extra-precise iterative refinement: `la_gerfsx_extended`, `la_gbrfsx_extended`, `la_porfsx_extended`, `la_syrfsx_extended`, `la_herfsx_extended`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Improves the computed solution `Y` of `A*Y = B` (general, general band, symmetric/Hermitian positive definite, symmetric indefinite or Hermitian indefinite) by iterative refinement whose residuals are accumulated in extra precision (see [`crate::xblas`]), and bounds the error: a normwise and a componentwise bound per right-hand side in `err_bnds_norm`/`err_bnds_comp`, and the componentwise backward error in `berr_out`.
//!
//! # Arguments
//! These are the workhorses behind the `*rfsx` drivers. `prec_type` and `trans_type` (or `uplo`) carry the BLAST constants the drivers obtain from `ilaprec`, `ilatrans` and `ilauplo` (`214` extra precision; `111`/`112`/`113` for no-transpose/transpose/conjugate-transpose; `121`/`122` for upper/lower). `res`, `ayb`, `dy` and `y_tail` are workspaces of length `n`.
//!
//! # Errors
//! Never fails on valid dimensions; the `Result` carries the crate-wide argument checks of the callees.
//!
//! # Returns
//! `Ok(info)`: `0` on success.

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::eq_op,
    clippy::float_cmp,
    clippy::identity_op,
    clippy::if_not_else
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::blas::axpy::{caxpy, daxpy, saxpy, zaxpy};
use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::gbmv::{cgbmv, dgbmv, sgbmv, zgbmv};
use crate::blas::gemv::{cgemv, dgemv, sgemv, zgemv};
use crate::blas::symv::{chemv, csymv, dsymv, ssymv, zhemv, zsymv};
use crate::error::{LapackError, Result};
use crate::gbtrs::{cgbtrs, dgbtrs, sgbtrs, zgbtrs};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::helpers::win::{mput_, mwin, rview, vput_, vwin, wview};
use crate::ilauplo::ilauplo;
use crate::la_amv::{
    cla_gbamv, cla_geamv, cla_heamv, cla_syamv, dla_gbamv, dla_geamv, dla_syamv, sla_gbamv,
    sla_geamv, sla_syamv, zla_gbamv, zla_geamv, zla_heamv, zla_syamv,
};
use crate::la_lin_berr::{cla_lin_berr, dla_lin_berr, sla_lin_berr, zla_lin_berr};
use crate::la_wwaddw::{cla_wwaddw, dla_wwaddw, sla_wwaddw, zla_wwaddw};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::options::{Trans, Uplo};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};
use crate::sytrs::{chetrs, csytrs, dsytrs, ssytrs, zhetrs, zsytrs};
use crate::xblas::{blas_trans_, blas_uplo_};
type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

/// Real Single Precision implementation of `sla_gerfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sla_gerfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<f32>,
    _ldb: i32,
    y: &mut Fa<f32>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    errs_n: &mut Fa<f32>,
    errs_c: &mut Fa<f32>,
    res: &mut Fa<f32>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<f32>,
    y_tail: &mut Fa<f32>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                sgemv(
                                    trans,
                                    n,
                                    n,
                                    -(one),
                                    a,
                                    lda,
                                    &rview(y.get_data(), ow2_),
                                    1,
                                    one,
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gemv_x::<f32>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gemv2_x::<f32>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            scopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            sgetrs(trans, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                saxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                sla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                errs_n[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                errs_c[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                sgemv(
                    trans,
                    n,
                    n,
                    -(one),
                    a,
                    lda,
                    &rview(y.get_data(), ow2_),
                    1,
                    one,
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                sla_geamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                sla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Double Precision implementation of `dla_gerfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dla_gerfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<f64>,
    _ldb: i32,
    y: &mut Fa<f64>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    errs_n: &mut Fa<f64>,
    errs_c: &mut Fa<f64>,
    res: &mut Fa<f64>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<f64>,
    y_tail: &mut Fa<f64>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                dgemv(
                                    trans,
                                    n,
                                    n,
                                    -(one),
                                    a,
                                    lda,
                                    &rview(y.get_data(), ow2_),
                                    1,
                                    one,
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gemv_x::<f64>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gemv2_x::<f64>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            dcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            dgetrs(trans, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                daxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                dla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                errs_n[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                errs_c[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                dgemv(
                    trans,
                    n,
                    n,
                    -(one),
                    a,
                    lda,
                    &rview(y.get_data(), ow2_),
                    1,
                    one,
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                dla_geamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                dla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Single Precision implementation of `cla_gerfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cla_gerfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    _ldb: i32,
    y: &mut Fa<Complex<f32>>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    errs_n: &mut Fa<f32>,
    errs_c: &mut Fa<f32>,
    res: &mut Fa<Complex<f32>>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<Complex<f32>>,
    y_tail: &mut Fa<Complex<f32>>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                cgemv(
                                    trans,
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &rview(y.get_data(), ow2_),
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gemv_x::<Complex<f32>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gemv2_x::<Complex<f32>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            ccopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            cgetrs(trans, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                caxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                cla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                errs_n[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                errs_c[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                cgemv(
                    trans,
                    n,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &rview(y.get_data(), ow2_),
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                cla_geamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                cla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Double Precision implementation of `zla_gerfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zla_gerfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    _ldb: i32,
    y: &mut Fa<Complex<f64>>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    errs_n: &mut Fa<f64>,
    errs_c: &mut Fa<f64>,
    res: &mut Fa<Complex<f64>>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<Complex<f64>>,
    y_tail: &mut Fa<Complex<f64>>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zgemv(
                                    trans,
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &rview(y.get_data(), ow2_),
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gemv_x::<Complex<f64>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gemv2_x::<Complex<f64>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            zcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            zgetrs(trans, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zaxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                zla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                errs_n[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                errs_c[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                zgemv(
                    trans,
                    n,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &rview(y.get_data(), ow2_),
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                zla_geamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                zla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Single Precision implementation of `sla_gbrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sla_gbrfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<f32>,
    ldab: i32,
    afb: &Fa<f32>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<f32>,
    _ldb: i32,
    y: &mut Fa<f32>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<f32>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<f32>,
    y_tail: &mut Fa<f32>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;

    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let m: i32 = (kl + ku) + 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                );
                                sgbmv(trans, m, n, kl, ku, -(one), ab, ldab, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gbmv_x::<f32>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    -(one),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gbmv2_x::<f32>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    -(one),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            scopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            sgbtrs(trans, n, kl, ku, 1, afb, ldafb, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                saxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                sla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                );
                sgbmv(trans, n, n, kl, ku, -(one), ab, ldab, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (ldab).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    ab,
                    oa_,
                    ldw_,
                    ((ab.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                sla_gbamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    kl,
                    ku,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                sla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Double Precision implementation of `dla_gbrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dla_gbrfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<f64>,
    ldab: i32,
    afb: &Fa<f64>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<f64>,
    _ldb: i32,
    y: &mut Fa<f64>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<f64>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<f64>,
    y_tail: &mut Fa<f64>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;

    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let m: i32 = (kl + ku) + 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                );
                                dgbmv(trans, m, n, kl, ku, -(one), ab, ldab, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gbmv_x::<f64>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    -(one),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gbmv2_x::<f64>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    -(one),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            dcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            dgbtrs(trans, n, kl, ku, 1, afb, ldafb, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                daxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                dla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                );
                dgbmv(trans, n, n, kl, ku, -(one), ab, ldab, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (ldab).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    ab,
                    oa_,
                    ldw_,
                    ((ab.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                dla_gbamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    kl,
                    ku,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                dla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Single Precision implementation of `cla_gbrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cla_gbrfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<Complex<f32>>,
    ldab: i32,
    afb: &Fa<Complex<f32>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    _ldb: i32,
    y: &mut Fa<Complex<f32>>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<Complex<f32>>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<Complex<f32>>,
    y_tail: &mut Fa<Complex<f32>>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;

    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let m: i32 = (kl + ku) + 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                );
                                cgbmv(
                                    trans,
                                    m,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    ab,
                                    ldab,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gbmv_x::<Complex<f32>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gbmv2_x::<Complex<f32>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            ccopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            cgbtrs(trans, n, kl, ku, 1, afb, ldafb, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                caxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                cla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                );
                cgbmv(
                    trans,
                    n,
                    n,
                    kl,
                    ku,
                    T::new(-(one), zero),
                    ab,
                    ldab,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (ldab).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    ab,
                    oa_,
                    ldw_,
                    ((ab.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                cla_gbamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    kl,
                    ku,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                cla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Double Precision implementation of `zla_gbrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zla_gbrfsx_extended(
    _prec_type: i32,
    trans_type: i32,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<Complex<f64>>,
    ldab: i32,
    afb: &Fa<Complex<f64>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    _ldb: i32,
    y: &mut Fa<Complex<f64>>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<Complex<f64>>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<Complex<f64>>,
    y_tail: &mut Fa<Complex<f64>>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;

    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let trans: Trans = blas_trans_(trans_type);
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let m: i32 = (kl + ku) + 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                );
                                zgbmv(
                                    trans,
                                    m,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    ab,
                                    ldab,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::gbmv_x::<Complex<f64>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::gbmv2_x::<Complex<f64>>(
                                    blas_trans_(trans_type),
                                    n,
                                    n,
                                    kl,
                                    ku,
                                    T::new(-(one), zero),
                                    &ab.get_data()[0_usize..],
                                    ldab,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            zcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            zgbtrs(trans, n, kl, ku, 1, afb, ldafb, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if (!(ignore_cwise) && ((ymin * rcond) < (incr_thresh * normy)))
                            && (y_prec_state < 2)
                        {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if x_state != 1 {
                            if ignore_cwise {
                                break 'l666;
                            }
                            if (z_state == 3) || (z_state == 2) {
                                break 'l666;
                            }
                            if (z_state == 0) && (cnt > 1) {
                                break 'l666;
                            }
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zaxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                zla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                );
                zgbmv(
                    trans,
                    n,
                    n,
                    kl,
                    ku,
                    T::new(-(one), zero),
                    ab,
                    ldab,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (ldab).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    ab,
                    oa_,
                    ldw_,
                    ((ab.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                zla_gbamv(
                    blas_trans_(trans_type),
                    n,
                    n,
                    kl,
                    ku,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                zla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Single Precision implementation of `sla_porfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sla_porfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<f32>,
    _ldb: i32,
    y: &mut Fa<f32>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<f32>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<f32>,
    y_tail: &mut Fa<f32>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    let mut y_prec_state: i32;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                ssymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<f32>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<f32>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            scopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            spotrs(uplo, n, 1, af, ldaf, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                saxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                sla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                ssymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                sla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                sla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Double Precision implementation of `dla_porfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dla_porfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<f64>,
    _ldb: i32,
    y: &mut Fa<f64>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<f64>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<f64>,
    y_tail: &mut Fa<f64>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    let mut y_prec_state: i32;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                dsymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<f64>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<f64>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            dcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            dpotrs(uplo, n, 1, af, ldaf, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                daxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                dla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                dsymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                dla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                dla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Single Precision implementation of `cla_porfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cla_porfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    _ldb: i32,
    y: &mut Fa<Complex<f32>>,
    _ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<Complex<f32>>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<Complex<f32>>,
    y_tail: &mut Fa<Complex<f32>>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                chemv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::hemv_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::hemv2_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            ccopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            cpotrs(uplo, n, 1, af, ldaf, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                caxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                cla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                chemv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                cla_heamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                cla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Double Precision implementation of `zla_porfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zla_porfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    _ldb: i32,
    y: &mut Fa<Complex<f64>>,
    _ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<Complex<f64>>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<Complex<f64>>,
    y_tail: &mut Fa<Complex<f64>>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;
    if info != 0 {
        {
            return Ok(info);
        }
    }
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                zhemv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::hemv_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::hemv2_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            zcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            zpotrs(uplo, n, 1, af, ldaf, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zaxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                zla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                zhemv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                zla_heamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                zla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Single Precision implementation of `sla_syrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn sla_syrfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<f32>,
    ldb: i32,
    y: &mut Fa<f32>,
    ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<f32>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<f32>,
    y_tail: &mut Fa<f32>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;

    let mut y_prec_state: i32;
    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                ssymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<f32>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<f32>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            scopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            ssytrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                saxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                sla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                scopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                ssymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                sla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                sla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Real Double Precision implementation of `dla_syrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dla_syrfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<f64>,
    ldb: i32,
    y: &mut Fa<f64>,
    ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<f64>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<f64>,
    y_tail: &mut Fa<f64>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;

    let mut y_prec_state: i32;
    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = zero;
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                dsymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<f64>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<f64>(
                                    blas_uplo_(uplo2),
                                    n,
                                    -(one),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    one,
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            dcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            dsytrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs();
                                dyk = (dy[i]).abs();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = zero;
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                daxpy(n, one, dy, 1, &mut wview(y.get_data_mut(), ow2_), 1);
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                dla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                dcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                dsymv(uplo, n, -(one), a, lda, &w2_, 1, one, res, 1)?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                dla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                dla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Single Precision implementation of `cla_syrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cla_syrfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    y: &mut Fa<Complex<f32>>,
    ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<Complex<f32>>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<Complex<f32>>,
    y_tail: &mut Fa<Complex<f32>>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;

    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                csymv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            ccopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            csytrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                caxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                cla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                csymv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                cla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                cla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Double Precision implementation of `zla_syrfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zla_syrfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    y: &mut Fa<Complex<f64>>,
    ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<Complex<f64>>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<Complex<f64>>,
    y_tail: &mut Fa<Complex<f64>>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;

    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                zsymv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::symv_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::symv2_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            zcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            zsytrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zaxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                zla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                zsymv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                zla_syamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                zla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Single Precision implementation of `cla_herfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn cla_herfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    y: &mut Fa<Complex<f32>>,
    ldy: i32,
    berr_out: &mut Fa<f32>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f32>,
    err_bnds_comp: &mut Fa<f32>,
    res: &mut Fa<Complex<f32>>,
    ayb: &mut Fa<f32>,
    dy: &mut Fa<Complex<f32>>,
    y_tail: &mut Fa<Complex<f32>>,
    rcond: f32,
    ithresh: i32,
    rthresh: f32,
    dz_ub: f32,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f32;
    let mut dyk: f32;
    let mut ymin: f32;
    let mut normy: f32;
    let mut normx: f32;
    let mut normdx: f32;
    let mut dxrat: f32;
    let mut dzrat: f32;
    let mut prevnormdx: f32;
    let mut prev_dz_z: f32;
    let mut dxratmax: f32;
    let mut dzratmax: f32;
    let mut dx_x: f32;
    let mut dz_z: f32;
    let mut final_dx_x: f32;
    let mut final_dz_z: f32;

    let mut hugeval: f32;

    let mut incr_prec: bool;

    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f32 = slamch(MachineParam::Eps);
    hugeval = slamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f32 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                chemv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::hemv_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::hemv2_x::<Complex<f32>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            ccopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            chetrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                caxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                cla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                ccopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                chemv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                cla_heamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                cla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}

/// Complex Double Precision implementation of `zla_herfsx_extended`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zla_herfsx_extended(
    _prec_type: i32,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    colequ: bool,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    y: &mut Fa<Complex<f64>>,
    ldy: i32,
    berr_out: &mut Fa<f64>,
    n_norms: i32,
    err_bnds_norm: &mut Fa<f64>,
    err_bnds_comp: &mut Fa<f64>,
    res: &mut Fa<Complex<f64>>,
    ayb: &mut Fa<f64>,
    dy: &mut Fa<Complex<f64>>,
    y_tail: &mut Fa<Complex<f64>>,
    rcond: f64,
    ithresh: i32,
    rthresh: f64,
    dz_ub: f64,
    ignore_cwise: bool,
) -> Result<i32> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32;

    let mut cnt: i32;
    let mut i: i32;
    let mut j: i32;
    let mut x_state: i32;
    let mut z_state: i32;
    let mut y_prec_state: i32;
    let mut yk: f64;
    let mut dyk: f64;
    let mut ymin: f64;
    let mut normy: f64;
    let mut normx: f64;
    let mut normdx: f64;
    let mut dxrat: f64;
    let mut dzrat: f64;
    let mut prevnormdx: f64;
    let mut prev_dz_z: f64;
    let mut dxratmax: f64;
    let mut dzratmax: f64;
    let mut dx_x: f64;
    let mut dz_z: f64;
    let mut final_dx_x: f64;
    let mut final_dz_z: f64;

    let mut hugeval: f64;

    let mut incr_prec: bool;

    info = 0;
    let upper: bool = uplo == Uplo::Upper;
    if !(upper) && !(uplo == Uplo::Lower) {
        info = -(2);
    } else if n < 0 {
        info = -(3);
    } else if nrhs < 0 {
        info = -(4);
    } else if lda < imax(1, n) {
        info = -(6);
    } else if ldaf < imax(1, n) {
        info = -(8);
    } else if ldb < imax(1, n) {
        info = -(13);
    } else if ldy < imax(1, n) {
        info = -(15);
    }
    if info != 0 {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
    }
    let eps: f64 = dlamch(MachineParam::Eps);
    hugeval = dlamch(MachineParam::OverflowThreshold);
    hugeval = hugeval * hugeval;
    let incr_thresh: f64 = fr(n) * eps;
    let uplo2: i32 = if uplo == Uplo::Lower {
        ilauplo('L')
    } else {
        ilauplo('U')
    };
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            y_prec_state = 1;
            if y_prec_state == 2 {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        y_tail[i] = T::from_real(zero);
                        i += st_;
                    }
                }
            }
            dxratmax = zero;
            dzratmax = zero;
            final_dx_x = hugeval;
            final_dz_z = hugeval;
            prevnormdx = hugeval;
            prev_dz_z = hugeval;
            dz_z = hugeval;
            dx_x = hugeval;
            x_state = 1;
            z_state = 0;
            incr_prec = false;
            'l666: {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ithresh, 1);
                    cnt = lo_;
                    while (st_ > 0 && cnt <= hi_) || (st_ < 0 && cnt >= hi_) {
                        {
                            let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                            zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
                        }
                        if y_prec_state == 0 {
                            {
                                let w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(
                                        y.len() as i32
                                            - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                                    ),
                                );
                                zhemv(
                                    uplo,
                                    n,
                                    T::new(-(one), zero),
                                    a,
                                    lda,
                                    &w2_,
                                    1,
                                    T::new(one, zero),
                                    res,
                                    1,
                                )?;
                            }
                        } else if y_prec_state == 1 {
                            {
                                crate::xblas::hemv_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        } else {
                            {
                                crate::xblas::hemv2_x::<Complex<f64>>(
                                    blas_uplo_(uplo2),
                                    n,
                                    T::new(-(one), zero),
                                    &a.get_data()[0_usize..],
                                    lda,
                                    &y.get_data()
                                        [(1 - 1 + (j - 1) * (y.get_shape()[0] as i32)) as usize..],
                                    &y_tail.get_data()[0_usize..],
                                    1,
                                    T::new(one, zero),
                                    &mut res.get_data_mut()[0_usize..],
                                    1,
                                )?;
                            }
                        }
                        {
                            zcopy(n, res, 1, dy, 1);
                        }
                        {
                            let (w2_ld, w2_c) = (
                                (n).max(1),
                                (((dy.len() as i32 - 0).max(1) + (n).max(1) - 1) / (n).max(1))
                                    .max(1),
                            );
                            let mut w2_ = mwin(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)));
                            let w2_o = w2_.clone();
                            zhetrs(uplo, n, 1, af, ldaf, ipiv, &mut w2_, n)?;
                            info = 0;
                            mput_(dy, 0, w2_ld, i32::min(w2_c, i32::max(1, 1)), &w2_, &w2_o);
                        }
                        normx = zero;
                        normy = zero;
                        normdx = zero;
                        dz_z = zero;
                        ymin = hugeval;
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            i = lo_;
                            while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                yk = (y[(i, j)]).abs1();
                                dyk = (dy[i]).abs1();
                                if yk != zero {
                                    dz_z = fmax(dz_z, dyk / yk);
                                } else if dyk != zero {
                                    dz_z = hugeval;
                                }
                                ymin = fmin(ymin, yk);
                                normy = fmax(normy, yk);
                                if colequ {
                                    normx = fmax(normx, yk * c[i]);
                                    normdx = fmax(normdx, dyk * c[i]);
                                } else {
                                    normx = normy;
                                    normdx = fmax(normdx, dyk);
                                }
                                i += st_;
                            }
                        }
                        if normx != zero {
                            dx_x = normdx / normx;
                        } else if normdx == zero {
                            dx_x = zero;
                        } else {
                            dx_x = hugeval;
                        }
                        dxrat = normdx / prevnormdx;
                        dzrat = dz_z / prev_dz_z;
                        if ((ymin * rcond) < (incr_thresh * normy)) && (y_prec_state < 2) {
                            incr_prec = true;
                        }
                        if (x_state == 3) && (dxrat <= rthresh) {
                            x_state = 1;
                        }
                        if x_state == 1 {
                            if dx_x <= eps {
                                x_state = 2;
                            } else if dxrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    x_state = 3;
                                }
                            } else {
                                if dxrat > dxratmax {
                                    dxratmax = dxrat;
                                }
                            }
                            if x_state > 1 {
                                final_dx_x = dx_x;
                            }
                        }
                        if (z_state == 0) && (dz_z <= dz_ub) {
                            z_state = 1;
                        }
                        if (z_state == 3) && (dzrat <= rthresh) {
                            z_state = 1;
                        }
                        if z_state == 1 {
                            if dz_z <= eps {
                                z_state = 2;
                            } else if dz_z > dz_ub {
                                z_state = 0;
                                dzratmax = zero;
                                final_dz_z = hugeval;
                            } else if dzrat > rthresh {
                                if y_prec_state != 2 {
                                    incr_prec = true;
                                } else {
                                    z_state = 3;
                                }
                            } else {
                                if dzrat > dzratmax {
                                    dzratmax = dzrat;
                                }
                            }
                            if z_state > 1 {
                                final_dz_z = dz_z;
                            }
                        }
                        if (x_state != 1) && (ignore_cwise || (z_state != 1)) {
                            break 'l666;
                        }
                        if incr_prec {
                            incr_prec = false;
                            y_prec_state += 1;
                            {
                                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                                i = lo_;
                                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                                    y_tail[i] = T::from_real(zero);
                                    i += st_;
                                }
                            }
                        }
                        prevnormdx = normdx;
                        prev_dz_z = dz_z;
                        if y_prec_state < 2 {
                            {
                                let ow2_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);

                                zaxpy(
                                    n,
                                    T::new(one, zero),
                                    dy,
                                    1,
                                    &mut wview(y.get_data_mut(), ow2_),
                                    1,
                                );
                            }
                        } else {
                            {
                                let w2_n = (n).max(1);
                                let mut w2_ = vwin(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                );
                                let w2_o = w2_.clone();
                                zla_wwaddw(n, &mut w2_, y_tail, dy);
                                vput_(
                                    y,
                                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                                    i32::min(w2_n, i32::max(1, n)),
                                    &w2_,
                                    &w2_o,
                                );
                            }
                        }
                        cnt += st_;
                    }
                }
            }

            if x_state == 1 {
                final_dx_x = dx_x;
            }
            if z_state == 1 {
                final_dz_z = dz_z;
            }
            if n_norms >= 1 {
                err_bnds_norm[(j, 2_i32)] = final_dx_x / (fr(1) - dxratmax);
            }
            if n_norms >= 2 {
                err_bnds_comp[(j, 2_i32)] = final_dz_z / (fr(1) - dzratmax);
            }
            {
                let ow2_ = 1 - 1 + (j - 1) * (b.get_shape()[0] as i32);

                zcopy(n, &rview(b.get_data(), ow2_), 1, res, 1);
            }
            {
                let w2_ = vwin(
                    y,
                    1 - 1 + (j - 1) * (y.get_shape()[0] as i32),
                    i32::min(
                        y.len() as i32 - (1 - 1 + (j - 1) * (y.get_shape()[0] as i32)),
                        i32::max(1, 1 + ((n) - 1) * i32::abs(1)),
                    ),
                );
                zhemv(
                    uplo,
                    n,
                    T::new(-(one), zero),
                    a,
                    lda,
                    &w2_,
                    1,
                    T::new(one, zero),
                    res,
                    1,
                )?;
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    ayb[i] = (b[(i, j)]).abs1();
                    i += st_;
                }
            }
            {
                let ldw_ = (lda).max(1);
                let oa_ = 0;
                let wa_ = mwin(
                    a,
                    oa_,
                    ldw_,
                    ((a.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_,
                );
                let ox_ = 1 - 1 + (j - 1) * (y.get_shape()[0] as i32);
                let wx_ = vwin(y, ox_, y.len() as i32 - ox_);
                let oy_ = 0;
                let ny_ = ayb.len() as i32 - oy_;
                let mut wy_ = vwin(ayb, oy_, ny_);
                let wyo_ = wy_.clone();
                zla_heamv(
                    blas_uplo_(uplo2),
                    n,
                    one,
                    &wa_,
                    ldw_,
                    &wx_,
                    1,
                    one,
                    &mut wy_,
                    1,
                )?;
                vput_(ayb, oy_, ny_, &wy_, &wyo_);
            }
            {
                let w2_ld = (n).max(1);
                let w2_ = mwin(
                    res,
                    0,
                    w2_ld,
                    i32::min(
                        ((res.len() as i32 - 0).max(1) + w2_ld - 1) / w2_ld,
                        i32::max(1, 1),
                    ),
                );
                let w4_ld = (n).max(1);
                let w4_ = mwin(
                    ayb,
                    0,
                    w4_ld,
                    i32::min(
                        ((ayb.len() as i32 - 0).max(1) + w4_ld - 1) / w4_ld,
                        i32::max(1, 1),
                    ),
                );
                let w6_n = 1;
                let mut w6_ = vwin(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)));
                let w6_o = w6_.clone();
                zla_lin_berr(n, n, 1, &w2_, &w4_, &mut w6_);
                vput_(berr_out, j - 1, i32::min(w6_n, i32::max(1, 1)), &w6_, &w6_o);
            }
            j += st_;
        }
    }
    Ok(info)
}
