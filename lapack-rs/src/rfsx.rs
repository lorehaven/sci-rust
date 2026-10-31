//! Extra-precise iterative refinement drivers: `gerfsx`, `gbrfsx`, `porfsx`, `syrfsx`, `herfsx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Improve the computed solution `X` of `A*X = B` (general `gerfsx`, general band `gbrfsx`, symmetric/Hermitian positive definite `porfsx`, symmetric indefinite `syrfsx`, Hermitian indefinite `herfsx`) by iterative refinement with residuals computed in extra precision, and return error bounds: the componentwise backward error `berr` and, per right-hand side, a normwise and a componentwise bound in `err_bnds_norm`/`err_bnds_comp` (columns: trust flag, error estimate, reciprocal condition number).
//!
//! # Arguments
//! - `trans` / `uplo`, `n`, `nrhs`: the system `op(A)*X = B` and, for the triangular-storage variants, which triangle is stored; `kl`, `ku` the bandwidths.
//! - `a`, `af`, `ipiv`: the matrix and its factorization (from the matching `*trf`), `afb` the band factorization.
//! - `equed`: the equilibration already applied (`Equed` for `gerfsx`/`gbrfsx`, `true` for `porfsx`/`syrfsx`/`herfsx` when `s` was applied); `r`, `c` / `s` the scale factors.
//! - `x`: `[in,out]` the solution to refine. `berr`, `err_bnds_norm`, `err_bnds_comp`: `[out]` the bounds; `n_err_bnds >= 3` is the number of columns.
//! - `params`: `[in,out]` the first `nparams` entries override the defaults (`-1` keeps a default, which is written back): refinement type, iteration limit, componentwise convergence.
//! - `work`, `iwork` / `rwork`: workspaces of length `4n` and `n` (real), or `2n` and `3n` (complex).
//!
//! # Errors
//! Rejects invalid arguments, as the reference does through `XERBLA`.
//!
//! # Returns
//! `Ok((rcond, info))`: the reciprocal condition number estimate and the status (`0` on success; positive values as documented for the reference `INFO`).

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
use crate::gbcon::{cgbcon, dgbcon, sgbcon, zgbcon};
use crate::gecon::{cgecon, dgecon, sgecon, zgecon};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::ilaprec::ilaprec;
use crate::ilatrans::ilatrans;
use crate::la_rcond::{
    cla_gbrcond_c, cla_gbrcond_x, cla_gercond_c, cla_gercond_x, cla_hercond_c, cla_hercond_x,
    cla_porcond_c, cla_porcond_x, cla_syrcond_c, cla_syrcond_x, dla_gbrcond, dla_gercond,
    dla_porcond, dla_syrcond, sla_gbrcond, sla_gercond, sla_porcond, sla_syrcond, zla_gbrcond_c,
    zla_gbrcond_x, zla_gercond_c, zla_gercond_x, zla_hercond_c, zla_hercond_x, zla_porcond_c,
    zla_porcond_x, zla_syrcond_c, zla_syrcond_x,
};
use crate::la_rfsx_extended::{
    cla_gbrfsx_extended, cla_gerfsx_extended, cla_herfsx_extended, cla_porfsx_extended,
    cla_syrfsx_extended, dla_gbrfsx_extended, dla_gerfsx_extended, dla_porfsx_extended,
    dla_syrfsx_extended, sla_gbrfsx_extended, sla_gerfsx_extended, sla_porfsx_extended,
    sla_syrfsx_extended, zla_gbrfsx_extended, zla_gerfsx_extended, zla_herfsx_extended,
    zla_porfsx_extended, zla_syrfsx_extended,
};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::langb::{clangb, dlangb, slangb, zlangb};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{clansy, dlansy, slansy, zlansy};
use crate::options::*;
use crate::pocon::{cpocon, dpocon, spocon, zpocon};
use crate::sycon::{checon, csycon, dsycon, ssycon, zhecon, zsycon};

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

/// Real Single Precision implementation of `sgerfsx`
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
pub fn sgerfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f32>,
    c: &Fa<f32>,
    b: &Fa<f32>,
    ldb: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(norm, n, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = sgecon(norm, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = sla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = sla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gercond(
                    trans,
                    n,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    -(1),
                    c,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gercond(
                    trans,
                    n,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    -(1),
                    r_,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gercond(trans, n, a, lda, af, ldaf, ipiv, 0, r_, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = sla_gercond(
                            trans, n, a, lda, af, ldaf, ipiv, 1, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Double Precision implementation of `dgerfsx`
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
pub fn dgerfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f64>,
    c: &Fa<f64>,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(norm, n, n, a, lda, &mut w2_);
        vput_(
            work,
            0,
            i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dgecon(norm, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = dla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = dla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gercond(
                    trans,
                    n,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    -(1),
                    c,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gercond(
                    trans,
                    n,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    -(1),
                    r_,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gercond(trans, n, a, lda, af, ldaf, ipiv, 0, r_, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = dla_gercond(
                            trans, n, a, lda, af, ldaf, ipiv, 1, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Single Precision implementation of `cgerfsx`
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
pub fn cgerfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f32>,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    let mut ytlc_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(norm, n, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let t_ = cgecon(norm, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = cla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = cla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, c, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, r_, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, c, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = cla_gercond_x(
                            trans, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Double Precision implementation of `zgerfsx`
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
pub fn zgerfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f64>,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    let mut ytlc_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, i32::max((n), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(norm, n, n, a, lda, &mut w2_);
        vput_(
            rwork,
            0,
            i32::min(w2_n, i32::max(1, i32::max((n), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let t_ = zgecon(norm, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = zla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = zla_gerfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    nrhs,
                    a,
                    lda,
                    af,
                    ldaf,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, c, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, r_, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gercond_c(
                    trans, n, a, lda, af, ldaf, ipiv, c, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = zla_gercond_x(
                            trans, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Single Precision implementation of `sgbrfsx`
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
pub fn sgbrfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<f32>,
    ldab: i32,
    afb: &Fa<f32>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f32>,
    c: &Fa<f32>,
    b: &Fa<f32>,
    ldb: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (kl < 0) {
        info = -(4);
    } else if (ku < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(8);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(10);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = slangb(norm, n, kl, ku, ab, ldab, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = sgbcon(norm, n, kl, ku, afb, ldafb, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if ((ref_type != 0) && (info == 0)) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = sla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = sla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gbrcond(
                    trans,
                    n,
                    kl,
                    ku,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    -(1),
                    c,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gbrcond(
                    trans,
                    n,
                    kl,
                    ku,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    -(1),
                    r_,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_gbrcond(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, 0, r_, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 5 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = sla_gbrcond(
                            trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, 1, &w2_, &mut w4_,
                            &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 5 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Double Precision implementation of `dgbrfsx`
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
pub fn dgbrfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<f64>,
    ldab: i32,
    afb: &Fa<f64>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f64>,
    c: &Fa<f64>,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (kl < 0) {
        info = -(4);
    } else if (ku < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(8);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(10);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = dlangb(norm, n, kl, ku, ab, ldab, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dgbcon(norm, n, kl, ku, afb, ldafb, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if ((ref_type != 0) && (info == 0)) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = dla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (n).max(1);
                let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let w6_n = (n).max(1);
                let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
                let w6_o = w6_.clone();
                let w8_n = (n).max(1);
                let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
                let w8_o = w8_.clone();
                let t_ = dla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    &mut w2_,
                    &mut w4_,
                    &mut w6_,
                    &mut w8_,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                vput_(
                    work,
                    (((2 * n) + 1) - 1),
                    i32::min(w6_n, i32::max(1, (n))),
                    &w6_,
                    &w6_o,
                );
                vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gbrcond(
                    trans,
                    n,
                    kl,
                    ku,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    -(1),
                    c,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gbrcond(
                    trans,
                    n,
                    kl,
                    ku,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    -(1),
                    r_,
                    &mut w2_,
                    &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_gbrcond(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, 0, r_, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 5 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 5 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = dla_gbrcond(
                            trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, 1, &w2_, &mut w4_,
                            &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 5 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Single Precision implementation of `cgbrfsx`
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
pub fn cgbrfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<Complex<f32>>,
    ldab: i32,
    afb: &Fa<Complex<f32>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f32>,
    c: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut ignore_cwise: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut ithresh: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    let mut ytlc_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (kl < 0) {
        info = -(4);
    } else if (ku < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(8);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(10);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = clangb(norm, n, kl, ku, ab, ldab, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = cgbcon(norm, n, kl, ku, afb, ldafb, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if ((ref_type != 0) && (info == 0)) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = cla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = cla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, c, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, r_, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, c, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = cla_gbrcond_x(
                            trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Double Precision implementation of `zgbrfsx`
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
pub fn zgbrfsx(
    trans: Trans,
    equed: Equed,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    ab: &Fa<Complex<f64>>,
    ldab: i32,
    afb: &Fa<Complex<f64>>,
    ldafb: i32,
    ipiv: &Fa<i32>,
    r_: &Fa<f64>,
    c: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rowequ: bool = false;
    let mut colequ: bool = false;
    let mut notran: bool = false;
    let mut ignore_cwise: bool = false;
    let mut j: i32 = 0;
    let mut trans_type: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut ithresh: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    let mut ytlc_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    trans_type = {
        let r_ = ilatrans(trans.to_char());
        r_
    };
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    notran = (trans == Trans::NoTranspose);
    rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
    colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    if (trans_type == -(1)) {
        info = -(1);
    } else if ((!(rowequ) && !(colequ)) && !(equed == Equed::None)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (kl < 0) {
        info = -(4);
    } else if (ku < 0) {
        info = -(5);
    } else if (nrhs < 0) {
        info = -(6);
    } else if (ldab < ((kl + ku) + 1)) {
        info = -(8);
    } else if (ldafb < (((2 * kl) + ku) + 1)) {
        info = -(10);
    } else if (ldb < imax(1, n)) {
        info = -(13);
    } else if (ldx < imax(1, n)) {
        info = -(15);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    if notran {
        norm = Norm::Inf;
    } else {
        norm = Norm::One;
    }
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = zlangb(norm, n, kl, ku, ab, ldab, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = zgbcon(norm, n, kl, ku, afb, ldafb, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if ((ref_type != 0) && (info == 0)) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        if notran {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = zla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    colequ,
                    c,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        } else {
            {
                let w2_n = (n).max(1);
                let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let t_ = zla_gbrfsx_extended(
                    prec_type,
                    trans_type,
                    n,
                    kl,
                    ku,
                    nrhs,
                    ab,
                    ldab,
                    afb,
                    ldafb,
                    ipiv,
                    rowequ,
                    r_,
                    b,
                    ldb,
                    x,
                    ldx,
                    berr,
                    n_norms,
                    err_bnds_norm,
                    err_bnds_comp,
                    work,
                    rwork,
                    &mut w2_,
                    ytlc,
                    rcond,
                    ithresh,
                    rthresh,
                    unstable_thresh,
                    ignore_cwise,
                )?;
                info = t_;
                vput_(
                    work,
                    ((n + 1) - 1),
                    i32::min(w2_n, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if (colequ && notran) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, c, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else if (rowequ && !(notran)) {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, r_, true, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_gbrcond_c(
                    trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, c, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = zla_gbrcond_x(
                            trans, n, kl, ku, ab, ldab, afb, ldafb, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Single Precision implementation of `sporfsx`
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
pub fn sporfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    s: &Fa<f32>,
    b: &Fa<f32>,
    ldb: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(11);
    } else if (ldx < imax(1, n)) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = slansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = spocon(uplo, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = (n).max(1);
            let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let w6_n = (n).max(1);
            let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
            let w6_o = w6_.clone();
            let w8_n = (n).max(1);
            let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
            let w8_o = w8_.clone();
            let t_ = sla_porfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            vput_(
                work,
                (((2 * n) + 1) - 1),
                i32::min(w6_n, i32::max(1, (n))),
                &w6_,
                &w6_o,
            );
            vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_porcond(uplo, n, a, lda, af, ldaf, -(1), s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_porcond(uplo, n, a, lda, af, ldaf, 0, s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ =
                            sla_porcond(uplo, n, a, lda, af, ldaf, 1, &w2_, &mut w4_, &mut w6_)?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Double Precision implementation of `dporfsx`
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
pub fn dporfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    s: &Fa<f64>,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(11);
    } else if (ldx < imax(1, n)) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = dlansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dpocon(uplo, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = (n).max(1);
            let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let w6_n = (n).max(1);
            let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
            let w6_o = w6_.clone();
            let w8_n = (n).max(1);
            let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
            let w8_o = w8_.clone();
            let t_ = dla_porfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            vput_(
                work,
                (((2 * n) + 1) - 1),
                i32::min(w6_n, i32::max(1, (n))),
                &w6_,
                &w6_o,
            );
            vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_porcond(uplo, n, a, lda, af, ldaf, -(1), s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_porcond(uplo, n, a, lda, af, ldaf, 0, s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ =
                            dla_porcond(uplo, n, a, lda, af, ldaf, 1, &w2_, &mut w4_, &mut w6_)?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Single Precision implementation of `cporfsx`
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
pub fn cporfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    s: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    let mut ytlc_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(11);
    } else if (ldx < imax(1, n)) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = clanhe(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = cpocon(uplo, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = cla_porfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_porcond_c(uplo, n, a, lda, af, ldaf, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_porcond_c(uplo, n, a, lda, af, ldaf, s, false, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ =
                            cla_porcond_x(uplo, n, a, lda, af, ldaf, &w2_, &mut w4_, &mut w6_)?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Double Precision implementation of `zporfsx`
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
pub fn zporfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    s: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    let mut ytlc_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(11);
    } else if (ldx < imax(1, n)) {
        info = -(13);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = zlanhe(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (rwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = zpocon(uplo, n, af, ldaf, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = zla_porfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_porcond_c(uplo, n, a, lda, af, ldaf, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_porcond_c(uplo, n, a, lda, af, ldaf, s, false, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ =
                            zla_porcond_x(uplo, n, a, lda, af, ldaf, &w2_, &mut w4_, &mut w6_)?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if ((params[3_i32] == one) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Single Precision implementation of `ssyrfsx`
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
pub fn ssyrfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f32>,
    lda: i32,
    af: &Fa<f32>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f32>,
    b: &Fa<f32>,
    ldb: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = slansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = ssycon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = (n).max(1);
            let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let w6_n = (n).max(1);
            let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
            let w6_o = w6_.clone();
            let w8_n = (n).max(1);
            let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
            let w8_o = w8_.clone();
            let t_ = sla_syrfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            vput_(
                work,
                (((2 * n) + 1) - 1),
                i32::min(w6_n, i32::max(1, (n))),
                &w6_,
                &w6_o,
            );
            vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_syrcond(uplo, n, a, lda, af, ldaf, ipiv, -(1), s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = sla_syrcond(uplo, n, a, lda, af, ldaf, ipiv, 0, s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = sla_syrcond(
                            uplo, n, a, lda, af, ldaf, ipiv, 1, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Real Double Precision implementation of `dsyrfsx`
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
pub fn dsyrfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<f64>,
    lda: i32,
    af: &Fa<f64>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f64>,
    b: &Fa<f64>,
    ldb: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = dlansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(work, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dsycon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_, &mut w4_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let w4_n = (n).max(1);
            let mut w4_ = vwin(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))));
            let w4_o = w4_.clone();
            let w6_n = (n).max(1);
            let mut w6_ = vwin(work, (((2 * n) + 1) - 1), i32::min(w6_n, i32::max(1, (n))));
            let w6_o = w6_.clone();
            let w8_n = (n).max(1);
            let mut w8_ = vwin(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))));
            let w8_o = w8_.clone();
            let t_ = dla_syrfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                &mut w2_,
                &mut w4_,
                &mut w6_,
                &mut w8_,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
            vput_(work, (1 - 1), i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
            vput_(
                work,
                (((2 * n) + 1) - 1),
                i32::min(w6_n, i32::max(1, (n))),
                &w6_,
                &w6_o,
            );
            vput_(work, (1 - 1), i32::min(w8_n, i32::max(1, (n))), &w8_, &w8_o);
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_syrcond(uplo, n, a, lda, af, ldaf, ipiv, -(1), s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (iwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = dla_syrcond(uplo, n, a, lda, af, ldaf, ipiv, 0, s, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 3 * (n))), &w2_, &w2_o);
                vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (iwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = dla_syrcond(
                            uplo, n, a, lda, af, ldaf, ipiv, 1, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 3 * (n))), &w4_, &w4_o);
                        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Single Precision implementation of `csyrfsx`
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
pub fn csyrfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    let mut ytlc_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = clansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = csycon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = cla_syrfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ =
                    cla_syrcond_c(uplo, n, a, lda, af, ldaf, ipiv, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_syrcond_c(
                    uplo, n, a, lda, af, ldaf, ipiv, s, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = cla_syrcond_x(
                            uplo, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Double Precision implementation of `zsyrfsx`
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
pub fn zsyrfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    let mut ytlc_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = zlansy(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = zsycon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = zla_syrfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ =
                    zla_syrcond_c(uplo, n, a, lda, af, ldaf, ipiv, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_syrcond_c(
                    uplo, n, a, lda, af, ldaf, ipiv, s, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = zla_syrcond_x(
                            uplo, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Single Precision implementation of `cherfsx`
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
pub fn cherfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f32>>,
    lda: i32,
    af: &Fa<Complex<f32>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f32>,
    b: &Fa<Complex<f32>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut berr: &mut Fa<f32>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f32>,
    mut err_bnds_comp: &mut Fa<f32>,
    nparams: i32,
    mut params: &mut Fa<f32>,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
) -> Result<(f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f32 = zero;
    let mut rcond_tmp: f32 = zero;
    let mut illrcond_thresh: f32 = zero;
    let mut err_lbnd: f32 = zero;
    let mut cwise_wrong: f32 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f32 = zero;
    let mut unstable_thresh: f32 = zero;
    let mut ytlc_s: Fa<Complex<f32>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * slamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = clanhe(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = checon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('D');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = cla_herfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * slamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ =
                    cla_hercond_c(uplo, n, a, lda, af, ldaf, ipiv, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = cla_hercond_c(
                    uplo, n, a, lda, af, ldaf, ipiv, s, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (slamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = cla_hercond_x(
                            uplo, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}

/// Complex Double Precision implementation of `zherfsx`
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
pub fn zherfsx(
    uplo: Uplo,
    equed: bool,
    n: i32,
    nrhs: i32,
    a: &Fa<Complex<f64>>,
    lda: i32,
    af: &Fa<Complex<f64>>,
    ldaf: i32,
    ipiv: &Fa<i32>,
    s: &Fa<f64>,
    b: &Fa<Complex<f64>>,
    ldb: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut berr: &mut Fa<f64>,
    n_err_bnds: i32,
    mut err_bnds_norm: &mut Fa<f64>,
    mut err_bnds_comp: &mut Fa<f64>,
    nparams: i32,
    mut params: &mut Fa<f64>,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
) -> Result<(f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut norm: Norm = Norm::One;
    let mut rcequ: bool = false;
    let mut j: i32 = 0;
    let mut prec_type: i32 = 0;
    let mut ref_type: i32 = 0;
    let mut n_norms: i32 = 0;
    let mut anorm: f64 = zero;
    let mut rcond_tmp: f64 = zero;
    let mut illrcond_thresh: f64 = zero;
    let mut err_lbnd: f64 = zero;
    let mut cwise_wrong: f64 = zero;
    let mut ignore_cwise: bool = false;
    let mut ithresh: i32 = 0;
    let mut rthresh: f64 = zero;
    let mut unstable_thresh: f64 = zero;
    let mut ytlc_s: Fa<Complex<f64>> =
        FortranArray::new(&vec![czero; (n) as usize], &[(n) as usize]);
    let ytlc = &mut ytlc_s;
    info = 0;
    ref_type = toi(one);
    if (nparams >= 1) {
        if (params[1_i32] < zero) {
            params[1_i32] = one;
        } else {
            ref_type = toi(params[1_i32]);
        }
    }
    illrcond_thresh = (fr(n) * dlamch(MachineParam::Eps));
    ithresh = toi(lit(10.0));
    rthresh = lit(0.5);
    unstable_thresh = lit(0.25);
    ignore_cwise = (one == zero);
    if (nparams >= 2) {
        if (params[2_i32] < zero) {
            params[2_i32] = fr(ithresh);
        } else {
            ithresh = toi(params[2_i32]);
        }
    }
    if (nparams >= 3) {
        if (params[3_i32] < zero) {
            if ignore_cwise {
                params[3_i32] = zero;
            } else {
                params[3_i32] = one;
            }
        } else {
            ignore_cwise = (params[3_i32] == zero);
        }
    }
    if ((ref_type == 0) || (n_err_bnds == 0)) {
        n_norms = 0;
    } else if ignore_cwise {
        n_norms = 1;
    } else {
        n_norms = 2;
    }
    rcequ = equed;
    if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(1);
    } else if (!(rcequ) && !(!equed)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if (ldb < imax(1, n)) {
        info = -(12);
    } else if (ldx < imax(1, n)) {
        info = -(14);
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((rcond, info));
        }
    }
    if ((n == 0) || (nrhs == 0)) {
        rcond = one;
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                berr[j] = zero;
                if (n_err_bnds >= 1) {
                    err_bnds_norm[(j, 1_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 2) {
                    err_bnds_norm[(j, 2_i32)] = zero;
                    err_bnds_comp[(j, 2_i32)] = zero;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = one;
                    err_bnds_comp[(j, 3_i32)] = one;
                }
                j += st_;
            }
        }
        {
            return Ok((rcond, info));
        }
    }
    rcond = zero;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
        j = lo_;
        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
            berr[j] = one;
            if (n_err_bnds >= 1) {
                err_bnds_norm[(j, 1_i32)] = one;
                err_bnds_comp[(j, 1_i32)] = one;
            }
            if (n_err_bnds >= 2) {
                err_bnds_norm[(j, 2_i32)] = one;
                err_bnds_comp[(j, 2_i32)] = one;
            }
            if (n_err_bnds >= 3) {
                err_bnds_norm[(j, 3_i32)] = zero;
                err_bnds_comp[(j, 3_i32)] = zero;
            }
            j += st_;
        }
    }
    norm = Norm::Inf;
    anorm = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, (n))));
        let w2_o = w2_.clone();
        let r_ = zlanhe(norm, uplo, n, a, lda, &mut w2_);
        vput_(rwork, 0, i32::min(w2_n, i32::max(1, (n))), &w2_, &w2_o);
        r_
    };
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
        let w2_o = w2_.clone();
        let t_ = zhecon(uplo, n, af, ldaf, ipiv, anorm, &mut w2_)?;
        rcond = t_;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
    }
    if (ref_type != 0) {
        prec_type = {
            let r_ = ilaprec('E');
            r_
        };
        {
            let w2_n = (n).max(1);
            let mut w2_ = vwin(work, ((n + 1) - 1), i32::min(w2_n, i32::max(1, (n))));
            let w2_o = w2_.clone();
            let t_ = zla_herfsx_extended(
                prec_type,
                uplo,
                n,
                nrhs,
                a,
                lda,
                af,
                ldaf,
                ipiv,
                rcequ,
                s,
                b,
                ldb,
                x,
                ldx,
                berr,
                n_norms,
                err_bnds_norm,
                err_bnds_comp,
                work,
                rwork,
                &mut w2_,
                ytlc,
                rcond,
                ithresh,
                rthresh,
                unstable_thresh,
                ignore_cwise,
            )?;
            info = t_;
            vput_(
                work,
                ((n + 1) - 1),
                i32::min(w2_n, i32::max(1, (n))),
                &w2_,
                &w2_o,
            );
        }
    }
    err_lbnd = (fmax(lit(10.0), (fr(n)).sqrt()) * dlamch(MachineParam::Eps));
    if ((n_err_bnds >= 1) && (n_norms >= 1)) {
        if rcequ {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ =
                    zla_hercond_c(uplo, n, a, lda, af, ldaf, ipiv, s, true, &mut w2_, &mut w4_)?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        } else {
            rcond_tmp = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                let w2_o = w2_.clone();
                let w4_n = (rwork.len() as i32 - 0).max(1);
                let mut w4_ = vwin(rwork, 0, i32::min(w4_n, i32::max(1, (n))));
                let w4_o = w4_.clone();
                let r_ = zla_hercond_c(
                    uplo, n, a, lda, af, ldaf, ipiv, s, false, &mut w2_, &mut w4_,
                )?;
                vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                vput_(rwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
                r_
            };
        }
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if ((n_err_bnds >= 2) && (err_bnds_norm[(j, 2_i32)] > one)) {
                    err_bnds_norm[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_norm[(j, 2_i32)] = one;
                    err_bnds_norm[(j, 1_i32)] = zero;
                    if (info <= n) {
                        info = (n + j);
                    }
                } else if (err_bnds_norm[(j, 2_i32)] < err_lbnd) {
                    err_bnds_norm[(j, 2_i32)] = err_lbnd;
                    err_bnds_norm[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_norm[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    if ((n_err_bnds >= 1) && (n_norms >= 2)) {
        cwise_wrong = (dlamch(MachineParam::Eps)).sqrt();
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, nrhs, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                if (err_bnds_comp[(j, 2_i32)] < cwise_wrong) {
                    rcond_tmp = {
                        let w2_ = vwin(
                            x,
                            (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                            i32::min(
                                x.len() as i32 - (1 - 1 + (j - 1) * (x.get_shape()[0] as i32)),
                                i32::max(1, (n)),
                            ),
                        );
                        let w4_n = (work.len() as i32 - 0).max(1);
                        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
                        let w4_o = w4_.clone();
                        let w6_n = (rwork.len() as i32 - 0).max(1);
                        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, (n))));
                        let w6_o = w6_.clone();
                        let r_ = zla_hercond_x(
                            uplo, n, a, lda, af, ldaf, ipiv, &w2_, &mut w4_, &mut w6_,
                        )?;
                        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
                        vput_(rwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
                        r_
                    };
                } else {
                    rcond_tmp = zero;
                }
                if ((n_err_bnds >= 2) && (err_bnds_comp[(j, 2_i32)] > one)) {
                    err_bnds_comp[(j, 2_i32)] = one;
                }
                if (rcond_tmp < illrcond_thresh) {
                    err_bnds_comp[(j, 2_i32)] = one;
                    err_bnds_comp[(j, 1_i32)] = zero;
                    if (!(ignore_cwise) && (info < (n + j))) {
                        info = (n + j);
                    }
                } else if (err_bnds_comp[(j, 2_i32)] < err_lbnd) {
                    err_bnds_comp[(j, 2_i32)] = err_lbnd;
                    err_bnds_comp[(j, 1_i32)] = one;
                }
                if (n_err_bnds >= 3) {
                    err_bnds_comp[(j, 3_i32)] = rcond_tmp;
                }
                j += st_;
            }
        }
    }
    {
        return Ok((rcond, info));
    }

    Ok((rcond, info))
}
