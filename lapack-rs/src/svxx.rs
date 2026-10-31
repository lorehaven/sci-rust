//! Expert drivers with extra-precise refinement: `gesvxx`, `gbsvxx`, `posvxx`, `sysvxx`, `hesvxx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Expert drivers `gesvxx`, `gbsvxx`, `posvxx`, `sysvxx` and `hesvxx`: optionally equilibrate `A` (`fact`), factor it, solve `op(A)*X = B`, then refine the solution with extra-precise residuals (see [`crate::rfsx`]) and return error bounds and the reciprocal pivot growth factor.
//!
//! # Arguments
//! - `fact`: whether `af`/`ipiv` hold the factorization already (`Factored`), `A` is to be factored as is (`NotFactored`), or equilibrated first (`Equilibrate`).
//! - `equed`: `[in,out]` the equilibration applied, as in [`crate::rfsx`]; `a` and `b` are scaled in place when it is not none.
//! - Everything else follows [`crate::rfsx`]: `x`, `berr`, `err_bnds_norm`, `err_bnds_comp`, `params`, `work`, `iwork` / `rwork`.
//!
//! # Errors
//! Rejects invalid arguments, as the reference does through `XERBLA`.
//!
//! # Returns
//! `Ok((rcond, rpvgrw, info))`: the reciprocal condition number, the reciprocal pivot growth, and the status (`0` on success; `1..=n` for an exactly singular factor, `n+1` when `rcond` is below machine precision).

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
use crate::gbequ::{cgbequb, dgbequb, sgbequb, zgbequb};
use crate::gbtrf::{cgbtrf, dgbtrf, sgbtrf, zgbtrf};
use crate::gbtrs::{cgbtrs, dgbtrs, sgbtrs, zgbtrs};
use crate::geequ::{cgeequb, dgeequb, sgeequb, zgeequb};
use crate::getrf::{cgetrf, dgetrf, sgetrf, zgetrf};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::laqgb::{claqgb, dlaqgb, slaqgb, zlaqgb};
use crate::laqge::{claqge, dlaqge, slaqge, zlaqge};
use crate::laqsy::{claqhe, claqsy, dlaqsy, slaqsy, zlaqhe, zlaqsy};
use crate::lasmall::{clascl2, dlascl2, slascl2, zlascl2};
use crate::options::*;
use crate::poequ::{cpoequb, dpoequb, spoequb, zpoequb};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};
use crate::pvgrw::{
    cla_gbrpvgrw, cla_gerpvgrw, cla_herpvgrw, cla_porpvgrw, cla_syrpvgrw, dla_gbrpvgrw,
    dla_gerpvgrw, dla_porpvgrw, dla_syrpvgrw, sla_gbrpvgrw, sla_gerpvgrw, sla_porpvgrw,
    sla_syrpvgrw, zla_gbrpvgrw, zla_gerpvgrw, zla_herpvgrw, zla_porpvgrw, zla_syrpvgrw,
};
use crate::rfsx::{
    cgbrfsx, cgerfsx, cherfsx, cporfsx, csyrfsx, dgbrfsx, dgerfsx, dporfsx, dsyrfsx, sgbrfsx,
    sgerfsx, sporfsx, ssyrfsx, zgbrfsx, zgerfsx, zherfsx, zporfsx, zsyrfsx,
};
use crate::syequb::{cheequb, csyequb, dsyequb, ssyequb, zheequb, zsyequb};
use crate::sytrf::{chetrf, csytrf, dsytrf, ssytrf, zhetrf, zsytrf};
use crate::sytrs::{chetrs, csytrs, dsytrs, ssytrs, zhetrs, zsytrs};
use crate::xblas::{blas_trans_, blas_uplo_};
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

/// Real Single Precision implementation of `sgesvxx`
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
pub fn sgesvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut af: &mut Fa<f32>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f32>,
    mut c: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut colcnd: f32 = zero;
    let mut rcmax: f32 = zero;
    let mut rcmin: f32 = zero;
    let mut rowcnd: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(10);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(11);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(12);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(14);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = sgeequb(n, n, a, lda, r_, c, &mut rowcnd, &mut colcnd, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = slaqge(n, n, a, lda, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                slascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                slascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            slacpy(None, n, n, a, lda, af, ldaf);
        }
        {
            let r_ = sgetrf(n, n, af, ldaf, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = sla_gerpvgrw(n, info, a, lda, af, ldaf);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = sla_gerpvgrw(n, n, a, lda, af, ldaf);
        r_
    };
    {
        slacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        sgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (iwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let t_ = sgerfsx(
            trans,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))), &w4_, &w4_o);
        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Double Precision implementation of `dgesvxx`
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
pub fn dgesvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut af: &mut Fa<f64>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f64>,
    mut c: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut colcnd: f64 = zero;
    let mut rcmax: f64 = zero;
    let mut rcmin: f64 = zero;
    let mut rowcnd: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(10);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(11);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(12);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(14);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = dgeequb(n, n, a, lda, r_, c, &mut rowcnd, &mut colcnd, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = dlaqge(n, n, a, lda, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                dlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                dlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            dlacpy(None, n, n, a, lda, af, ldaf);
        }
        {
            let r_ = dgetrf(n, n, af, ldaf, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = dla_gerpvgrw(n, info, a, lda, af, ldaf);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = dla_gerpvgrw(n, n, a, lda, af, ldaf);
        r_
    };
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dgerfsx(
            trans,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            params,
            &mut w2_,
            &mut w4_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Single Precision implementation of `cgesvxx`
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
pub fn cgesvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut af: &mut Fa<Complex<f32>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f32>,
    mut c: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut colcnd: f32 = zero;
    let mut rcmax: f32 = zero;
    let mut rcmin: f32 = zero;
    let mut rowcnd: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(10);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(11);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(12);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(14);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = cgeequb(n, n, a, lda, r_, c, &mut rowcnd, &mut colcnd, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = claqge(n, n, a, lda, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                clascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                clascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            clacpy(None, n, n, a, lda, af, ldaf);
        }
        {
            let r_ = cgetrf(n, n, af, ldaf, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = cla_gerpvgrw(n, info, a, lda, af, ldaf);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = cla_gerpvgrw(n, n, a, lda, af, ldaf);
        r_
    };
    {
        clacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        cgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = cgerfsx(
            trans,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Double Precision implementation of `zgesvxx`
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
pub fn zgesvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut af: &mut Fa<Complex<f64>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f64>,
    mut c: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut colcnd: f64 = zero;
    let mut rcmax: f64 = zero;
    let mut rcmin: f64 = zero;
    let mut rowcnd: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(10);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(11);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(12);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(14);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = zgeequb(n, n, a, lda, r_, c, &mut rowcnd, &mut colcnd, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = zlaqge(n, n, a, lda, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                zlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                zlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            zlacpy(None, n, n, a, lda, af, ldaf);
        }
        {
            let r_ = zgetrf(n, n, af, ldaf, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = zla_gerpvgrw(n, info, a, lda, af, ldaf);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = zla_gerpvgrw(n, n, a, lda, af, ldaf);
        r_
    };
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = zgerfsx(
            trans,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Single Precision implementation of `sgbsvxx`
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
pub fn sgbsvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    mut ab: &mut Fa<f32>,
    ldab: i32,
    mut afb: &mut Fa<f32>,
    ldafb: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f32>,
    mut c: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut colcnd: f32 = zero;
    let mut rcmax: f32 = zero;
    let mut rcmin: f32 = zero;
    let mut rowcnd: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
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
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(12);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(13);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(14);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(15);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = sgbequb(
                n,
                n,
                kl,
                ku,
                ab,
                ldab,
                r_,
                c,
                &mut rowcnd,
                &mut colcnd,
                &mut amax,
            )?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = slaqgb(n, n, kl, ku, ab, ldab, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                slascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                slascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (((2 * kl) + ku) + 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        afb[(i, j)] = ab[((i - kl), j)];

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let r_ = sgbtrf(n, n, kl, ku, afb, ldafb, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = sla_gbrpvgrw(n, kl, ku, info, ab, ldab, afb, ldafb);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = sla_gbrpvgrw(n, kl, ku, n, ab, ldab, afb, ldafb);
        r_
    };
    {
        slacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        sgbtrs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (iwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let t_ = sgbrfsx(
            trans,
            equed,
            n,
            kl,
            ku,
            nrhs,
            ab,
            ldab,
            afb,
            ldafb,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))), &w4_, &w4_o);
        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Double Precision implementation of `dgbsvxx`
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
pub fn dgbsvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    mut ab: &mut Fa<f64>,
    ldab: i32,
    mut afb: &mut Fa<f64>,
    ldafb: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f64>,
    mut c: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut colcnd: f64 = zero;
    let mut rcmax: f64 = zero;
    let mut rcmin: f64 = zero;
    let mut rowcnd: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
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
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(12);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(13);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(14);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(15);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = dgbequb(
                n,
                n,
                kl,
                ku,
                ab,
                ldab,
                r_,
                c,
                &mut rowcnd,
                &mut colcnd,
                &mut amax,
            )?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = dlaqgb(n, n, kl, ku, ab, ldab, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                dlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                dlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (((2 * kl) + ku) + 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        afb[(i, j)] = ab[((i - kl), j)];

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let r_ = dgbtrf(n, n, kl, ku, afb, ldafb, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = dla_gbrpvgrw(n, kl, ku, info, ab, ldab, afb, ldafb);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = dla_gbrpvgrw(n, kl, ku, n, ab, ldab, afb, ldafb);
        r_
    };
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dgbtrs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dgbrfsx(
            trans,
            equed,
            n,
            kl,
            ku,
            nrhs,
            ab,
            ldab,
            afb,
            ldafb,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            params,
            &mut w2_,
            &mut w4_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Single Precision implementation of `cgbsvxx`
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
pub fn cgbsvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    mut ab: &mut Fa<Complex<f32>>,
    ldab: i32,
    mut afb: &mut Fa<Complex<f32>>,
    ldafb: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f32>,
    mut c: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut colcnd: f32 = zero;
    let mut rcmax: f32 = zero;
    let mut rcmin: f32 = zero;
    let mut rowcnd: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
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
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(12);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(13);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(14);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(15);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = cgbequb(
                n,
                n,
                kl,
                ku,
                ab,
                ldab,
                r_,
                c,
                &mut rowcnd,
                &mut colcnd,
                &mut amax,
            )?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = claqgb(n, n, kl, ku, ab, ldab, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                clascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                clascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (((2 * kl) + ku) + 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        afb[(i, j)] = ab[((i - kl), j)];

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let r_ = cgbtrf(n, n, kl, ku, afb, ldafb, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = cla_gbrpvgrw(n, kl, ku, info, ab, ldab, afb, ldafb);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = cla_gbrpvgrw(n, kl, ku, n, ab, ldab, afb, ldafb);
        r_
    };
    {
        clacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        cgbtrs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = cgbrfsx(
            trans,
            equed,
            n,
            kl,
            ku,
            nrhs,
            ab,
            ldab,
            afb,
            ldafb,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Double Precision implementation of `zgbsvxx`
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
pub fn zgbsvxx(
    fact: Fact,
    trans: Trans,
    n: i32,
    kl: i32,
    ku: i32,
    nrhs: i32,
    mut ab: &mut Fa<Complex<f64>>,
    ldab: i32,
    mut afb: &mut Fa<Complex<f64>>,
    ldafb: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut Equed,
    mut r_: &mut Fa<f64>,
    mut c: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut colequ: bool = false;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut notran: bool = false;
    let mut rowequ: bool = false;
    let mut infequ: i32 = 0;
    let mut i: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut colcnd: f64 = zero;
    let mut rcmax: f64 = zero;
    let mut rcmin: f64 = zero;
    let mut rowcnd: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    notran = (trans == Trans::NoTranspose);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = Equed::None;
        rowequ = false;
        colequ = false;
    } else {
        rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
        colequ = ((equed == Equed::Column) || (equed == Equed::Both));
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if ((!(notran) && !(trans == Trans::Transpose)) && !(trans == Trans::ConjugateTranspose))
    {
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
    } else if ((fact == Fact::Factored) && !((rowequ || colequ) || (equed == Equed::None))) {
        info = -(12);
    } else {
        if rowequ {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, r_[j]);
                    rcmax = fmax(rcmax, r_[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(13);
            } else if (n > 0) {
                rowcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                rowcnd = one;
            }
        }
        if (colequ && (info == 0)) {
            rcmin = bignum;
            rcmax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    rcmin = fmin(rcmin, c[j]);
                    rcmax = fmax(rcmax, c[j]);

                    j += st_;
                }
            }
            if (rcmin <= zero) {
                info = -(14);
            } else if (n > 0) {
                colcnd = (fmax(rcmin, smlnum) / fmin(rcmax, bignum));
            } else {
                colcnd = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(15);
            } else if (ldx < imax(1, n)) {
                info = -(16);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = zgbequb(
                n,
                n,
                kl,
                ku,
                ab,
                ldab,
                r_,
                c,
                &mut rowcnd,
                &mut colcnd,
                &mut amax,
            )?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = zlaqgb(n, n, kl, ku, ab, ldab, r_, c, rowcnd, colcnd, amax);
            }
            rowequ = ((equed == Equed::Row) || (equed == Equed::Both));
            colequ = ((equed == Equed::Column) || (equed == Equed::Both));
        }
        if !(rowequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    r_[j] = one;
                    j += st_;
                }
            }
        }
        if !(colequ) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    c[j] = one;
                    j += st_;
                }
            }
        }
    }
    if notran {
        if rowequ {
            {
                let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
                zlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    } else {
        if colequ {
            {
                let w2_ = vwin(c, 0, c.len() as i32 - 0);
                zlascl2(n, nrhs, &w2_, b, ldb);
            }
        }
    }
    if (nofact || equil) {
        {
            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
            j = lo_;
            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = ((kl + 1), (((2 * kl) + ku) + 1), 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        afb[(i, j)] = ab[((i - kl), j)];

                        i += st_;
                    }
                }

                j += st_;
            }
        }
        {
            let r_ = zgbtrf(n, n, kl, ku, afb, ldafb, ipiv)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let r_ = zla_gbrpvgrw(n, kl, ku, info, ab, ldab, afb, ldafb);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let r_ = zla_gbrpvgrw(n, kl, ku, n, ab, ldab, afb, ldafb);
        r_
    };
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zgbtrs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = zgbrfsx(
            trans,
            equed,
            n,
            kl,
            ku,
            nrhs,
            ab,
            ldab,
            afb,
            ldafb,
            ipiv,
            r_,
            c,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if (colequ && notran) {
        {
            let w2_ = vwin(c, 0, c.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    } else if (rowequ && !(notran)) {
        {
            let w2_ = vwin(r_, 0, r_.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Single Precision implementation of `sposvxx`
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
pub fn sposvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut af: &mut Fa<f32>,
    ldaf: i32,
    equed_out: &mut bool,
    mut s: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut smin: f32 = zero;
    let mut smax: f32 = zero;
    let mut scond: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = spoequb(n, a, lda, s, &mut scond, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = slaqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            slacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let r_ = spotrf(uplo, n, af, ldaf)?;
            info = r_;
        }
        if (info != 0) {
            rpvgrw = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = sla_porpvgrw(uplo, info, a, lda, af, ldaf, &mut w2_);
                vput_(work, 0, w2_n, &w2_, &w2_o);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let r_ = sla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
        vput_(work, 0, w2_n, &w2_, &w2_o);
        r_
    };
    {
        slacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        spotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (iwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let t_ = sporfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))), &w4_, &w4_o);
        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Double Precision implementation of `dposvxx`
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
pub fn dposvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut af: &mut Fa<f64>,
    ldaf: i32,
    equed_out: &mut bool,
    mut s: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut smin: f64 = zero;
    let mut smax: f64 = zero;
    let mut scond: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = dpoequb(n, a, lda, s, &mut scond, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = dlaqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            dlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let r_ = dpotrf(uplo, n, af, ldaf)?;
            info = r_;
        }
        if (info != 0) {
            rpvgrw = {
                let w2_n = (work.len() as i32 - 0).max(1);
                let mut w2_ = vwin(work, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = dla_porpvgrw(uplo, info, a, lda, af, ldaf, &mut w2_);
                vput_(work, 0, w2_n, &w2_, &w2_o);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, w2_n);
        let w2_o = w2_.clone();
        let r_ = dla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
        vput_(work, 0, w2_n, &w2_, &w2_o);
        r_
    };
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dporfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            params,
            &mut w2_,
            &mut w4_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Single Precision implementation of `cposvxx`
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
pub fn cposvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut af: &mut Fa<Complex<f32>>,
    ldaf: i32,
    equed_out: &mut bool,
    mut s: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut smin: f32 = zero;
    let mut smax: f32 = zero;
    let mut scond: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = cpoequb(n, a, lda, s, &mut scond, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = claqhe(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            clacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let r_ = cpotrf(uplo, n, af, ldaf)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let w2_n = (rwork.len() as i32 - 0).max(1);
                let mut w2_ = vwin(rwork, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = cla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
                vput_(rwork, 0, w2_n, &w2_, &w2_o);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, w2_n);
        let w2_o = w2_.clone();
        let r_ = cla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
        vput_(rwork, 0, w2_n, &w2_, &w2_o);
        r_
    };
    {
        clacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        cpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = cporfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Double Precision implementation of `zposvxx`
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
pub fn zposvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut af: &mut Fa<Complex<f64>>,
    ldaf: i32,
    equed_out: &mut bool,
    mut s: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut smin: f64 = zero;
    let mut smax: f64 = zero;
    let mut scond: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let r_ = zpoequb(n, a, lda, s, &mut scond, &mut amax)?;
            infequ = r_;
        }
        if (infequ == 0) {
            {
                equed = zlaqhe(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            zlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let r_ = zpotrf(uplo, n, af, ldaf)?;
            info = r_;
        }
        if (info > 0) {
            rpvgrw = {
                let w2_n = (rwork.len() as i32 - 0).max(1);
                let mut w2_ = vwin(rwork, 0, w2_n);
                let w2_o = w2_.clone();
                let r_ = zla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
                vput_(rwork, 0, w2_n, &w2_, &w2_o);
                r_
            };
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    rpvgrw = {
        let w2_n = (rwork.len() as i32 - 0).max(1);
        let mut w2_ = vwin(rwork, 0, w2_n);
        let w2_o = w2_.clone();
        let r_ = zla_porpvgrw(uplo, n, a, lda, af, ldaf, &mut w2_);
        vput_(rwork, 0, w2_n, &w2_, &w2_o);
        r_
    };
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = zporfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Single Precision implementation of `ssysvxx`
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
pub fn ssysvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    mut af: &mut Fa<f32>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut smin: f32 = zero;
    let mut smax: f32 = zero;
    let mut scond: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(10);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(11);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(13);
            } else if (ldx < imax(1, n)) {
                info = -(15);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = ssyequb(uplo, n, a, lda, s, &mut scond, &mut amax, &mut w2_)?;
            infequ = r_;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = slaqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            slacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = ssytrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = sla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = sla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        slacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        ssytrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (iwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(iwork, 0, i32::min(w6_n, i32::max(1, (n))));
        let w6_o = w6_.clone();
        let t_ = ssyrfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 4 * (n))), &w4_, &w4_o);
        vput_(iwork, 0, i32::min(w6_n, i32::max(1, (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            slascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Real Double Precision implementation of `dsysvxx`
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
pub fn dsysvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    mut af: &mut Fa<f64>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut smin: f64 = zero;
    let mut smax: f64 = zero;
    let mut scond: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(10);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(11);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(13);
            } else if (ldx < imax(1, n)) {
                info = -(15);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = dsyequb(uplo, n, a, lda, s, &mut scond, &mut amax, &mut w2_)?;
            infequ = r_;
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = dlaqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            dlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = dsytrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (work.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = dla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = dla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(work, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        dlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        dsytrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (work.len() as i32 - 0).max(1);
        let mut w2_ = vwin(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))));
        let w2_o = w2_.clone();
        let w4_n = (iwork.len() as i32 - 0).max(1);
        let mut w4_ = vwin(iwork, 0, i32::min(w4_n, i32::max(1, (n))));
        let w4_o = w4_.clone();
        let t_ = dsyrfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            params,
            &mut w2_,
            &mut w4_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(work, 0, i32::min(w2_n, i32::max(1, 4 * (n))), &w2_, &w2_o);
        vput_(iwork, 0, i32::min(w4_n, i32::max(1, (n))), &w4_, &w4_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            dlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Single Precision implementation of `csysvxx`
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
pub fn csysvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut af: &mut Fa<Complex<f32>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut smin: f32 = zero;
    let mut smax: f32 = zero;
    let mut scond: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(10);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(11);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(13);
            } else if (ldx < imax(1, n)) {
                info = -(15);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = csyequb(
                uplo,
                n,
                a,
                lda,
                s,
                &mut scond,
                &mut amax,
                &mut FortranArray::new(
                    &vec![zero; 3 * (n.max(1) as usize)],
                    &[3 * (n.max(1) as usize)],
                ),
            )?;
            infequ = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = claqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            clacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = csytrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (rwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = cla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = cla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        clacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        csytrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = csyrfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Double Precision implementation of `zsysvxx`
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
pub fn zsysvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut af: &mut Fa<Complex<f64>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut smin: f64 = zero;
    let mut smax: f64 = zero;
    let mut scond: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(10);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(11);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(13);
            } else if (ldx < imax(1, n)) {
                info = -(15);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = zsyequb(
                uplo,
                n,
                a,
                lda,
                s,
                &mut scond,
                &mut amax,
                &mut FortranArray::new(
                    &vec![zero; 3 * (n.max(1) as usize)],
                    &[3 * (n.max(1) as usize)],
                ),
            )?;
            infequ = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = zlaqsy(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            zlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = zsytrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (rwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = zla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = zla_syrpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zsytrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = zsyrfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Single Precision implementation of `chesvxx`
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
pub fn chesvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    mut af: &mut Fa<Complex<f32>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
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
) -> Result<(f32, f32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f32 = zero;
    let mut rpvgrw: f32 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f32 = zero;
    let mut bignum: f32 = zero;
    let mut smin: f32 = zero;
    let mut smax: f32 = zero;
    let mut scond: f32 = zero;
    let mut smlnum: f32 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = slamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = cheequb(
                uplo,
                n,
                a,
                lda,
                s,
                &mut scond,
                &mut amax,
                &mut FortranArray::new(
                    &vec![zero; 3 * (n.max(1) as usize)],
                    &[3 * (n.max(1) as usize)],
                ),
            )?;
            infequ = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = claqhe(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            clacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = chetrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (rwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = cla_herpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = cla_herpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        clacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        chetrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = cherfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            clascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}

/// Complex Double Precision implementation of `zhesvxx`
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
pub fn zhesvxx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    mut af: &mut Fa<Complex<f64>>,
    ldaf: i32,
    mut ipiv: &mut Fa<i32>,
    equed_out: &mut bool,
    mut s: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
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
) -> Result<(f64, f64, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut equed = *equed_out;
    let mut info: i32 = 0;
    let mut rcond: f64 = zero;
    let mut rpvgrw: f64 = zero;
    let mut equil: bool = false;
    let mut nofact: bool = false;
    let mut rcequ: bool = false;
    let mut infequ: i32 = 0;
    let mut j: i32 = 0;
    let mut amax: f64 = zero;
    let mut bignum: f64 = zero;
    let mut smin: f64 = zero;
    let mut smax: f64 = zero;
    let mut scond: f64 = zero;
    let mut smlnum: f64 = zero;
    info = 0;
    nofact = (fact == Fact::NotFactored);
    equil = (fact == Fact::Equilibrate);
    smlnum = dlamch(MachineParam::SafeMin);
    bignum = (one / smlnum);
    if (nofact || equil) {
        equed = false;
        rcequ = false;
    } else {
        rcequ = equed;
    }
    rpvgrw = zero;
    if ((!(nofact) && !(equil)) && !(fact == Fact::Factored)) {
        info = -(1);
    } else if (!(uplo == Uplo::Upper) && !(uplo == Uplo::Lower)) {
        info = -(2);
    } else if (n < 0) {
        info = -(3);
    } else if (nrhs < 0) {
        info = -(4);
    } else if (lda < imax(1, n)) {
        info = -(6);
    } else if (ldaf < imax(1, n)) {
        info = -(8);
    } else if ((fact == Fact::Factored) && !(rcequ || !equed)) {
        info = -(9);
    } else {
        if rcequ {
            smin = bignum;
            smax = zero;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    smin = fmin(smin, s[j]);
                    smax = fmax(smax, s[j]);

                    j += st_;
                }
            }
            if (smin <= zero) {
                info = -(10);
            } else if (n > 0) {
                scond = (fmax(smin, smlnum) / fmin(smax, bignum));
            } else {
                scond = one;
            }
        }
        if (info == 0) {
            if (ldb < imax(1, n)) {
                info = -(12);
            } else if (ldx < imax(1, n)) {
                info = -(14);
            }
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            *equed_out = equed;
            return Ok((rcond, rpvgrw, info));
        }
    }
    if equil {
        {
            let w2_n = (work.len() as i32 - 0).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = zheequb(
                uplo,
                n,
                a,
                lda,
                s,
                &mut scond,
                &mut amax,
                &mut FortranArray::new(
                    &vec![zero; 3 * (n.max(1) as usize)],
                    &[3 * (n.max(1) as usize)],
                ),
            )?;
            infequ = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (infequ == 0) {
            {
                equed = zlaqhe(uplo, n, a, lda, s, scond, amax);
            }
            rcequ = equed;
        }
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, b, ldb);
        }
    }
    if (nofact || equil) {
        {
            zlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        }
        {
            let w2_n = (5 * imax(1, n)).max(1);
            let mut w2_ = vwin(work, 0, w2_n);
            let w2_o = w2_.clone();
            let r_ = zhetrf(uplo, n, af, ldaf, ipiv, &mut w2_)?;
            info = r_;
            vput_(work, 0, w2_n, &w2_, &w2_o);
        }
        if (info > 0) {
            if (n > 0) {
                rpvgrw = {
                    let w2_n = (rwork.len() as i32 - 0).max(1);
                    let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
                    let w2_o = w2_.clone();
                    let r_ = zla_herpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
                    vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
                    r_
                };
            }
            {
                *equed_out = equed;
                return Ok((rcond, rpvgrw, info));
            }
        }
    }
    if (n > 0) {
        rpvgrw = {
            let w2_n = (rwork.len() as i32 - 0).max(1);
            let mut w2_ = vwin(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))));
            let w2_o = w2_.clone();
            let r_ = zla_herpvgrw(uplo, n, info, a, lda, af, ldaf, ipiv, &mut w2_);
            vput_(rwork, 0, i32::min(w2_n, i32::max(1, 2 * (n))), &w2_, &w2_o);
            r_
        };
    }
    {
        zlacpy(None, n, nrhs, b, ldb, x, ldx);
    }
    {
        zhetrs(uplo, n, nrhs, af, ldaf, ipiv, x, ldx)?;
        info = 0;
    }
    {
        let w2_n = (params.len() as i32 - 0).max(1);
        let mut w2_ = vwin(params, 0, w2_n);
        let w2_o = w2_.clone();
        let w4_n = (work.len() as i32 - 0).max(1);
        let mut w4_ = vwin(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))));
        let w4_o = w4_.clone();
        let w6_n = (rwork.len() as i32 - 0).max(1);
        let mut w6_ = vwin(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))));
        let w6_o = w6_.clone();
        let t_ = zherfsx(
            uplo,
            equed,
            n,
            nrhs,
            a,
            lda,
            af,
            ldaf,
            ipiv,
            s,
            b,
            ldb,
            x,
            ldx,
            berr,
            n_err_bnds,
            err_bnds_norm,
            err_bnds_comp,
            nparams,
            &mut w2_,
            &mut w4_,
            &mut w6_,
        )?;
        rcond = t_.0;
        info = t_.1;
        vput_(params, 0, w2_n, &w2_, &w2_o);
        vput_(work, 0, i32::min(w4_n, i32::max(1, 2 * (n))), &w4_, &w4_o);
        vput_(rwork, 0, i32::min(w6_n, i32::max(1, 2 * (n))), &w6_, &w6_o);
    }
    if rcequ {
        {
            let w2_ = vwin(s, 0, s.len() as i32 - 0);
            zlascl2(n, nrhs, &w2_, x, ldx);
        }
    }
    {
        *equed_out = equed;
        return Ok((rcond, rpvgrw, info));
    }

    *equed_out = equed;
    Ok((rcond, rpvgrw, info))
}
