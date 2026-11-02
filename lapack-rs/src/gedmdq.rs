//! Dynamic mode decomposition of a snapshot sequence with QR compression: `gedmdq`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the Dynamic Mode Decomposition (DMD) of a data matrix `F` whose columns are the snapshot sequence: the matrix is first compressed by a QR factorization, `gedmd` is applied to the resulting `min(m, n)`-by-`n - 1` snapshot pair, and the Ritz vectors are lifted back to the full space.
//!
//! # Arguments
//! `jobs`, `jobz`, `jobr`, `jobq`, `jobt`, `jobf` are the reference option characters (kept as `char`); `whtsvd` selects the SVD routine used by `gedmd`; `work`/`zwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends (use the `*_work_size` functions for the minimal and optimal sizes).
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((k, info))`: the numerical rank used and the status code.
//!
//! The `*_work_size` functions return the reference's workspace-query results, laid out as for `gedmd`. For `whtsvd = 4` in the complex routines the optimal `lzwork` is based on the minimal `gejsv` workspace.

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
use crate::gedmd::{
    cgedmd, cgedmd_work_size, dgedmd, dgedmd_work_size, sgedmd, sgedmd_work_size, zgedmd,
    zgedmd_work_size,
};
use crate::geqrf::{
    cgeqrf, cgeqrf_work_size, dgeqrf, dgeqrf_work_size, sgeqrf, sgeqrf_work_size, zgeqrf,
    zgeqrf_work_size,
};
use crate::helpers::win::{mput_, mview, mwin, orm_query, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;
use crate::orgqr::{
    cungqr, cungqr_work_size, dorgqr, dorgqr_work_size, sorgqr, sorgqr_work_size, zungqr,
    zungqr_work_size,
};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};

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

/// Real Single Precision implementation of `sgedmdq`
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
pub fn sgedmdq_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldf: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    ldz: i32,
    ldb: i32,
    ldv: i32,
    lds: i32,
) -> Result<(i32, f32, f32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut f_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let f = &mut f_s;
    let mut x_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut reig_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let reig = &mut reig_s;
    let mut imeig_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let imeig = &mut imeig_s;
    let mut z_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut v_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut s_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut minmn: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(22);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(25);
    } else if (ldv < (n - 1)) {
        info = -(27);
    } else if (lds < (n - 1)) {
        info = -(29);
    }
    if (wntvec || wntvcf) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        mlwqr = imax(1, n);
        mlwork = (imin(m, n) + mlwqr);
        if lquery {
            {
                let q_ = sgeqrf_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi(rdummy[1_i32]);
            olwork = (imin(m, n) + olwqr);
        }
        if wntvl {
            {
                let (i_, w1_, w2_) = sgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, w1_, w2_) = sgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        }
        mlwdmd = toi(work[1_i32]);
        mlwork = imax(mlwork, (minmn + mlwdmd));
        iminwr = iwork[1_i32];
        if lquery {
            olwdmd = toi(work[2_i32]);
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("SORMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwmqr));
            }
        }
        if wantq {
            mlwgqr = n;
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwgqr));
            if lquery {
                {
                    let q_ = sorgqr_work_size(m, minmn, minmn);
                    work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwgqr));
            }
        }
        iminwr = imax(1, iminwr);
        mlwork = imax(2, mlwork);
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(31);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(33);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    {
        let w2_n = (lwork - minmn).max(1);
        let mut w2_ = vwin(work, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        sgeqrf(m, n, f, ldf, work, &mut w2_)?;
        info1 = 0;
        vput_(work, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        slaset(Some(Uplo::Lower), minmn, (n - 1), zero, zero, x, ldx);
    }
    {
        slacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        slacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                slaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    zero,
                    zero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = sgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = sgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    slaset(
                        None,
                        (m - minmn),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            sormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            slacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    slaset(
                        None,
                        (m - n),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            sormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            slaset(None, minmn, n, zero, zero, y, ldy);
        }
        {
            slacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            sorgqr(m, minmn, minmn, f, ldf, work, &mut w2_)?;
            info1 = 0;
            vput_(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], work[2_i32]))
}

/// Real Single Precision implementation of `sgedmdq`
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
pub fn sgedmdq(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut f: &mut Fa<f32>,
    ldf: i32,
    mut x: &mut Fa<f32>,
    ldx: i32,
    mut y: &mut Fa<f32>,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    mut reig: &mut Fa<f32>,
    mut imeig: &mut Fa<f32>,
    mut z: &mut Fa<f32>,
    ldz: i32,
    mut res: &mut Fa<f32>,
    mut b: &mut Fa<f32>,
    ldb: i32,
    mut v: &mut Fa<f32>,
    ldv: i32,
    mut s: &mut Fa<f32>,
    lds: i32,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut minmn: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    let mut rdummy_s: Fa<f32> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(22);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(25);
    } else if (ldv < (n - 1)) {
        info = -(27);
    } else if (lds < (n - 1)) {
        info = -(29);
    }
    if (wntvec || wntvcf) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlwqr = imax(1, n);
        mlwork = (imin(m, n) + mlwqr);
        if lquery {
            {
                let q_ = sgeqrf_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi(rdummy[1_i32]);
            olwork = (imin(m, n) + olwqr);
        }
        if wntvl {
            {
                let (i_, w1_, w2_) = sgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, w1_, w2_) = sgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        }
        mlwdmd = toi(work[1_i32]);
        mlwork = imax(mlwork, (minmn + mlwdmd));
        iminwr = iwork[1_i32];
        if lquery {
            olwdmd = toi(work[2_i32]);
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("SORMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwmqr));
            }
        }
        if wantq {
            mlwgqr = n;
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwgqr));
            if lquery {
                {
                    let q_ = sorgqr_work_size(m, minmn, minmn);
                    work.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwgqr));
            }
        }
        iminwr = imax(1, iminwr);
        mlwork = imax(2, mlwork);
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(31);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(33);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((k, info));
        }
    }
    {
        let w2_n = (lwork - minmn).max(1);
        let mut w2_ = vwin(work, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        sgeqrf(m, n, f, ldf, work, &mut w2_)?;
        info1 = 0;
        vput_(work, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        slaset(Some(Uplo::Lower), minmn, (n - 1), zero, zero, x, ldx);
    }
    {
        slacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        slacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                slaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    zero,
                    zero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = sgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = sgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((k, info));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    slaset(
                        None,
                        (m - minmn),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            sormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            slacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    slaset(
                        None,
                        (m - n),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            sormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            slaset(None, minmn, n, zero, zero, y, ldy);
        }
        {
            slacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            sorgqr(m, minmn, minmn, f, ldf, work, &mut w2_)?;
            info1 = 0;
            vput_(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Real Double Precision implementation of `dgedmdq`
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
pub fn dgedmdq_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldf: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    ldz: i32,
    ldb: i32,
    ldv: i32,
    lds: i32,
) -> Result<(i32, f64, f64)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut f_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let f = &mut f_s;
    let mut x_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut reig_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let reig = &mut reig_s;
    let mut imeig_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let imeig = &mut imeig_s;
    let mut z_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut v_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut s_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut minmn: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(22);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(25);
    } else if (ldv < (n - 1)) {
        info = -(27);
    } else if (lds < (n - 1)) {
        info = -(29);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
            }
        }
        mlwqr = imax(1, n);
        mlwork = (minmn + mlwqr);
        if lquery {
            {
                let q_ = dgeqrf_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi(rdummy[1_i32]);
            olwork = (imin(m, n) + olwqr);
        }
        if wntvl {
            {
                let (i_, w1_, w2_) = dgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, w1_, w2_) = dgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        }
        mlwdmd = toi(work[1_i32]);
        mlwork = imax(mlwork, (minmn + mlwdmd));
        iminwr = iwork[1_i32];
        if lquery {
            olwdmd = toi(work[2_i32]);
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwmqr));
            }
        }
        if wantq {
            mlwgqr = n;
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwgqr));
            if lquery {
                {
                    let q_ = dorgqr_work_size(m, minmn, minmn);
                    work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwgqr));
            }
        }
        iminwr = imax(1, iminwr);
        mlwork = imax(2, mlwork);
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(31);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(33);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    }
    {
        let w2_n = (lwork - minmn).max(1);
        let mut w2_ = vwin(work, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        dgeqrf(m, n, f, ldf, work, &mut w2_)?;
        info1 = 0;
        vput_(work, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        dlaset(Some(Uplo::Lower), minmn, (n - 1), zero, zero, x, ldx);
    }
    {
        dlacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        dlacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                dlaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    zero,
                    zero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = dgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = dgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - minmn),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            dormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            dlacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - n),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            dormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            dlaset(None, minmn, n, zero, zero, y, ldy);
        }
        {
            dlacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            dorgqr(m, minmn, minmn, f, ldf, work, &mut w2_)?;
            info1 = 0;
            vput_(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((iwork[1_i32], work[1_i32], work[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], work[2_i32]))
}

/// Real Double Precision implementation of `dgedmdq`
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
pub fn dgedmdq(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut f: &mut Fa<f64>,
    ldf: i32,
    mut x: &mut Fa<f64>,
    ldx: i32,
    mut y: &mut Fa<f64>,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    mut reig: &mut Fa<f64>,
    mut imeig: &mut Fa<f64>,
    mut z: &mut Fa<f64>,
    ldz: i32,
    mut res: &mut Fa<f64>,
    mut b: &mut Fa<f64>,
    ldb: i32,
    mut v: &mut Fa<f64>,
    ldv: i32,
    mut s: &mut Fa<f64>,
    lds: i32,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut minmn: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    let mut rdummy_s: Fa<f64> = FortranArray::new(&vec![zero; (2) as usize], &[(2) as usize]);
    let rdummy = &mut rdummy_s;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(22);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(25);
    } else if (ldv < (n - 1)) {
        info = -(27);
    } else if (lds < (n - 1)) {
        info = -(29);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlwqr = imax(1, n);
        mlwork = (minmn + mlwqr);
        if lquery {
            {
                let q_ = dgeqrf_work_size(m, n);
                rdummy.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi(rdummy[1_i32]);
            olwork = (imin(m, n) + olwqr);
        }
        if wntvl {
            {
                let (i_, w1_, w2_) = dgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, w1_, w2_) = dgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = w1_;
                work[2_i32] = w2_;
                info1 = 0;
            }
        }
        mlwdmd = toi(work[1_i32]);
        mlwork = imax(mlwork, (minmn + mlwdmd));
        iminwr = iwork[1_i32];
        if lquery {
            olwdmd = toi(work[2_i32]);
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("DORMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwmqr));
            }
        }
        if wantq {
            mlwgqr = n;
            mlwork = imax(mlwork, (((minmn + n) - 1) + mlwgqr));
            if lquery {
                {
                    let q_ = dorgqr_work_size(m, minmn, minmn);
                    work.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi(work[1_i32]);
                olwork = imax(olwork, (((minmn + n) - 1) + olwgqr));
            }
        }
        iminwr = imax(1, iminwr);
        mlwork = imax(2, mlwork);
        if ((lwork < mlwork) && (!(lquery))) {
            info = -(31);
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(33);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        work[1_i32] = fr(mlwork);
        work[2_i32] = fr(olwork);
        {
            return Ok((k, info));
        }
    }
    {
        let w2_n = (lwork - minmn).max(1);
        let mut w2_ = vwin(work, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        dgeqrf(m, n, f, ldf, work, &mut w2_)?;
        info1 = 0;
        vput_(work, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        dlaset(Some(Uplo::Lower), minmn, (n - 1), zero, zero, x, ldx);
    }
    {
        dlacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        dlacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                dlaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    zero,
                    zero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = dgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(reig, 0, w6_n);
            let w6_o = w6_.clone();
            let w8_n = (n - 1).max(1);
            let mut w8_ = vwin(imeig, 0, w8_n);
            let w8_o = w8_.clone();
            let (w10_ld, w10_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w10_ = mwin(z, 0, w10_ld, w10_c);
            let w10_o = w10_.clone();
            let w12_n = (n - 1).max(1);
            let mut w12_ = vwin(res, 0, w12_n);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w14_ = mwin(b, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w16_ = mwin(v, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let (w18_ld, w18_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w18_ = mwin(s, 0, w18_ld, w18_c);
            let w18_o = w18_.clone();
            let w20_n = (lwork - minmn).max(1);
            let mut w20_ = vwin(work, ((minmn + 1) - 1), w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = dgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                &mut w10_,
                ldz,
                &mut w12_,
                &mut w14_,
                ldb,
                &mut w16_,
                ldv,
                &mut w18_,
                lds,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(reig, 0, w6_n, &w6_, &w6_o);
            vput_(imeig, 0, w8_n, &w8_, &w8_o);
            mput_(z, 0, w10_ld, w10_c, &w10_, &w10_o);
            vput_(res, 0, w12_n, &w12_, &w12_o);
            mput_(b, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(v, 0, w16_ld, w16_c, &w16_, &w16_o);
            mput_(s, 0, w18_ld, w18_c, &w18_, &w18_o);
            vput_(work, ((minmn + 1) - 1), w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((k, info));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - minmn),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            dormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            dlacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    dlaset(
                        None,
                        (m - n),
                        k,
                        zero,
                        zero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(work, ((minmn + n) - 1), w2_n);
            let w2_o = w2_.clone();
            dormqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                work,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(work, ((minmn + n) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            dlaset(None, minmn, n, zero, zero, y, ldy);
        }
        {
            dlacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lwork - ((minmn + n) - 1)).max(1);
            let mut w2_ = vwin(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            dorgqr(m, minmn, minmn, f, ldf, work, &mut w2_)?;
            info1 = 0;
            vput_(
                work,
                ((minmn + n) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Complex Single Precision implementation of `cgedmdq`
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
pub fn cgedmdq_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldf: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    ldz: i32,
    ldb: i32,
    ldv: i32,
    lds: i32,
) -> Result<(i32, f32, Complex<f32>, Complex<f32>)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut f_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let f = &mut f_s;
    let mut x_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut eigs_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 2], &[2]);
    let eigs = &mut eigs_s;
    let mut z_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut v_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut s_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut zwork_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 2], &[2]);
    let zwork = &mut zwork_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lzwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut minmn: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    lzwork = -1;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(21);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(24);
    } else if (ldv < (n - 1)) {
        info = -(26);
    } else if (lds < (n - 1)) {
        info = -(28);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        mlrwrk = 2;
        mlwork = 2;
        olwork = 2;
        iminwr = 1;
        mlwqr = imax(1, n);
        mlwork = imax(mlwork, (minmn + mlwqr));
        if lquery {
            {
                let q_ = cgeqrf_work_size(m, n);
                zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, (minmn + olwqr));
        }
        if wntvl {
            {
                let (i_, rw_, z1_, z2_) = cgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, rw_, z1_, z2_) = cgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        }
        mlwdmd = toi((zwork[1_i32]).real_part());
        mlwork = imax(mlwork, (minmn + mlwdmd));
        mlrwrk = imax(mlrwrk, toi(work[1_i32]));
        iminwr = imax(iminwr, iwork[1_i32]);
        if lquery {
            olwdmd = toi((zwork[2_i32]).real_part());
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwmqr));
            }
        }
        if wantq {
            mlwgqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwgqr));
            if lquery {
                {
                    let q_ = cungqr_work_size(m, minmn, minmn);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwgqr));
            }
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(34);
        }
        if ((lwork < mlrwrk) && (!(lquery))) {
            info = -(32);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(30);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        zwork[1_i32] = T::new(fr(mlwork), zero);
        zwork[2_i32] = T::new(fr(olwork), zero);
        work[1_i32] = fr(mlrwrk);
        work[2_i32] = fr(mlrwrk);
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    {
        let w2_n = (lzwork - minmn).max(1);
        let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        cgeqrf(m, n, f, ldf, zwork, &mut w2_)?;
        info1 = 0;
        vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        claset(Some(Uplo::Lower), minmn, (n - 1), czero, czero, x, ldx);
    }
    {
        clacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        clacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                claset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    czero,
                    czero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = cgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = cgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    claset(
                        None,
                        (m - minmn),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            cunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            clacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    claset(
                        None,
                        (m - n),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            cunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            claset(None, minmn, n, czero, czero, y, ldy);
        }
        {
            clacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            cungqr(m, minmn, minmn, f, ldf, zwork, &mut w2_)?;
            info1 = 0;
            vput_(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]))
}

/// Complex Single Precision implementation of `cgedmdq`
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
pub fn cgedmdq(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut f: &mut Fa<Complex<f32>>,
    ldf: i32,
    mut x: &mut Fa<Complex<f32>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f32>>,
    ldy: i32,
    nrnk: i32,
    tol: f32,
    mut eigs: &mut Fa<Complex<f32>>,
    mut z: &mut Fa<Complex<f32>>,
    ldz: i32,
    mut res: &mut Fa<f32>,
    mut b: &mut Fa<Complex<f32>>,
    ldb: i32,
    mut v: &mut Fa<Complex<f32>>,
    ldv: i32,
    mut s: &mut Fa<Complex<f32>>,
    lds: i32,
    mut zwork: &mut Fa<Complex<f32>>,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lzwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut minmn: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    lzwork = zwork.len() as i32;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = ((lwork == -(1)) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(21);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(24);
    } else if (ldv < (n - 1)) {
        info = -(26);
    } else if (lds < (n - 1)) {
        info = -(28);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlrwrk = 2;
        mlwork = 2;
        olwork = 2;
        iminwr = 1;
        mlwqr = imax(1, n);
        mlwork = imax(mlwork, (minmn + mlwqr));
        if lquery {
            {
                let q_ = cgeqrf_work_size(m, n);
                zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, (minmn + olwqr));
        }
        if wntvl {
            {
                let (i_, rw_, z1_, z2_) = cgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, rw_, z1_, z2_) = cgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        }
        mlwdmd = toi((zwork[1_i32]).real_part());
        mlwork = imax(mlwork, (minmn + mlwdmd));
        mlrwrk = imax(mlrwrk, toi(work[1_i32]));
        iminwr = imax(iminwr, iwork[1_i32]);
        if lquery {
            olwdmd = toi((zwork[2_i32]).real_part());
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("CUNMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwmqr));
            }
        }
        if wantq {
            mlwgqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwgqr));
            if lquery {
                {
                    let q_ = cungqr_work_size(m, minmn, minmn);
                    zwork.get_data_mut()[0] = T::from_real(sroundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwgqr));
            }
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(34);
        }
        if ((lwork < mlrwrk) && (!(lquery))) {
            info = -(32);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(30);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        zwork[1_i32] = T::new(fr(mlwork), zero);
        zwork[2_i32] = T::new(fr(olwork), zero);
        work[1_i32] = fr(mlrwrk);
        work[2_i32] = fr(mlrwrk);
        {
            return Ok((k, info));
        }
    }
    {
        let w2_n = (lzwork - minmn).max(1);
        let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        cgeqrf(m, n, f, ldf, zwork, &mut w2_)?;
        info1 = 0;
        vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        claset(Some(Uplo::Lower), minmn, (n - 1), czero, czero, x, ldx);
    }
    {
        clacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        clacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                claset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    czero,
                    czero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = cgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = cgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((k, info));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    claset(
                        None,
                        (m - minmn),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            cunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            clacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    claset(
                        None,
                        (m - n),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            cunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            claset(None, minmn, n, czero, czero, y, ldy);
        }
        {
            clacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            cungqr(m, minmn, minmn, f, ldf, zwork, &mut w2_)?;
            info1 = 0;
            vput_(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}

/// Complex Double Precision implementation of `zgedmdq`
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
pub fn zgedmdq_work_size(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    ldf: i32,
    ldx: i32,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    ldz: i32,
    ldb: i32,
    ldv: i32,
    lds: i32,
) -> Result<(i32, f64, Complex<f64>, Complex<f64>)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut f_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let f = &mut f_s;
    let mut x_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let x = &mut x_s;
    let mut y_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let y = &mut y_s;
    let mut eigs_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 2], &[2]);
    let eigs = &mut eigs_s;
    let mut z_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let z = &mut z_s;
    let mut res_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let res = &mut res_s;
    let mut b_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let b = &mut b_s;
    let mut v_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let v = &mut v_s;
    let mut s_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let s = &mut s_s;
    let mut zwork_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 2], &[2]);
    let zwork = &mut zwork_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 2], &[2]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 2], &[2]);
    let iwork = &mut iwork_s;
    let mut lzwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut minmn: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    lzwork = -1;
    lwork = -1;
    liwork = -1;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = (((lzwork == -(1)) || (lwork == -(1))) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(21);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(24);
    } else if (ldv < (n - 1)) {
        info = -(26);
    } else if (lds < (n - 1)) {
        info = -(28);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
            }
        }
        mlrwrk = 2;
        mlwork = 2;
        olwork = 2;
        iminwr = 1;
        mlwqr = imax(1, n);
        mlwork = imax(mlwork, (minmn + mlwqr));
        if lquery {
            {
                let q_ = zgeqrf_work_size(m, n);
                zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, (minmn + olwqr));
        }
        if wntvl {
            {
                let (i_, rw_, z1_, z2_) = zgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, rw_, z1_, z2_) = zgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        }
        mlwdmd = toi((zwork[1_i32]).real_part());
        mlwork = imax(mlwork, (minmn + mlwdmd));
        mlrwrk = imax(mlrwrk, toi(work[1_i32]));
        iminwr = imax(iminwr, iwork[1_i32]);
        if lquery {
            olwdmd = toi((zwork[2_i32]).real_part());
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("ZUNMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwmqr));
            }
        }
        if wantq {
            mlwgqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwgqr));
            if lquery {
                {
                    let q_ = zungqr_work_size(m, minmn, minmn);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwgqr));
            }
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(34);
        }
        if ((lwork < mlrwrk) && (!(lquery))) {
            info = -(32);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(30);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        zwork[1_i32] = T::from_real(fr(mlwork));
        zwork[2_i32] = T::from_real(fr(olwork));
        work[1_i32] = fr(mlrwrk);
        work[2_i32] = fr(mlrwrk);
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    }
    {
        let w2_n = (lzwork - minmn).max(1);
        let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        zgeqrf(m, n, f, ldf, zwork, &mut w2_)?;
        info1 = 0;
        vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        zlaset(Some(Uplo::Lower), minmn, (n - 1), czero, czero, x, ldx);
    }
    {
        zlacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        zlacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                zlaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    czero,
                    czero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = zgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = zgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    zlaset(
                        None,
                        (m - minmn),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            zunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            zlacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    zlaset(
                        None,
                        (m - n),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            zunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            zlaset(None, minmn, n, czero, czero, y, ldy);
        }
        {
            zlacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            zungqr(m, minmn, minmn, f, ldf, zwork, &mut w2_)?;
            info1 = 0;
            vput_(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]));
    }

    Ok((iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32]))
}

/// Complex Double Precision implementation of `zgedmdq`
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
pub fn zgedmdq(
    jobs: char,
    jobz: char,
    jobr: char,
    jobq: char,
    jobt: char,
    jobf: char,
    whtsvd: i32,
    m: i32,
    n: i32,
    mut f: &mut Fa<Complex<f64>>,
    ldf: i32,
    mut x: &mut Fa<Complex<f64>>,
    ldx: i32,
    mut y: &mut Fa<Complex<f64>>,
    ldy: i32,
    nrnk: i32,
    tol: f64,
    mut eigs: &mut Fa<Complex<f64>>,
    mut z: &mut Fa<Complex<f64>>,
    ldz: i32,
    mut res: &mut Fa<f64>,
    mut b: &mut Fa<Complex<f64>>,
    ldb: i32,
    mut v: &mut Fa<Complex<f64>>,
    ldv: i32,
    mut s: &mut Fa<Complex<f64>>,
    lds: i32,
    mut zwork: &mut Fa<Complex<f64>>,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut lzwork: i32 = 0;
    let mut lwork: i32 = 0;
    let mut liwork: i32 = 0;
    let mut info: i32 = 0;
    let mut k: i32 = 0;
    let mut iminwr: i32 = 0;
    let mut info1: i32 = 0;
    let mut minmn: i32 = 0;
    let mut mlrwrk: i32 = 0;
    let mut mlwdmd: i32 = 0;
    let mut mlwgqr: i32 = 0;
    let mut mlwmqr: i32 = 0;
    let mut mlwork: i32 = 0;
    let mut mlwqr: i32 = 0;
    let mut olwdmd: i32 = 0;
    let mut olwgqr: i32 = 0;
    let mut olwmqr: i32 = 0;
    let mut olwork: i32 = 0;
    let mut olwqr: i32 = 0;
    let mut lquery: bool = false;
    let mut sccolx: bool = false;
    let mut sccoly: bool = false;
    let mut wantq: bool = false;
    let mut wnttrf: bool = false;
    let mut wntres: bool = false;
    let mut wntvec: bool = false;
    let mut wntvcf: bool = false;
    let mut wntvcq: bool = false;
    let mut wntref: bool = false;
    let mut wntex: bool = false;
    let mut wntvl: bool = false;
    lzwork = zwork.len() as i32;
    lwork = work.len() as i32;
    liwork = iwork.len() as i32;
    wntres = lsame(jobr, 'R');
    sccolx = (lsame(jobs, 'S') || lsame(jobs, 'C'));
    sccoly = lsame(jobs, 'Y');
    wntvec = lsame(jobz, 'V');
    wntvcf = lsame(jobz, 'F');
    wntvcq = lsame(jobz, 'Q');
    wntref = lsame(jobf, 'R');
    wntex = lsame(jobf, 'E');
    wantq = lsame(jobq, 'Q');
    wnttrf = lsame(jobt, 'R');
    minmn = imin(m, n);
    info = 0;
    lquery = (((lzwork == -(1)) || (lwork == -(1))) || (liwork == -(1)));
    if !((sccolx || sccoly) || lsame(jobs, 'N')) {
        info = -(1);
    } else if !(((wntvec || wntvcf) || wntvcq) || lsame(jobz, 'N')) {
        info = -(2);
    } else if (!(wntres || lsame(jobr, 'N')) || (wntres && lsame(jobz, 'N'))) {
        info = -(3);
    } else if !(wantq || lsame(jobq, 'N')) {
        info = -(4);
    } else if !(wnttrf || lsame(jobt, 'N')) {
        info = -(5);
    } else if !((wntref || wntex) || lsame(jobf, 'N')) {
        info = -(6);
    } else if !((((whtsvd == 1) || (whtsvd == 2)) || (whtsvd == 3)) || (whtsvd == 4)) {
        info = -(7);
    } else if (m < 0) {
        info = -(8);
    } else if ((n < 0) || (n > (m + 1))) {
        info = -(9);
    } else if (ldf < m) {
        info = -(11);
    } else if (ldx < minmn) {
        info = -(13);
    } else if (ldy < minmn) {
        info = -(15);
    } else if !(((nrnk == -(2)) || (nrnk == -(1))) || ((nrnk >= 1) && (nrnk <= n))) {
        info = -(16);
    } else if ((tol < zero) || (tol >= one)) {
        info = -(17);
    } else if (ldz < m) {
        info = -(21);
    } else if ((wntref || wntex) && (ldb < minmn)) {
        info = -(24);
    } else if (ldv < (n - 1)) {
        info = -(26);
    } else if (lds < (n - 1)) {
        info = -(28);
    }
    if ((wntvec || wntvcf) || wntvcq) {
        wntvl = true;
    } else {
        wntvl = false;
    }
    if (info == 0) {
        if ((n == 0) || (n == 1)) {
            if lquery {
                iwork[1_i32] = 1;
                zwork[1_i32] = T::from_real(fr(2));
                zwork[2_i32] = T::from_real(fr(2));
                work[1_i32] = fr(2);
                work[2_i32] = fr(2);
            } else {
                k = 0;
            }
            info = 1;
            {
                return Ok((k, info));
            }
        }
        mlrwrk = 2;
        mlwork = 2;
        olwork = 2;
        iminwr = 1;
        mlwqr = imax(1, n);
        mlwork = imax(mlwork, (minmn + mlwqr));
        if lquery {
            {
                let q_ = zgeqrf_work_size(m, n);
                zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                info1 = 0;
            }
            olwqr = toi((zwork[1_i32]).real_part());
            olwork = imax(olwork, (minmn + olwqr));
        }
        if wntvl {
            {
                let (i_, rw_, z1_, z2_) = zgedmd_work_size(
                    jobs,
                    'V',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        } else {
            {
                let (i_, rw_, z1_, z2_) = zgedmd_work_size(
                    jobs,
                    'N',
                    jobr,
                    jobf,
                    whtsvd,
                    minmn,
                    (n - 1),
                    ldx,
                    ldy,
                    nrnk,
                    tol,
                    ldz,
                    ldb,
                    ldv,
                    lds,
                )?;
                iwork[1_i32] = i_;
                work[1_i32] = rw_;
                work[2_i32] = rw_;
                zwork[1_i32] = z1_;
                zwork[2_i32] = z2_;
                info1 = 0;
            }
        }
        mlwdmd = toi((zwork[1_i32]).real_part());
        mlwork = imax(mlwork, (minmn + mlwdmd));
        mlrwrk = imax(mlrwrk, toi(work[1_i32]));
        iminwr = imax(iminwr, iwork[1_i32]);
        if lquery {
            olwdmd = toi((zwork[2_i32]).real_part());
            olwork = imax(olwork, (minmn + olwdmd));
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwmqr));
            if lquery {
                {
                    let q_ = orm_query("ZUNMQR", Side::Left, Trans::NoTranspose, m, n, minmn);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwmqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwmqr));
            }
        }
        if wantq {
            mlwgqr = imax(1, n);
            mlwork = imax(mlwork, (minmn + mlwgqr));
            if lquery {
                {
                    let q_ = zungqr_work_size(m, minmn, minmn);
                    zwork.get_data_mut()[0] = T::from_real(droundup_lwork(q_));
                    info1 = 0;
                }
                olwgqr = toi((zwork[1_i32]).real_part());
                olwork = imax(olwork, (minmn + olwgqr));
            }
        }
        if ((liwork < iminwr) && (!(lquery))) {
            info = -(34);
        }
        if ((lwork < mlrwrk) && (!(lquery))) {
            info = -(32);
        }
        if ((lzwork < mlwork) && (!(lquery))) {
            info = -(30);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((k, info));
        }
    } else if lquery {
        iwork[1_i32] = iminwr;
        zwork[1_i32] = T::from_real(fr(mlwork));
        zwork[2_i32] = T::from_real(fr(olwork));
        work[1_i32] = fr(mlrwrk);
        work[2_i32] = fr(mlrwrk);
        {
            return Ok((k, info));
        }
    }
    {
        let w2_n = (lzwork - minmn).max(1);
        let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
        let w2_o = w2_.clone();
        zgeqrf(m, n, f, ldf, zwork, &mut w2_)?;
        info1 = 0;
        vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
    }
    {
        zlaset(Some(Uplo::Lower), minmn, (n - 1), czero, czero, x, ldx);
    }
    {
        zlacpy(Some(Uplo::Upper), minmn, (n - 1), f, ldf, x, ldx);
    }
    {
        let w2_ld = (ldf).max(1);
        let ow2_ = (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32));
        let lw2_ = w2_ld;
        let cw2_ = i32::min(
            ((f.len() as i32 - (1 - 1 + (2 - 1) * (f.get_shape()[0] as i32))).max(1) + w2_ld - 1)
                / w2_ld,
            i32::max(1, (n - 1)),
        );

        zlacpy(
            None,
            minmn,
            (n - 1),
            &mview(f.get_data(), ow2_, lw2_, cw2_),
            ldf,
            y,
            ldy,
        );
    }
    if (m >= 3) {
        {
            let (w2_ld, w2_c) = (
                (ldy).max(1),
                (((y.len() as i32 - (3 - 1 + (1 - 1) * (y.get_shape()[0] as i32))).max(1)
                    + (ldy).max(1)
                    - 1)
                    / (ldy).max(1))
                .max(1),
            );

            {
                let (o0_, l0_, c0_) = (
                    ((3 - 1 + (1 - 1) * (y.get_shape()[0] as i32)).max(0) as usize)
                        .min(y.get_data().len()),
                    (w2_ld) as usize,
                    (i32::min(w2_c, i32::max(1, (n - 2)))) as usize,
                );
                zlaset(
                    Some(Uplo::Lower),
                    (minmn - 2),
                    (n - 2),
                    czero,
                    czero,
                    &mut MatMut::new(&mut y.get_data_mut()[o0_..], l0_, l0_, c0_),
                    ldy,
                );
            }
        }
    }
    if wntvl {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = zgedmd(
                jobs,
                'V',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    } else {
        {
            let (w2_ld, w2_c) = (
                (ldx).max(1),
                (((x.len() as i32 - 0).max(1) + (ldx).max(1) - 1) / (ldx).max(1)).max(1),
            );
            let mut w2_ = mwin(x, 0, w2_ld, w2_c);
            let w2_o = w2_.clone();
            let (w4_ld, w4_c) = (
                (ldy).max(1),
                (((y.len() as i32 - 0).max(1) + (ldy).max(1) - 1) / (ldy).max(1)).max(1),
            );
            let mut w4_ = mwin(y, 0, w4_ld, w4_c);
            let w4_o = w4_.clone();
            let w6_n = (n - 1).max(1);
            let mut w6_ = vwin(eigs, 0, w6_n);
            let w6_o = w6_.clone();
            let (w8_ld, w8_c) = (
                (ldz).max(1),
                (((z.len() as i32 - 0).max(1) + (ldz).max(1) - 1) / (ldz).max(1)).max(1),
            );
            let mut w8_ = mwin(z, 0, w8_ld, w8_c);
            let w8_o = w8_.clone();
            let w10_n = (n - 1).max(1);
            let mut w10_ = vwin(res, 0, w10_n);
            let w10_o = w10_.clone();
            let (w12_ld, w12_c) = (
                (ldb).max(1),
                (((b.len() as i32 - 0).max(1) + (ldb).max(1) - 1) / (ldb).max(1)).max(1),
            );
            let mut w12_ = mwin(b, 0, w12_ld, w12_c);
            let w12_o = w12_.clone();
            let (w14_ld, w14_c) = (
                (ldv).max(1),
                (((v.len() as i32 - 0).max(1) + (ldv).max(1) - 1) / (ldv).max(1)).max(1),
            );
            let mut w14_ = mwin(v, 0, w14_ld, w14_c);
            let w14_o = w14_.clone();
            let (w16_ld, w16_c) = (
                (lds).max(1),
                (((s.len() as i32 - 0).max(1) + (lds).max(1) - 1) / (lds).max(1)).max(1),
            );
            let mut w16_ = mwin(s, 0, w16_ld, w16_c);
            let w16_o = w16_.clone();
            let w18_n = (lzwork - minmn).max(1);
            let mut w18_ = vwin(zwork, ((minmn + 1) - 1), w18_n);
            let w18_o = w18_.clone();
            let w20_n = (lwork).max(1);
            let mut w20_ = vwin(work, 0, w20_n);
            let w20_o = w20_.clone();
            let w22_n = (liwork).max(1);
            let mut w22_ = vwin(iwork, 0, w22_n);
            let w22_o = w22_.clone();
            let t_ = zgedmd(
                jobs,
                'N',
                jobr,
                jobf,
                whtsvd,
                minmn,
                (n - 1),
                &mut w2_,
                ldx,
                &mut w4_,
                ldy,
                nrnk,
                tol,
                &mut w6_,
                &mut w8_,
                ldz,
                &mut w10_,
                &mut w12_,
                ldb,
                &mut w14_,
                ldv,
                &mut w16_,
                lds,
                &mut w18_,
                &mut w20_,
                &mut w22_,
            )?;
            k = t_.0;
            info1 = t_.1;
            mput_(x, 0, w2_ld, w2_c, &w2_, &w2_o);
            mput_(y, 0, w4_ld, w4_c, &w4_, &w4_o);
            vput_(eigs, 0, w6_n, &w6_, &w6_o);
            mput_(z, 0, w8_ld, w8_c, &w8_, &w8_o);
            vput_(res, 0, w10_n, &w10_, &w10_o);
            mput_(b, 0, w12_ld, w12_c, &w12_, &w12_o);
            mput_(v, 0, w14_ld, w14_c, &w14_, &w14_o);
            mput_(s, 0, w16_ld, w16_c, &w16_, &w16_o);
            vput_(zwork, ((minmn + 1) - 1), w18_n, &w18_, &w18_o);
            vput_(work, 0, w20_n, &w20_, &w20_o);
            vput_(iwork, 0, w22_n, &w22_, &w22_o);
        }
    }
    if ((info1 == 2) || (info1 == 3)) {
        info = info1;
        {
            return Ok((k, info));
        }
    } else {
        info = info1;
    }
    if wntvec {
        if (m > minmn) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((minmn + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    zlaset(
                        None,
                        (m - minmn),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            zunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    } else if wntvcf {
        {
            zlacpy(None, n, k, x, ldx, z, ldz);
        }
        if (m > n) {
            {
                let (w2_ld, w2_c) = (
                    (ldz).max(1),
                    (((z.len() as i32 - ((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)))
                        .max(1)
                        + (ldz).max(1)
                        - 1)
                        / (ldz).max(1))
                    .max(1),
                );

                {
                    let (o0_, l0_, c0_) = (
                        (((n + 1) - 1 + (1 - 1) * (z.get_shape()[0] as i32)).max(0) as usize)
                            .min(z.get_data().len()),
                        (w2_ld) as usize,
                        (i32::min(w2_c, i32::max(1, (k)))) as usize,
                    );
                    zlaset(
                        None,
                        (m - n),
                        k,
                        czero,
                        czero,
                        &mut MatMut::new(&mut z.get_data_mut()[o0_..], l0_, l0_, c0_),
                        ldz,
                    );
                }
            }
        }
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(zwork, ((minmn + 1) - 1), w2_n);
            let w2_o = w2_.clone();
            zunmqr(
                Side::Left,
                Trans::NoTranspose,
                m,
                k,
                minmn,
                f,
                ldf,
                zwork,
                z,
                ldz,
                &mut w2_,
            )?;
            info1 = 0;
            vput_(zwork, ((minmn + 1) - 1), w2_n, &w2_, &w2_o);
        }
    }
    if wnttrf {
        {
            zlaset(None, minmn, n, czero, czero, y, ldy);
        }
        {
            zlacpy(Some(Uplo::Upper), minmn, n, f, ldf, y, ldy);
        }
    }
    if wantq {
        {
            let w2_n = (lzwork - minmn).max(1);
            let mut w2_ = vwin(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
            );
            let w2_o = w2_.clone();
            zungqr(m, minmn, minmn, f, ldf, zwork, &mut w2_)?;
            info1 = 0;
            vput_(
                zwork,
                ((minmn + 1) - 1),
                i32::min(w2_n, i32::max(1, i32::max(1, (minmn)) * 64)),
                &w2_,
                &w2_o,
            );
        }
    }
    {
        return Ok((k, info));
    }

    Ok((k, info))
}
