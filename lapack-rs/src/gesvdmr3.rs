//! Singular value decomposition by MRRR: `gesvdmr3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the singular value decomposition `A = U * S * V^T` (`V^H` for complex) of a general `m` by `n` matrix by reducing it to bidiagonal form (preceded by a QR or LQ factorization when `m >> n` or `n >> m`) and solving the bidiagonal problem with MRRR on its Golub-Kahan matrix ([`crate::bdsvdmr3`]). Unlike `gesvd` it can return only the singular values in an interval (`range = Value`) or with a given index range (`range = Index`).
//!
//! # Arguments
//! - `jobu`, `jobvt`: `EigJob::Vectors` to return the left / right singular vectors, `EigJob::NoVectors` otherwise.
//! - `range`: `All`, the interval `(vl, vu]`, or the indices `il..=iu`.
//! - `a`: `[in,out]` the matrix, destroyed. `s`: `[out]` the `ns` selected singular values in decreasing order. `u`, `vt`: `[out]` the vectors.
//! - `work` (and `rwork` for complex) and `iwork`: workspaces; use `gesvdmr3_work_size` for the lengths.
//!
//! # Errors
//! Validates the options and dimensions as the reference does.
//!
//! # Returns
//! `Ok((ns, info))`: the number of singular values found, and the status (`> 0` if the bidiagonal solver failed).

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

use crate::bdsvdmr3::{dbdsvdmr3, sbdsvdmr3};
use crate::blas::copy::{dcopy, scopy};
use crate::blas::lsame::lsame;
use crate::error::{LapackError, Result};
use crate::gebrd::{cgebrd, dgebrd, sgebrd, zgebrd};
use crate::gelqf::{cgelqf, dgelqf, sgelqf, zgelqf};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::helpers::win::{mput_, mwin, orm_query, sput_, swin, vput_, vwin};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::MachineParam;
use crate::lamch::{dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::laset::{claset, dlaset, slaset, zlaset};
use crate::options::*;
use crate::ormbr::{cunmbr, dormbr, sormbr, zunmbr};
use crate::ormlq::{cunmlq, dormlq, sormlq, zunmlq};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::roundup_lwork::sroundup_lwork;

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

/// Real Single Precision implementation of `sgesvdmr3`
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
pub fn sgesvdmr3_work_size(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    lda: i32,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<f32> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut u_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut vt_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let vt = &mut vt_s;
    let mut work_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f32 = zero;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut eps: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut dum_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = -1;
    ns = 0;
    info = 0;
    abstol = (fr(2) * slamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "SGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    maxwrk = (n + (n * ilaenv(1, "SGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((n * (n + 5)) + ((2 * n) * ilaenv(1, "SGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "SORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "SORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = (n * ((n * 3) + 20));
                } else {
                    maxwrk = ((4 * n) + ((m + n) * ilaenv(1, "SGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "SORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "SORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((n * ((n * 2) + 19)), ((4 * n) + m));
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "SGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "SGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((m * (m + 5)) + ((2 * m) * ilaenv(1, "SGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "SORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "SORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = (m * ((m * 3) + 20));
                } else {
                    maxwrk = ((4 * m) + ((m + n) * ilaenv(1, "SGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "SORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "SORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((m * ((m * 2) + 19)), ((4 * m) + n));
                }
            }
        }
        minwrk = ((minwrk + ((5 * minmn) * minmn)) + (23 * minmn));
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = {
            let r_ = sroundup_lwork(maxwrk);
            r_
        };
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(work[1_i32]);
        }
    } else if lquery {
        {
            return Ok(work[1_i32]);
        }
    }
    if ((m == 0) || (n == 0)) {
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
    eps = slamch(MachineParam::Precision);
    smlnum = ((slamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            slascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            slascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                sgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            id = (iqrf + (n * n));
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                slacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                slaset(Some(Uplo::Lower), (n - 1), (n - 1), zero, zero, &mut w2_, n);
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                sgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            id = 1;
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                sgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                sgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            id = (ilqf + (m * m));
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                slacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                slaset(Some(Uplo::Upper), (m - 1), (m - 1), zero, zero, &mut w2_, m);
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                sgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            id = 1;
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                sgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(maxwrk);
        r_
    };
    {
        return Ok(work[1_i32]);
    }

    Ok(work[1_i32])
}

/// Real Single Precision implementation of `sgesvdmr3`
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
pub fn sgesvdmr3(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    mut a: &mut Fa<f32>,
    lda: i32,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f32>,
    mut u: &mut Fa<f32>,
    ldu: i32,
    mut vt: &mut Fa<f32>,
    ldvt: i32,
    mut work: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = f32;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f32 = zero;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut eps: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut dum_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    ns = 0;
    info = 0;
    abstol = (fr(2) * slamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "SGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    maxwrk = (n + (n * ilaenv(1, "SGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((n * (n + 5)) + ((2 * n) * ilaenv(1, "SGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "SORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "SORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = (n * ((n * 3) + 20));
                } else {
                    maxwrk = ((4 * n) + ((m + n) * ilaenv(1, "SGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "SORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "SORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((n * ((n * 2) + 19)), ((4 * n) + m));
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "SGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "SGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((m * (m + 5)) + ((2 * m) * ilaenv(1, "SGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "SORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "SORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = (m * ((m * 3) + 20));
                } else {
                    maxwrk = ((4 * m) + ((m + n) * ilaenv(1, "SGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "SORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "SORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((m * ((m * 2) + 19)), ((4 * m) + n));
                }
            }
        }
        minwrk = ((minwrk + ((5 * minmn) * minmn)) + (23 * minmn));
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = {
            let r_ = sroundup_lwork(maxwrk);
            r_
        };
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    } else if lquery {
        {
            return Ok((ns, info));
        }
    }
    if ((m == 0) || (n == 0)) {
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
    eps = slamch(MachineParam::Precision);
    smlnum = ((slamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = slange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            slascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            slascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                sgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            id = (iqrf + (n * n));
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                slacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                slaset(Some(Uplo::Lower), (n - 1), (n - 1), zero, zero, &mut w2_, n);
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                sgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            id = 1;
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                sgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            scopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                sgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            id = (ilqf + (m * m));
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                slacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                slaset(Some(Uplo::Upper), (m - 1), (m - 1), zero, zero, &mut w2_, m);
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                sgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    sormbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            id = 1;
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                sgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            scopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    slaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    sormbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = {
        let r_ = sroundup_lwork(maxwrk);
        r_
    };
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}

/// Real Double Precision implementation of `dgesvdmr3`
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
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut u_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut vt_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1, 1]);
    let vt = &mut vt_s;
    let mut work_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let work = &mut work_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f64 = zero;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut eps: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut dum_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = -1;
    ns = 0;
    info = 0;
    abstol = (fr(2) * dlamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    maxwrk = (n + (n * ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((n * (n + 5)) + ((2 * n) * ilaenv(1, "DGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = (n * ((n * 3) + 20));
                } else {
                    maxwrk = ((4 * n) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((n * ((n * 2) + 19)), ((4 * n) + m));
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
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "DGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((m * (m + 5)) + ((2 * m) * ilaenv(1, "DGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = (m * ((m * 3) + 20));
                } else {
                    maxwrk = ((4 * m) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((m * ((m * 2) + 19)), ((4 * m) + n));
                }
            }
        }
        minwrk = ((minwrk + ((5 * minmn) * minmn)) + (23 * minmn));
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = fr(maxwrk);
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(work[1_i32]);
        }
    } else if lquery {
        {
            return Ok(work[1_i32]);
        }
    }
    if ((m == 0) || (n == 0)) {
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
    eps = dlamch(MachineParam::Precision);
    smlnum = ((dlamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            id = (iqrf + (n * n));
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                dlacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                dlaset(Some(Uplo::Lower), (n - 1), (n - 1), zero, zero, &mut w2_, n);
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            id = 1;
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            id = (ilqf + (m * m));
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                dlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                dlaset(Some(Uplo::Upper), (m - 1), (m - 1), zero, zero, &mut w2_, m);
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            id = 1;
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = fr(maxwrk);
    {
        return Ok(work[1_i32]);
    }

    Ok(work[1_i32])
}

/// Real Double Precision implementation of `dgesvdmr3`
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
pub fn dgesvdmr3(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    mut a: &mut Fa<f64>,
    lda: i32,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f64>,
    mut u: &mut Fa<f64>,
    ldu: i32,
    mut vt: &mut Fa<f64>,
    ldvt: i32,
    mut work: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = f64;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f64 = zero;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut eps: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut dum_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    ns = 0;
    info = 0;
    abstol = (fr(2) * dlamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "DGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    maxwrk = (n + (n * ilaenv(1, "DGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((n * (n + 5)) + ((2 * n) * ilaenv(1, "DGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 3) + 6))
                                + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = (n * ((n * 3) + 20));
                } else {
                    maxwrk = ((4 * n) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "DORMQR", " ", n, n, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((n * ((n * 2) + 5))
                                + (n * ilaenv(1, "DORMLQ", " ", n, n, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((n * ((n * 2) + 19)), ((4 * n) + m));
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
                if (n >= mnthr) {
                    maxwrk = (m + (m * ilaenv(1, "DGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        ((m * (m + 5)) + ((2 * m) * ilaenv(1, "DGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 3) + 6))
                                + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = (m * ((m * 3) + 20));
                } else {
                    maxwrk = ((4 * m) + ((m + n) * ilaenv(1, "DGEBRD", " ", m, n, -(1), -(1))));
                    if wantu {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "DORMQR", " ", m, m, -(1), -(1)))),
                        );
                    }
                    if wantvt {
                        maxwrk = imax(
                            maxwrk,
                            ((m * ((m * 2) + 5))
                                + (m * ilaenv(1, "DORMLQ", " ", m, m, -(1), -(1)))),
                        );
                    }
                    minwrk = imax((m * ((m * 2) + 19)), ((4 * m) + n));
                }
            }
        }
        minwrk = ((minwrk + ((5 * minmn) * minmn)) + (23 * minmn));
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = fr(maxwrk);
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    } else if lquery {
        {
            return Ok((ns, info));
        }
    }
    if ((m == 0) || (n == 0)) {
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
    eps = dlamch(MachineParam::Precision);
    smlnum = ((dlamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = dlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            dlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                dgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            id = (iqrf + (n * n));
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                dlacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                dlaset(Some(Uplo::Lower), (n - 1), (n - 1), zero, zero, &mut w2_, n);
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            id = 1;
            ie = (id + n);
            itauq = (ie + n);
            itaup = (itauq + n);
            itemp = (itaup + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((n) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, (m - n), ns, zero, zero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((n) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((n) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), n, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(n, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                n,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (n * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                dgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            id = (ilqf + (m * m));
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                dlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                dlaset(Some(Uplo::Upper), (m - 1), (m - 1), zero, zero, &mut w2_, m);
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                dgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            id = 1;
            ie = (id + m);
            itauq = (ie + m);
            itaup = (itauq + m);
            itemp = (itaup + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                dgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    work,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    work,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itgkz = itemp;
            itemp = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    work,
                    (id - 1),
                    i32::min(work.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    work,
                    (ie - 1),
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
                let mut w6_ = mwin(work, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = ((lwork - itemp) + 1).max(1);
                let mut w8_ = vwin(work, (itemp - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(work, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(work, (itemp - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                j = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((1)))).max(1);
                            let mut w4_ = vwin(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                            );
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, 1);
                            vput_(
                                u,
                                (1 - 1 + (i - 1) * (u.get_shape()[0] as i32)),
                                i32::min(w4_n, i32::max(1, 1 + ((m) - 1) * i32::abs((1)))),
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                j = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let w2_ = vwin(
                                work,
                                (j - 1),
                                i32::min(
                                    work.len() as i32 - (j - 1),
                                    i32::max(1, 1 + ((m) - 1) * i32::abs((1))),
                                ),
                            );
                            let w4_n = (1 + (((m) - 1) * i32::abs((ldvt)))).max(1);
                            let mut w4_ =
                                swin(vt, (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)), m, ldvt);
                            let w4_o = w4_.clone();
                            dcopy(m, &w2_, 1, &mut w4_, i32::signum(ldvt));
                            sput_(
                                vt,
                                (i - 1 + (1 - 1) * (vt.get_shape()[0] as i32)),
                                m,
                                ldvt,
                                &w4_,
                                &w4_o,
                            );
                        }
                        j = (j + (m * 2));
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    dlaset(None, ns, (n - m), zero, zero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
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
                    info = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = fr(maxwrk);
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}

/// Complex Single Precision implementation of `cgesvdmr3`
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
pub fn cgesvdmr3_work_size(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    lda: i32,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<f32> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut u_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut vt_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let vt = &mut vt_s;
    let mut work_s: Fa<Complex<f32>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f32> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itempr: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f32 = zero;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut eps: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut dum_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = -1;
    ns = 0;
    info = 0;
    abstol = (fr(2) * slamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "CGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    minwrk = (n * (n + 5));
                    maxwrk = (n + (n * ilaenv(1, "CGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((n * n) + (2 * n))
                            + ((2 * n) * ilaenv(1, "CGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((n * n) + (2 * n)) + (n * ilaenv(1, "CUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * n) + m);
                    maxwrk = ((2 * n) + ((m + n) * ilaenv(1, "CGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * n) + (n * ilaenv(1, "CUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "CGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    minwrk = (m * (m + 5));
                    maxwrk = (m + (m * ilaenv(1, "CGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (2 * m))
                            + ((2 * m) * ilaenv(1, "CGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((m * m) + (2 * m)) + (m * ilaenv(1, "CUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * m) + n);
                    maxwrk = ((2 * m) + ((m + n) * ilaenv(1, "CGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * m) + (m * ilaenv(1, "CUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                }
            }
        }
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(maxwrk);
            r_
        });
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(work[1_i32].real_part());
        }
    } else if lquery {
        {
            return Ok(work[1_i32].real_part());
        }
    }
    if (minmn == 0) {
        {
            return Ok(work[1_i32].real_part());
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
    eps = slamch(MachineParam::Precision);
    smlnum = ((slamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            clascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            clascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                cgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            itauq = (itemp + (n * n));
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                clacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                claset(
                    Some(Uplo::Lower),
                    (n - 1),
                    (n - 1),
                    czero,
                    czero,
                    &mut w2_,
                    n,
                );
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                cgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                cgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                cgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            itauq = (ilqf + (m * m));
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                clacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                claset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    m,
                );
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                cgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                cgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = T::from_real({
        let r_ = sroundup_lwork(maxwrk);
        r_
    });
    {
        return Ok(work[1_i32].real_part());
    }

    Ok(work[1_i32].real_part())
}

/// Complex Single Precision implementation of `cgesvdmr3`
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
pub fn cgesvdmr3(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f32>>,
    lda: i32,
    vl: f32,
    vu: f32,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f32>,
    mut u: &mut Fa<Complex<f32>>,
    ldu: i32,
    mut vt: &mut Fa<Complex<f32>>,
    ldvt: i32,
    mut work: &mut Fa<Complex<f32>>,
    mut rwork: &mut Fa<f32>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f32;
    type T = Complex<f32>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itempr: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f32 = zero;
    let mut anrm: f32 = zero;
    let mut bignum: f32 = zero;
    let mut eps: f32 = zero;
    let mut smlnum: f32 = zero;
    let mut dum_s: Fa<f32> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    ns = 0;
    info = 0;
    abstol = (fr(2) * slamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "CGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    minwrk = (n * (n + 5));
                    maxwrk = (n + (n * ilaenv(1, "CGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((n * n) + (2 * n))
                            + ((2 * n) * ilaenv(1, "CGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((n * n) + (2 * n)) + (n * ilaenv(1, "CUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * n) + m);
                    maxwrk = ((2 * n) + ((m + n) * ilaenv(1, "CGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * n) + (n * ilaenv(1, "CUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "CGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    minwrk = (m * (m + 5));
                    maxwrk = (m + (m * ilaenv(1, "CGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (2 * m))
                            + ((2 * m) * ilaenv(1, "CGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((m * m) + (2 * m)) + (m * ilaenv(1, "CUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * m) + n);
                    maxwrk = ((2 * m) + ((m + n) * ilaenv(1, "CGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * m) + (m * ilaenv(1, "CUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                }
            }
        }
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = T::from_real({
            let r_ = sroundup_lwork(maxwrk);
            r_
        });
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    } else if lquery {
        {
            return Ok((ns, info));
        }
    }
    if (minmn == 0) {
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
    eps = slamch(MachineParam::Precision);
    smlnum = ((slamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = clange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            clascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            clascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                cgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            itauq = (itemp + (n * n));
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                clacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                claset(
                    Some(Uplo::Lower),
                    (n - 1),
                    (n - 1),
                    czero,
                    czero,
                    &mut w2_,
                    n,
                );
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                cgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                cgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                cgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            itauq = (ilqf + (m * m));
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                clacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                claset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    m,
                );
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                cgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                cgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
                let w8_o = w8_.clone();
                let w10_n = (24 * minmn).max(1);
                let mut w10_ = vwin(iwork, 0, w10_n);
                let w10_o = w10_.clone();
                let t_ = sbdsvdmr3(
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    claset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    cunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                slascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = T::from_real({
        let r_ = sroundup_lwork(maxwrk);
        r_
    });
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}

/// Complex Double Precision implementation of `zgesvdmr3`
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
pub fn zgesvdmr3_work_size(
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
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut a_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let a = &mut a_s;
    let mut s_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let s = &mut s_s;
    let mut u_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let u = &mut u_s;
    let mut vt_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1, 1]);
    let vt = &mut vt_s;
    let mut work_s: Fa<Complex<f64>> = FortranArray::new(&vec![czero; 1], &[1]);
    let work = &mut work_s;
    let mut rwork_s: Fa<f64> = FortranArray::new(&vec![zero; 1], &[1]);
    let rwork = &mut rwork_s;
    let mut iwork_s: Fa<i32> = FortranArray::new(&vec![0; 1], &[1]);
    let iwork = &mut iwork_s;
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itempr: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f64 = zero;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut eps: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut dum_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = -1;
    ns = 0;
    info = 0;
    abstol = (fr(2) * dlamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "ZGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    minwrk = (n * (n + 5));
                    maxwrk = (n + (n * ilaenv(1, "ZGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((n * n) + (2 * n))
                            + ((2 * n) * ilaenv(1, "ZGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((n * n) + (2 * n)) + (n * ilaenv(1, "ZUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * n) + m);
                    maxwrk = ((2 * n) + ((m + n) * ilaenv(1, "ZGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * n) + (n * ilaenv(1, "ZUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "ZGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    minwrk = (m * (m + 5));
                    maxwrk = (m + (m * ilaenv(1, "ZGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (2 * m))
                            + ((2 * m) * ilaenv(1, "ZGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((m * m) + (2 * m)) + (m * ilaenv(1, "ZUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * m) + n);
                    maxwrk = ((2 * m) + ((m + n) * ilaenv(1, "ZGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * m) + (m * ilaenv(1, "ZUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                }
            }
        }
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = T::new(fr(maxwrk), zero);
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok(work[1_i32].real_part());
        }
    } else if lquery {
        {
            return Ok(work[1_i32].real_part());
        }
    }
    if ((m == 0) || (n == 0)) {
        {
            return Ok(work[1_i32].real_part());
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
    eps = dlamch(MachineParam::Precision);
    smlnum = ((dlamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            zlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            zlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                zgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            itauq = (itemp + (n * n));
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                zlacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                zlaset(
                    Some(Uplo::Lower),
                    (n - 1),
                    (n - 1),
                    czero,
                    czero,
                    &mut w2_,
                    n,
                );
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                zgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                zgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                zgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            itauq = (ilqf + (m * m));
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                zlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                zlaset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    m,
                );
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                zgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                zgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = T::new(fr(maxwrk), zero);
    {
        return Ok(work[1_i32].real_part());
    }

    Ok(work[1_i32].real_part())
}

/// Complex Double Precision implementation of `zgesvdmr3`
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
pub fn zgesvdmr3(
    jobu: EigJob,
    jobvt: EigJob,
    range: EigRange,
    m: i32,
    n: i32,
    mut a: &mut Fa<Complex<f64>>,
    lda: i32,
    vl: f64,
    vu: f64,
    il: i32,
    iu: i32,
    mut s: &mut Fa<f64>,
    mut u: &mut Fa<Complex<f64>>,
    ldu: i32,
    mut vt: &mut Fa<Complex<f64>>,
    ldvt: i32,
    mut work: &mut Fa<Complex<f64>>,
    mut rwork: &mut Fa<f64>,
    mut iwork: &mut Fa<i32>,
) -> Result<(i32, i32)> {
    type R = f64;
    type T = Complex<f64>;
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let lit = |v: f64| -> R { <R as num_core::NumCast>::from(v).unwrap_or(zero) };
    let mut info: i32 = 0;
    let mut lwork: i32 = 0;
    let mut ns: i32 = 0;
    let mut jobz: EigJob = EigJob::NoVectors;
    let mut rngtgk: EigRange = EigRange::All;
    let mut alls: bool = false;
    let mut inds: bool = false;
    let mut lquery: bool = false;
    let mut vals: bool = false;
    let mut wantu: bool = false;
    let mut wantvt: bool = false;
    let mut i: i32 = 0;
    let mut id: i32 = 0;
    let mut ie: i32 = 0;
    let mut ierr: i32 = 0;
    let mut ilqf: i32 = 0;
    let mut iltgk: i32 = 0;
    let mut iqrf: i32 = 0;
    let mut iscl: i32 = 0;
    let mut itau: i32 = 0;
    let mut itaup: i32 = 0;
    let mut itauq: i32 = 0;
    let mut itemp: i32 = 0;
    let mut itempr: i32 = 0;
    let mut itgkz: i32 = 0;
    let mut iutgk: i32 = 0;
    let mut j: i32 = 0;
    let mut k: i32 = 0;
    let mut maxwrk: i32 = 0;
    let mut minmn: i32 = 0;
    let mut minwrk: i32 = 0;
    let mut mnthr: i32 = 0;
    let mut abstol: f64 = zero;
    let mut anrm: f64 = zero;
    let mut bignum: f64 = zero;
    let mut eps: f64 = zero;
    let mut smlnum: f64 = zero;
    let mut dum_s: Fa<f64> = FortranArray::new(&vec![zero; (1) as usize], &[(1) as usize]);
    let dum = &mut dum_s;
    lwork = work.len() as i32;
    ns = 0;
    info = 0;
    abstol = (fr(2) * dlamch(MachineParam::SafeMin));
    lquery = (lwork == -(1));
    minmn = imin(m, n);
    wantu = (jobu == EigJob::Vectors);
    wantvt = (jobvt == EigJob::Vectors);
    if (wantu || wantvt) {
        jobz = EigJob::Vectors;
    } else {
        jobz = EigJob::NoVectors;
    }
    alls = (range == EigRange::All);
    vals = (range == EigRange::Value);
    inds = (range == EigRange::Index);
    info = 0;
    if (!(jobu == EigJob::Vectors) && !(jobu == EigJob::NoVectors)) {
        info = -(1);
    } else if (!(jobvt == EigJob::Vectors) && !(jobvt == EigJob::NoVectors)) {
        info = -(2);
    } else if !((alls || vals) || inds) {
        info = -(3);
    } else if (m < 0) {
        info = -(4);
    } else if (n < 0) {
        info = -(5);
    } else if (m > lda) {
        info = -(7);
    } else if (minmn > 0) {
        if vals {
            if (vl < zero) {
                info = -(8);
            } else if (vu <= vl) {
                info = -(9);
            }
        } else if inds {
            if ((il < 1) || (il > imax(1, minmn))) {
                info = -(10);
            } else if ((iu < imin(minmn, il)) || (iu > minmn)) {
                info = -(11);
            }
        }
        if (info == 0) {
            if (wantu && (ldu < m)) {
                info = -(15);
            } else if wantvt {
                if inds {
                    if (ldvt < ((iu - il) + 1)) {
                        info = -(17);
                    }
                } else if (ldvt < minmn) {
                    info = -(17);
                }
            }
        }
    }
    if (info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            if (m >= n) {
                mnthr = ilaenv(
                    6,
                    "ZGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (m >= mnthr) {
                    minwrk = (n * (n + 5));
                    maxwrk = (n + (n * ilaenv(1, "ZGEQRF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((n * n) + (2 * n))
                            + ((2 * n) * ilaenv(1, "ZGEBRD", " ", n, n, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((n * n) + (2 * n)) + (n * ilaenv(1, "ZUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * n) + m);
                    maxwrk = ((2 * n) + ((m + n) * ilaenv(1, "ZGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * n) + (n * ilaenv(1, "ZUNMQR", "LN", n, n, n, -(1)))),
                        );
                    }
                }
            } else {
                mnthr = ilaenv(
                    6,
                    "ZGESVD",
                    &format!("{}{}", jobu.to_char(), jobvt.to_char()),
                    m,
                    n,
                    0,
                    0,
                );
                if (n >= mnthr) {
                    minwrk = (m * (m + 5));
                    maxwrk = (m + (m * ilaenv(1, "ZGELQF", " ", m, n, -(1), -(1))));
                    maxwrk = imax(
                        maxwrk,
                        (((m * m) + (2 * m))
                            + ((2 * m) * ilaenv(1, "ZGEBRD", " ", m, m, -(1), -(1)))),
                    );
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            (((m * m) + (2 * m)) + (m * ilaenv(1, "ZUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                } else {
                    minwrk = ((3 * m) + n);
                    maxwrk = ((2 * m) + ((m + n) * ilaenv(1, "ZGEBRD", " ", m, n, -(1), -(1))));
                    if (wantu || wantvt) {
                        maxwrk = imax(
                            maxwrk,
                            ((2 * m) + (m * ilaenv(1, "ZUNMQR", "LN", m, m, m, -(1)))),
                        );
                    }
                }
            }
        }
        maxwrk = imax(maxwrk, minwrk);
        work[1_i32] = T::new(fr(maxwrk), zero);
        if ((lwork < minwrk) && !(lquery)) {
            info = -(19);
        }
    }
    if (info != 0) {
        return Err(LapackError::invalid_argument(-(info), "invalid argument"));
        {
            return Ok((ns, info));
        }
    } else if lquery {
        {
            return Ok((ns, info));
        }
    }
    if ((m == 0) || (n == 0)) {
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
    eps = dlamch(MachineParam::Precision);
    smlnum = ((dlamch(MachineParam::SafeMin)).sqrt() / eps);
    bignum = (one / smlnum);
    anrm = {
        let w2_n = (dum.len() as i32 - 0).max(1);
        let mut w2_ = vwin(dum, 0, i32::min(w2_n, i32::max(1, i32::max((m), (n)))));
        let w2_o = w2_.clone();
        let r_ = zlange(Norm::Max, m, n, a, lda, &mut w2_);
        vput_(
            dum,
            0,
            i32::min(w2_n, i32::max(1, i32::max((m), (n)))),
            &w2_,
            &w2_o,
        );
        r_
    };
    iscl = 0;
    if ((anrm > zero) && (anrm < smlnum)) {
        iscl = 1;
        {
            zlascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
            info = 0;
        }
    } else if (anrm > bignum) {
        iscl = 1;
        {
            zlascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
            info = 0;
        }
    }
    if (m >= n) {
        if (m >= mnthr) {
            itau = 1;
            itemp = (itau + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                zgeqrf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            iqrf = itemp;
            itauq = (itemp + (n * n));
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                zlacpy(Some(Uplo::Upper), n, n, a, lda, &mut w2_, n);
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - ((iqrf + 1) - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                );
                let w2_o = w2_.clone();
                zlaset(
                    Some(Uplo::Lower),
                    (n - 1),
                    (n - 1),
                    czero,
                    czero,
                    &mut w2_,
                    n,
                );
                mput_(
                    work,
                    ((iqrf + 1) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (n).max(1),
                    (((work.len() as i32 - (iqrf - 1)).max(1) + (n).max(1) - 1) / (n).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (iqrf - 1), w2_ld, i32::min(w2_c, i32::max(1, (n))));
                let w2_o = w2_.clone();
                let w4_n = (imin((n), (n))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((n), (n)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((n), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((n), (n))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                zgebrd(
                    n, n, &mut w2_, n, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (iqrf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (n))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((n), (n)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((n), (n)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((n), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((n), (n)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (n))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmqr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (n).max(1);
                    let w2_ = mwin(
                        work,
                        (iqrf - 1),
                        w2_ld,
                        ((work.len() as i32 - (iqrf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + n);
            itemp = (itaup + n);
            id = 1;
            ie = (id + n);
            itgkz = (ie + n);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                zgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (n * ((n * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (n))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (n) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (n * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (n * 2).max(1) - 1)
                        / (n * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (n * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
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
                    let mut w2_ = mwin(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, (m - n), ns, czero, czero, &mut w2_, ldu);
                    mput_(
                        u,
                        ((n + 1) - 1 + (1 - 1) * (u.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (ns))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + n);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + n);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    ierr = 0;
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    } else {
        if (n >= mnthr) {
            itau = 1;
            itemp = (itau + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = ((lwork - itemp) + 1).max(1);
                let mut w4_ = vwin(work, (itemp - 1), w4_n);
                let w4_o = w4_.clone();
                zgelqf(m, n, a, lda, &mut w2_, &mut w4_)?;
                info = 0;
                vput_(
                    work,
                    (itau - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
            }
            ilqf = itemp;
            itauq = (ilqf + (m * m));
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                zlacpy(Some(Uplo::Lower), m, m, a, lda, &mut w2_, m);
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - ((ilqf + m) - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                );
                let w2_o = w2_.clone();
                zlaset(
                    Some(Uplo::Upper),
                    (m - 1),
                    (m - 1),
                    czero,
                    czero,
                    &mut w2_,
                    m,
                );
                mput_(
                    work,
                    ((ilqf + m) - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m - 1))),
                    &w2_,
                    &w2_o,
                );
            }
            {
                let (w2_ld, w2_c) = (
                    (m).max(1),
                    (((work.len() as i32 - (ilqf - 1)).max(1) + (m).max(1) - 1) / (m).max(1))
                        .max(1),
                );
                let mut w2_ = mwin(work, (ilqf - 1), w2_ld, i32::min(w2_c, i32::max(1, (m))));
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (m))).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (m)) - 1).max(1);
                let mut w6_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (m))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                );
                let w8_o = w8_.clone();
                let w10_n = (imin((m), (m))).max(1);
                let mut w10_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                );
                let w10_o = w10_.clone();
                let w12_n = ((lwork - itemp) + 1).max(1);
                let mut w12_ = vwin(work, (itemp - 1), w12_n);
                let w12_o = w12_.clone();
                zgebrd(
                    m, m, &mut w2_, m, &mut w4_, &mut w6_, &mut w8_, &mut w10_, &mut w12_,
                )?;
                info = 0;
                mput_(
                    work,
                    (ilqf - 1),
                    w2_ld,
                    i32::min(w2_c, i32::max(1, (m))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (m)))),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (m)) - 1)),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (m)))),
                    &w8_,
                    &w8_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w10_n, i32::max(1, i32::min((m), (m)))),
                    &w10_,
                    &w10_o,
                );
                vput_(work, (itemp - 1), w12_n, &w12_, &w12_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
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
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ld = (m).max(1);
                    let w2_ = mwin(
                        work,
                        (ilqf - 1),
                        w2_ld,
                        ((work.len() as i32 - (ilqf - 1)).max(1) + w2_ld - 1) / w2_ld,
                    );
                    let w4_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w6_n = ((lwork - itemp) + 1).max(1);
                    let mut w6_ = vwin(work, (itemp - 1), w6_n);
                    let w6_o = w6_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    info = 0;
                    vput_(work, (itemp - 1), w6_n, &w6_, &w6_o);
                }
                {
                    let w2_ = vwin(
                        work,
                        (itau - 1),
                        i32::min(work.len() as i32 - (itau - 1), i32::max(1, (m))),
                    );
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmlq(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        } else {
            itauq = 1;
            itaup = (itauq + m);
            itemp = (itaup + m);
            id = 1;
            ie = (id + m);
            itgkz = (ie + m);
            {
                let w2_n = (imin((m), (n))).max(1);
                let mut w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                );
                let w2_o = w2_.clone();
                let w4_n = (imin((m), (n)) - 1).max(1);
                let mut w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                );
                let w4_o = w4_.clone();
                let w6_n = (imin((m), (n))).max(1);
                let mut w6_ = vwin(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                );
                let w6_o = w6_.clone();
                let w8_n = (imin((m), (n))).max(1);
                let mut w8_ = vwin(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                );
                let w8_o = w8_.clone();
                let w10_n = ((lwork - itemp) + 1).max(1);
                let mut w10_ = vwin(work, (itemp - 1), w10_n);
                let w10_o = w10_.clone();
                zgebrd(
                    m, n, a, lda, &mut w2_, &mut w4_, &mut w6_, &mut w8_, &mut w10_,
                )?;
                info = 0;
                vput_(
                    rwork,
                    (id - 1),
                    i32::min(w2_n, i32::max(1, i32::min((m), (n)))),
                    &w2_,
                    &w2_o,
                );
                vput_(
                    rwork,
                    (ie - 1),
                    i32::min(w4_n, i32::max(1, i32::min((m), (n)) - 1)),
                    &w4_,
                    &w4_o,
                );
                vput_(
                    work,
                    (itauq - 1),
                    i32::min(w6_n, i32::max(1, i32::min((m), (n)))),
                    &w6_,
                    &w6_o,
                );
                vput_(
                    work,
                    (itaup - 1),
                    i32::min(w8_n, i32::max(1, i32::min((m), (n)))),
                    &w8_,
                    &w8_o,
                );
                vput_(work, (itemp - 1), w10_n, &w10_, &w10_o);
            }
            itempr = (itgkz + (m * ((m * 2) + 1)));
            {
                let w2_ = vwin(
                    rwork,
                    (id - 1),
                    i32::min(rwork.len() as i32 - (id - 1), i32::max(1, (m))),
                );
                let w4_ = vwin(
                    rwork,
                    (ie - 1),
                    i32::min(
                        rwork.len() as i32 - (ie - 1),
                        i32::max(1, i32::max(1, (m) - 1)),
                    ),
                );
                let (w6_ld, w6_c) = (
                    (m * 2).max(1),
                    (((rwork.len() as i32 - (itgkz - 1)).max(1) + (m * 2).max(1) - 1)
                        / (m * 2).max(1))
                    .max(1),
                );
                let mut w6_ = mwin(rwork, (itgkz - 1), w6_ld, w6_c);
                let w6_o = w6_.clone();
                let w8_n = (((5 * minmn) * minmn) + (37 * minmn)).max(1);
                let mut w8_ = vwin(rwork, (itempr - 1), w8_n);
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
                    (m * 2),
                    &mut w8_,
                    &mut w10_,
                )?;
                ns = t_.0;
                info = t_.1;
                mput_(rwork, (itgkz - 1), w6_ld, w6_c, &w6_, &w6_o);
                vput_(rwork, (itempr - 1), w8_n, &w8_, &w8_o);
                vput_(iwork, 0, w10_n, &w10_, &w10_o);
            }
            if wantu {
                k = itgkz;
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                u[(j, i)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
                        i += st_;
                    }
                }
                {
                    let w2_ = vwin(work, (itauq - 1), work.len() as i32 - (itauq - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
            if wantvt {
                k = (itgkz + m);
                {
                    let (lo_, hi_, st_): (i32, i32, i32) = (1, ns, 1);
                    i = lo_;
                    while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                        {
                            let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                            j = lo_;
                            while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                                vt[(i, j)] = T::new(rwork[k], zero);
                                k = (k + 1);
                                j += st_;
                            }
                        }
                        k = (k + m);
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
                    let mut w2_ = mwin(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                    );
                    let w2_o = w2_.clone();
                    zlaset(None, ns, (n - m), czero, czero, &mut w2_, ldvt);
                    mput_(
                        vt,
                        (1 - 1 + ((m + 1) - 1) * (vt.get_shape()[0] as i32)),
                        w2_ld,
                        i32::min(w2_c, i32::max(1, (n - m))),
                        &w2_,
                        &w2_o,
                    );
                }
                {
                    let w2_ = vwin(work, (itaup - 1), work.len() as i32 - (itaup - 1));
                    let w4_n = ((lwork - itemp) + 1).max(1);
                    let mut w4_ = vwin(work, (itemp - 1), w4_n);
                    let w4_o = w4_.clone();
                    zunmbr(
                        Vect::P,
                        Side::Right,
                        Trans::ConjugateTranspose,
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
                    vput_(work, (itemp - 1), w4_n, &w4_, &w4_o);
                }
            }
        }
    }
    if ((iscl == 1) && (ns > 0)) {
        if (anrm > bignum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    bignum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        } else if (anrm < smlnum) {
            {
                let (w2_ld, w2_c) = (
                    (minmn).max(1),
                    (((s.len() as i32 - 0).max(1) + (minmn).max(1) - 1) / (minmn).max(1)).max(1),
                );
                let mut w2_ = mwin(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))));
                let w2_o = w2_.clone();
                dlascl(
                    MatrixType::General,
                    0,
                    0,
                    smlnum,
                    anrm,
                    ns,
                    1,
                    &mut w2_,
                    minmn,
                )?;
                info = 0;
                mput_(s, 0, w2_ld, i32::min(w2_c, i32::max(1, (1))), &w2_, &w2_o);
            }
        }
    }
    work[1_i32] = T::new(fr(maxwrk), zero);
    {
        return Ok((ns, info));
    }

    Ok((ns, info))
}
